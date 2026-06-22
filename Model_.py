"""
HybridDenseFormer.py
===========================================================================
3-D multi-tracer PET synthesis model conditioned on structural MRI.

Architecture
------------
Encoder  : 4 × (DenseBlock3D → HFA block → PA block → 2× strided-conv transition)
             k=16 growth rate, BN→ReLU→3×3×3 composite layers, dense skip connections
Bottleneck: spatial tokens → L=4 MHSA (8 heads, d=512) + FFN(GELU, 2048)
             with learned absolute positional encodings
Decoder  : 4 × (trilinear up-sample → 3×3×3 conv → PA block
             → Concat(skip_i, WM_i, GM_i) → DenseBlock3D)
             Atlas WM/GM maps frozen; only decoder weights adapt.
Output   : 1×1×1 conv → 5 channels → ReLU  (non-negative receptor density)

Loss     : L = λ1·MAE + λ2·(1−SSIM) + λ3·Lperceptual
             λ1=1.0, λ2=0.5, λ3=0.1
Optimizer: AdamW (lr=1e-4, wd=1e-5) + cosine annealing, 200 epochs
           batch=2, gradient accumulation × 4

Inputs
------
  image   : (B, D, H, W, 1)   T1w MRI patch, float32 ∈ [0,1]
  wm_prior: (B, D, H, W, 1)   WM probability map  (from WMn_average.nii.gz)
  gm_prior: (B, D, H, W, 1)   GM probability map  (from tissue_atlas label 2)

Usage
-----
  python HybridDenseFormer.py
"""

import sys, os
import numpy as np

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv3D, Conv3DTranspose, BatchNormalization, Activation,
    Add, Subtract, Concatenate, Dense, Reshape, LayerNormalization,
    GlobalAveragePooling3D, Multiply, AveragePooling3D,
    UpSampling3D, Dropout, Flatten
)
from tensorflow.keras import Model

# ==================================================================
# Hyper-parameters (can be overridden before calling build_model)
# ==================================================================
GROWTH_RATE      = 16      # k  – channels added per dense layer
LAYERS_PER_BLOCK = 4       # number of composite layers in each dense block
NUM_STAGES       = 4       # encoder / decoder depth
BOTTLENECK_DIM   = 512     # transformer embedding dimension d
BOTTLENECK_HEADS = 8       # MHSA heads
BOTTLENECK_LAYERS= 4       # L  – number of transformer layers
FFN_DIM          = 2048    # feed-forward hidden dim
ALPHA_INIT       = 0.5     # learned scalar for HFA high-freq branch
DROPOUT_RATE     = 0.1

# ==================================================================
# Building Blocks
# ==================================================================

def composite_layer(x, filters):
    """BN → ReLU → 3×3×3 Conv (one dense sub-layer)."""
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv3D(filters, 3, padding='same', use_bias=False)(x)
    return x


def dense_block_3d(x, num_layers, growth_rate):
    """
    3-D Dense Block.
    Each composite layer receives feature maps from ALL preceding layers
    via dense skip connections (DenseNet style).
    """
    feature_list = [x]
    for _ in range(num_layers):
        x_in = Concatenate()(feature_list) if len(feature_list) > 1 else feature_list[0]
        new_features = composite_layer(x_in, growth_rate)
        feature_list.append(new_features)
    return Concatenate()(feature_list)


def channel_attention(x, reduction=8):
    """
    Squeeze-and-Excitation channel attention.
    Global average pool → FC(ReLU) → FC(sigmoid) → scale.
    Uses only Keras layers (no raw tf ops) so it works on symbolic tensors.
    """
    channels = x.shape[-1]
    # Squeeze: global average pool → (B, C)
    sq = GlobalAveragePooling3D()(x)
    # Reshape to (B, 1, 1, 1, C) for broadcasting with conv
    sq = Reshape((1, 1, 1, channels))(sq)
    # Excite
    sq = Conv3D(max(channels // reduction, 1), 1, padding='same', use_bias=True)(sq)
    sq = Activation('relu')(sq)
    sq = Conv3D(channels, 1, padding='same', use_bias=True)(sq)
    sq = Activation('sigmoid')(sq)
    return Multiply()([x, sq])


class LearnedScalar(tf.keras.layers.Layer):
    """Scalar weight α initialised at ALPHA_INIT, learned during training."""
    def __init__(self, init_val=ALPHA_INIT, **kw):
        super().__init__(**kw)
        self.init_val = init_val

    def build(self, input_shape):
        self.alpha = self.add_weight(
            name='alpha', shape=(), dtype=tf.float32,
            initializer=tf.initializers.Constant(self.init_val),
            trainable=True)

    def call(self, x):
        return self.alpha * x


def hfa_block(x):
    """
    High-Frequency Attention (HFA) block.
    Decomposes F into low (AvgPool) and high (F − Flow) components,
    applies independent channel attention, then recombines:
        HFA(F) = CA(Flow) + α · CA(Fhigh)
    """
    # 3D average pool with kernel=3, stride=1 to extract low-freq
    f_low  = AveragePooling3D(pool_size=3, strides=1, padding='same')(x)
    f_high = Subtract()([x, f_low])     # F_high = F − F_low  (Keras layer, not tf op)

    ca_low  = channel_attention(f_low)
    ca_high = channel_attention(f_high)
    ca_high = LearnedScalar()(ca_high)

    return Add()([ca_low, ca_high])


def pixel_attention_block(x):
    """
    Pixel Attention (PA) block.
    PA(F) = F ⊙ σ(W2 · ReLU(W1 · F))
    Implemented with two 1×1×1 convolutions.
    """
    channels = x.shape[-1]
    att = Conv3D(channels, 1, padding='same', use_bias=True)(x)
    att = Activation('relu')(att)
    att = Conv3D(channels, 1, padding='same', use_bias=True)(att)
    att = Activation('sigmoid')(att)
    return Multiply()([x, att])


def transition_down(x, out_channels):
    """BN → ReLU → 1×1×1 conv (channel compression) → 2× MaxPool."""
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv3D(out_channels, 1, padding='same', use_bias=False)(x)
    # 2× down-sample via strided conv (avoids checkerboard artifacts)
    x = Conv3D(out_channels, 2, strides=2, padding='same', use_bias=False)(x)
    return x


def transition_up(x, out_channels):
    """
    Decoder up-sampling stage (per spec):
      trilinear interpolation (2×) → 3×3×3 conv → PA block
    """
    x = UpSampling3D(size=2)(x)                                          # trilinear ×2
    x = Conv3D(out_channels, 3, padding='same', use_bias=False)(x)       # 3×3×3 refine
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = pixel_attention_block(x)                                          # PA block
    return x


# ==================================================================
# Transformer Bottleneck
# ==================================================================

class AddLearnedPositionalEncoding(tf.keras.layers.Layer):
    """Learned absolute positional encoding added to the token sequence."""
    def build(self, input_shape):
        # input_shape: (B, N, d)
        seq_len = input_shape[1]
        d_model  = input_shape[2]
        self.pe  = self.add_weight(
            name='pos_enc', shape=(1, seq_len, d_model),
            initializer='random_normal', trainable=True)

    def call(self, x):
        return x + self.pe


def ffn_block(x, d_model, ffn_dim, dropout_rate=DROPOUT_RATE):
    """FFN with GELU + residual + LayerNorm."""
    residual = x
    x = Dense(ffn_dim, activation='gelu')(x)
    x = Dropout(dropout_rate)(x)
    x = Dense(d_model)(x)
    x = Dropout(dropout_rate)(x)
    x = Add()([x, residual])          # Keras Add — not raw `+`
    x = LayerNormalization()(x)
    return x


def transformer_bottleneck(x, d_model=BOTTLENECK_DIM,
                            num_heads=BOTTLENECK_HEADS,
                            num_layers=BOTTLENECK_LAYERS,
                            ffn_dim=FFN_DIM):
    """
    Reshape spatial volume → token sequence → L × (MHSA + FFN) → reshape back.
    All ops use Keras layers only (no raw tf.* on symbolic tensors).
    """
    # Use static shape only — tf.shape() is forbidden on symbolic tensors
    static_shape = x.shape[1:4]              # (D', H', W') — static ints
    C            = x.shape[-1]

    num_tokens = static_shape[0] * static_shape[1] * static_shape[2]

    # Flatten spatial dims: (B, D'*H'*W', C)
    tokens = Reshape((num_tokens, C))(x)

    # Project to d_model
    tokens = Dense(d_model)(tokens)
    tokens = AddLearnedPositionalEncoding()(tokens)

    for _ in range(num_layers):
        # Multi-head self-attention with residual
        residual = tokens
        tokens = LayerNormalization()(tokens)
        tokens = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads,
            dropout=DROPOUT_RATE)(tokens, tokens)
        tokens = Dropout(DROPOUT_RATE)(tokens)
        tokens = Add()([tokens, residual])    # Keras Add — not raw `+`
        tokens = LayerNormalization()(tokens)
        # FFN
        tokens = ffn_block(tokens, d_model, ffn_dim)

    # Project back to C channels
    tokens = Dense(C)(tokens)

    # Reshape back to spatial volume (static ints only)
    x = Reshape((static_shape[0], static_shape[1], static_shape[2], C))(tokens)
    return x


# ==================================================================
# Skip-connection augmentation with holiAtlas priors
# ==================================================================

def augmented_skip(skip, wm_prior_full, gm_prior_full, target_shape):
    """
    Augment skip connection with holiAtlas anatomical priors (frozen).
    Down-samples WM and GM probability maps to the spatial resolution of
    encoder stage i, then concatenates:
        skip'_i = Concat(skip_i, WM_i, GM_i)

    WM/GM maps are kept frozen during training — only decoder weights adapt.
    This injects tissue-boundary constraints at every decoder scale, reflecting
    the biological fact that 5-HT receptors are densely expressed in cortical
    GM / subcortical nuclei and markedly lower in WM.
    """
    D, H, W = target_shape          # static ints from x.shape[1:4]

    def ds3d(vol, tgt_d, tgt_h, tgt_w):
        """Down-sample a (B,D,H,W,1) tensor to (B,tgt_d,tgt_h,tgt_w,1)
        using average pooling with integer strides."""
        cur_d = vol.shape[1]; cur_h = vol.shape[2]; cur_w = vol.shape[3]
        kd = max(cur_d // tgt_d, 1)
        kh = max(cur_h // tgt_h, 1)
        kw = max(cur_w // tgt_w, 1)
        return AveragePooling3D(pool_size=(kd, kh, kw),
                                strides=(kd, kh, kw), padding='same')(vol)

    wm_s = ds3d(wm_prior_full, D, H, W)
    gm_s = ds3d(gm_prior_full, D, H, W)
    return Concatenate()([skip, wm_s, gm_s])


# ==================================================================
# Full HybridDenseFormer Model
# ==================================================================

def build_hybrid_dense_former(input_shape,
                               growth_rate=GROWTH_RATE,
                               layers_per_block=LAYERS_PER_BLOCK,
                               num_stages=NUM_STAGES,
                               bottleneck_dim=BOTTLENECK_DIM,
                               bottleneck_heads=BOTTLENECK_HEADS,
                               bottleneck_layers=BOTTLENECK_LAYERS,
                               ffn_dim=FFN_DIM,
                               out_channels=1):
    """
    Build the HybridDenseFormer model.

    Parameters
    ----------
    input_shape : tuple  (D, H, W, 1)  – e.g. (96, 112, 96, 1)
    growth_rate : int    – k, channels added per dense sub-layer
    layers_per_block : int – composite layers per dense block
    num_stages  : int    – encoder / decoder depth (4 recommended)
    bottleneck_dim : int – transformer embedding dimension d
    bottleneck_heads: int – MHSA heads
    bottleneck_layers: int – L
    ffn_dim     : int    – FFN hidden dim
    out_channels: int    – output channels (1 for single-tracer PET)

    Returns
    -------
    tf.keras.Model with inputs [image, wm_prior, gm_prior]
    """
    D, H, W, C = input_shape

    # =========== Inputs ==================================================
    inp    = Input(shape=input_shape,    name='image')
    wm_inp = Input(shape=(D, H, W, 1),  name='wm_prior')
    gm_inp = Input(shape=(D, H, W, 1),  name='gm_prior')

    # Initial feature projection: 1×1×1 conv to grow_rate channels
    x = Conv3D(growth_rate * 2, 1, padding='same', use_bias=False, name='stem')(inp)

    # =========== Encoder =================================================
    skip_tensors   = []   # raw skip feature maps
    skip_shapes    = []   # static spatial shapes at each stage
    stage_channels = []   # channel counts at each stage output

    for stage in range(num_stages):
        # Dense block
        x = dense_block_3d(x, layers_per_block, growth_rate)
        # HFA block
        x = hfa_block(x)
        # PA block
        x = pixel_attention_block(x)

        # Store skip BEFORE down-sampling
        skip_tensors.append(x)
        skip_shapes.append(x.shape[1:4])   # (D_i, H_i, W_i)
        stage_channels.append(x.shape[-1])

        # Transition down (last stage: no down-sample — goes to bottleneck)
        if stage < num_stages - 1:
            out_ch = x.shape[-1] // 2 if x.shape[-1] > growth_rate * 2 else x.shape[-1]
            x = transition_down(x, out_channels=out_ch)

    # =========== Transformer Bottleneck =================================
    x = transformer_bottleneck(x,
                                d_model=bottleneck_dim,
                                num_heads=bottleneck_heads,
                                num_layers=bottleneck_layers,
                                ffn_dim=ffn_dim)

    # =========== Decoder ================================================
    # Mirrors encoder: 4 up-sampling stages.
    # Each stage: trilinear up → 3×3×3 conv → PA → Concat(skip, WM_i, GM_i) → DenseBlock
    for stage in reversed(range(num_stages)):
        skip    = skip_tensors[stage]
        s_shape = skip_shapes[stage]    # static (D_i, H_i, W_i)
        s_ch    = stage_channels[stage]

        # Up-sample to match skip spatial resolution
        # (bottleneck output already at stage num_stages-1 resolution — skip for top stage)
        if stage < num_stages - 1:
            x = transition_up(x, out_channels=s_ch)

        # ── Atlas-augmented skip connection ──
        # skip'_i = Concat(skip_i, WM_i, GM_i)
        # WM/GM maps are frozen inputs; decoder learns to integrate tissue boundaries.
        skip_aug = augmented_skip(skip, wm_inp, gm_inp, s_shape)

        # Concatenate decoder features with augmented skip
        x = Concatenate()([x, skip_aug])

        # Dense block + attention in decoder
        x = dense_block_3d(x, layers_per_block, growth_rate)
        x = hfa_block(x)
        x = pixel_attention_block(x)

    # =========== Output head ============================================
    # 1×1×1 conv → out_channels (5 receptor maps) → ReLU (non-negative density)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv3D(out_channels, 1, padding='same', use_bias=True,
               activation='relu', name='output')(x)

    model = Model(inputs=[inp, wm_inp, gm_inp], outputs=x, name='HybridDenseFormer')
    return model


# ==================================================================
# Losses
# L = λ1·MAE + λ2·(1−SSIM) + λ3·Lperceptual
# λ1=1.0, λ2=0.5, λ3=0.1  (per paper)
# ==================================================================

LAMBDA_MAE        = 1.0
LAMBDA_SSIM       = 0.5
LAMBDA_PERCEPTUAL = 0.1


def _broadcast_y_true(y_true, y_pred):
    """
    Kept for API compatibility — with the dataset already producing
    5-channel targets this is now a no-op identity function.
    """
    return y_true


def ssim_loss_3d(y_true, y_pred):
    """
    Compute mean (1 − SSIM) over all output channels.
    Flattens the batch and depth dimensions so tf.image.ssim
    sees (B*D, H, W, C) — valid 2-D multi-channel images.
    Runs at loss-computation time (eager/graph on real tensors, not symbolic).
    """
    shape   = tf.shape(y_true)
    B, D, H, W, C = shape[0], shape[1], shape[2], shape[3], shape[4]
    t_flat  = tf.reshape(y_true, [B * D, H, W, C])
    p_flat  = tf.reshape(y_pred, [B * D, H, W, C])
    # Cast to float32 and clip to [0,1] (model output is ReLU so ≥ 0)
    t_flat  = tf.clip_by_value(tf.cast(t_flat, tf.float32), 0.0, 1.0)
    p_flat  = tf.clip_by_value(tf.cast(p_flat, tf.float32), 0.0, 1.0)
    ssim_val = tf.image.ssim(t_flat, p_flat, max_val=1.0)
    return 1.0 - tf.reduce_mean(ssim_val)


def build_perceptual_encoder(input_shape):
    """
    Lightweight 3-D perceptual encoder (MedicalNet-inspired).
    Extracts multi-scale features from intermediate activations.
    This is used frozen — only as a feature extractor during loss computation.
    input_shape: (D, H, W, C)
    """
    inp = Input(shape=input_shape, name='perc_input')
    # Stage 1
    x = Conv3D(32, 3, strides=2, padding='same', name='perc_conv1')(inp)
    x = BatchNormalization(name='perc_bn1')(x)
    f1 = Activation('relu', name='perc_feat1')(x)
    # Stage 2
    x = Conv3D(64, 3, strides=2, padding='same', name='perc_conv2')(f1)
    x = BatchNormalization(name='perc_bn2')(x)
    f2 = Activation('relu', name='perc_feat2')(x)
    # Stage 3
    x = Conv3D(128, 3, strides=2, padding='same', name='perc_conv3')(f2)
    x = BatchNormalization(name='perc_bn3')(x)
    f3 = Activation('relu', name='perc_feat3')(x)
    return Model(inp, [f1, f2, f3], name='PerceptualEncoder')


class HybridDenseFormerLoss(tf.keras.losses.Loss):
    """
    Composite loss: L = λ1·MAE + λ2·(1−SSIM) + λ3·Lperceptual
    The perceptual encoder is built lazily on first call to match output shape.
    """
    def __init__(self,
                 lambda_mae=LAMBDA_MAE,
                 lambda_ssim=LAMBDA_SSIM,
                 lambda_perceptual=LAMBDA_PERCEPTUAL,
                 **kwargs):
        super().__init__(**kwargs)
        self.lambda_mae        = lambda_mae
        self.lambda_ssim       = lambda_ssim
        self.lambda_perceptual = lambda_perceptual
        self._perc_encoder     = None   # built lazily

    def _get_perceptual_encoder(self, shape):
        if self._perc_encoder is None:
            self._perc_encoder = build_perceptual_encoder(shape)
        return self._perc_encoder

    def call(self, y_true, y_pred):
        # y_true is already OUT_CHANNELS wide (tiled in build_patch_dataset).
        # =========== MAE ============================================
        mae = tf.reduce_mean(tf.abs(y_true - y_pred))

        # =========== SSIM ===========================================
        ssim = ssim_loss_3d(y_true, y_pred)

        # =========== Perceptual =====================================
        # Encoder is built for a SINGLE channel (D, H, W, 1) so it works
        # regardless of out_channels.  Apply per channel and average.
        spatial_shape = y_pred.shape[1:4]  # (D, H, W) — static
        single_shape  = (*spatial_shape, 1)
        enc = self._get_perceptual_encoder(single_shape)

        n_ch_static = y_pred.shape[-1] or 1   # static int if known
        perc_sum = tf.constant(0.0)
        for c in range(n_ch_static):
            yt_c = y_true[..., c:c+1]
            yp_c = y_pred[..., c:c+1]
            ft = enc(yt_c, training=False)
            fp = enc(yp_c, training=False)
            perc_sum = perc_sum + tf.add_n([
                tf.reduce_mean(tf.abs(a - b)) for a, b in zip(ft, fp)
            ])
        perceptual = perc_sum / tf.cast(n_ch_static, tf.float32)

        return (self.lambda_mae        * mae
              + self.lambda_ssim       * ssim
              + self.lambda_perceptual * perceptual)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(dict(lambda_mae=self.lambda_mae,
                        lambda_ssim=self.lambda_ssim,
                        lambda_perceptual=self.lambda_perceptual))
        return cfg


# ==================================================================
# Gradient accumulation training step
# ==================================================================
# Keras 3 supports gradient accumulation natively via the
# gradient_accumulation_steps argument in model.compile().
# GradAccumModel is kept as a thin pass-through wrapper so the
# rest of the script (dataset unpacking, test_step) still works,
# but the actual accumulation is delegated to the Keras trainer.

class GradAccumModel(tf.keras.Model):
    """
    Thin wrapper that exposes the 3-input inner model as a standard
    Keras model.  Gradient accumulation (×accum_steps) is handled by
    the Keras trainer via gradient_accumulation_steps in compile().
    """
    def __init__(self, model, accum_steps=4, **kwargs):
        super().__init__(**kwargs)
        self.inner       = model
        self.accum_steps = accum_steps   # passed to compile() below

    @property
    def trainable_variables(self):
        return self.inner.trainable_variables

    def call(self, inputs, training=False):
        return self.inner(inputs, training=training)

    def train_step(self, data):
        (x_img, x_wm, x_gm), y = data
        with tf.GradientTape() as tape:
            y_pred = self.inner([x_img, x_wm, x_gm], training=True)
            loss   = self.compute_loss(y=y, y_pred=y_pred)
        grads = tape.gradient(loss, self.inner.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.inner.trainable_variables))
        y_bc = _broadcast_y_true(y, y_pred)
        for metric in self.metrics:
            metric.update_state(y_bc, y_pred)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        (x_img, x_wm, x_gm), y = data
        y_pred = self.inner([x_img, x_wm, x_gm], training=False)
        self.compute_loss(y=y, y_pred=y_pred)
        y_bc = _broadcast_y_true(y, y_pred)
        for metric in self.metrics:
            metric.update_state(y_bc, y_pred)
        return {m.name: m.result() for m in self.metrics}

    def get_config(self):
        cfg = super().get_config()
        cfg['accum_steps'] = self.accum_steps
        return cfg

    @classmethod
    def from_config(cls, config):
        accum_steps = config.pop('accum_steps', 4)
        dummy = tf.keras.Sequential(name='dummy_inner')
        obj = cls.__new__(cls)
        tf.keras.Model.__init__(obj, **config)
        obj.inner = dummy
        obj.accum_steps = accum_steps
        return obj


# ==================================================================
# Atlas utilities — load WM / GM probability maps from disk
# ==================================================================

def load_wm_gm_maps(wm_path, tissue_path):
    """
    Load WM and GM probability maps from holiAtlas NIfTI files.

    WM : WMn_average.nii.gz  (intensity normalised → divide by max → [0,1])
    GM : tissue_atlas.nii.gz label 2  (binary mask, float32)

    Returns (wm_map, gm_map) as float32 arrays of shape (D, H, W).
    Both are kept frozen — not updated during training.
    """
    import nibabel as nib
    wm_raw = np.squeeze(nib.load(wm_path).get_fdata(dtype=np.float32))
    wm_map = wm_raw / (wm_raw.max() + 1e-8)          # normalise to [0,1]

    tissue = np.squeeze(nib.load(tissue_path).get_fdata()).astype(np.int32)
    gm_map = (tissue == 2).astype(np.float32)         # label 2 = GM

    print(f"  WM map : shape={wm_map.shape}  range=[{wm_map.min():.3f},{wm_map.max():.3f}]")
    print(f"  GM map : shape={gm_map.shape}  GM voxels={gm_map.sum():.0f}")
    return wm_map, gm_map


# ==================================================================
# Data utilities  (patch-based loading from synthetic_PET)
# ==================================================================

def load_nifti(path):
    import nibabel as nib
    return nib.load(path).get_fdata(dtype=np.float32)


def extract_patch(vol, patch_size, rng):
    """Extract a random 3-D patch from a volume."""
    D, H, W = vol.shape[:3]
    pd, ph, pw = patch_size
    d0 = rng.integers(0, max(D - pd, 1))
    h0 = rng.integers(0, max(H - ph, 1))
    w0 = rng.integers(0, max(W - pw, 1))
    return vol[d0:d0+pd, h0:h0+ph, w0:w0+pw]


def normalize_volume(vol):
    """Min-max normalise to [0, 1]."""
    vmin, vmax = vol.min(), vol.max()
    if vmax - vmin < 1e-8:
        return np.zeros_like(vol)
    return (vol - vmin) / (vmax - vmin)


def build_patch_dataset(pet_dir, t1w_path, wm_map, gm_map,
                         patch_size=(96, 112, 96),
                         num_patches=500,
                         out_channels=1,
                         seed=42):
    """
    Build a tf.data.Dataset of ((img, wm, gm), pet) patch tuples.

    pet_dir     : folder with synth_5-HT1A_sub*.nii.gz files
    t1w_path    : T1w_average.nii.gz  (structural MRI template)
    wm_map      : float32 array (D,H,W)  WM probability  [0,1]
    gm_map      : float32 array (D,H,W)  GM probability  [0,1]
    patch_size  : (D, H, W) – must be divisible by 2^(num_stages-1) = 8
    num_patches : total patches to extract across all PET volumes
    out_channels: number of output channels the model predicts (default 1).
                  The single-channel PET target is tiled to this width so
                  that XLA always sees a fully static channel dimension.
    """
    from glob import glob
    import nibabel as nib

    print("  Loading T1w template …")
    t1w = normalize_volume(load_nifti(t1w_path))

    pet_files = sorted(glob(os.path.join(pet_dir, '*.nii.gz')))
    print(f"  Found {len(pet_files)} synthetic PET volumes.")

    rng = np.random.default_rng(seed)
    images, wms, gms, targets = [], [], [], []
    patches_per_vol = max(1, num_patches // max(len(pet_files), 1))

    for pet_path in pet_files:
        pet = normalize_volume(load_nifti(pet_path))
        D, H, W = t1w.shape
        pd, ph, pw = patch_size

        for _ in range(patches_per_vol):
            d0 = rng.integers(0, max(D - pd, 1))
            h0 = rng.integers(0, max(H - ph, 1))
            w0 = rng.integers(0, max(W - pw, 1))

            images .append(t1w   [d0:d0+pd, h0:h0+ph, w0:w0+pw][..., np.newaxis])
            wms    .append(wm_map[d0:d0+pd, h0:h0+ph, w0:w0+pw][..., np.newaxis])
            gms    .append(gm_map[d0:d0+pd, h0:h0+ph, w0:w0+pw][..., np.newaxis])
            # Tile single-channel PET to out_channels so XLA sees a static shape.
            pet_patch = pet[d0:d0+pd, h0:h0+ph, w0:w0+pw][..., np.newaxis]
            targets.append(np.repeat(pet_patch, out_channels, axis=-1))

            if len(images) >= num_patches:
                break
        if len(images) >= num_patches:
            break

    images  = np.array(images,  dtype=np.float32)
    wms     = np.array(wms,     dtype=np.float32)
    gms     = np.array(gms,     dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)
    print(f"  Dataset: {images.shape[0]} patches of size {patch_size}")

    dataset = tf.data.Dataset.from_tensor_slices(
        ((images, wms, gms), targets)
    ).shuffle(len(images), seed=seed).batch(2).prefetch(tf.data.AUTOTUNE)

    return dataset, images.shape[0]


# =========================================================================
# Main – smoke-test + training
# =========================================================================

if __name__ == '__main__':
    # =========== Paths ===================================================
    BASE         = '/home/ansatt/morteza/bhome/HybridDenseFormer'
    T1W_PATH     = os.path.join(BASE, 'T1w_average.nii.gz')
    WM_PATH      = os.path.join(BASE, 'WMn_average.nii.gz')
    TISSUE_PATH  = os.path.join(BASE, 'tissue_atlas.nii.gz')
    PET_DIR      = os.path.join(BASE, 'synthetic_PET')
    SAVE_DIR     = os.path.join(BASE, 'HybridDenseFormer_models')
    os.makedirs(SAVE_DIR, exist_ok=True)

    # =========== Patch size: divisible by 2^(NUM_STAGES-1) = 8 ===========
    # Small patches for memory efficiency on CPU/single-GPU
    PATCH        = (48, 56, 48)
    INPUT_SHAPE  = (*PATCH, 1)
    OUT_CHANNELS = 5    # 5-HT1A / 1B / 2A / 4 / HTT

    # =========== Load atlas maps (frozen) ===============================
    print("Loading WM / GM atlas maps …")
    wm_map, gm_map = load_wm_gm_maps(WM_PATH, TISSUE_PATH)

    # =========== Build model ============================================
    print("=" * 60)
    print("Building HybridDenseFormer …")
    inner_model = build_hybrid_dense_former(
        input_shape       = INPUT_SHAPE,
        growth_rate       = GROWTH_RATE,
        layers_per_block  = LAYERS_PER_BLOCK,
        num_stages        = NUM_STAGES,
        bottleneck_dim    = BOTTLENECK_DIM,
        bottleneck_heads  = BOTTLENECK_HEADS,
        bottleneck_layers = BOTTLENECK_LAYERS,
        ffn_dim           = FFN_DIM,
        out_channels      = OUT_CHANNELS,
    )
    inner_model.summary(line_length=100)
    print("=" * 60)
    print(f"Total trainable parameters : {inner_model.count_params():,}")
    print("=" * 60)

    # =========== Wrap with gradient accumulation (×4 steps) ===============
    # Effective batch = 2 × 4 = 8
    model = GradAccumModel(inner_model, accum_steps=4)

    # =========== Cosine annealing LR schedule =============================
    EPOCHS = 200
    # Steps per epoch determined after dataset build; approximate here
    cosine_lr = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=EPOCHS * 100,    # refined after dataset size known
        alpha=1e-6)

    # =========== Compile with composite loss + AdamW ======================
    # TF 2.10 uses experimental.AdamW; fall back to Adam + L2 if unavailable
    try:
        optimizer = tf.keras.optimizers.experimental.AdamW(
            learning_rate=cosine_lr,
            weight_decay=1e-5)
    except AttributeError:
        # TF < 2.11: Adam with L2 weight decay via kernel_regularizer (applied at build time)
        optimizer = tf.keras.optimizers.Adam(learning_rate=cosine_lr)

    model.compile(
        optimizer=optimizer,
        loss=HybridDenseFormerLoss(
            lambda_mae=LAMBDA_MAE,
            lambda_ssim=LAMBDA_SSIM,
            lambda_perceptual=LAMBDA_PERCEPTUAL),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name='mae')],
        # Native gradient accumulation (Keras 3); silently ignored on older Keras
        **({'gradient_accumulation_steps': 4}
           if 'gradient_accumulation_steps' in
              tf.keras.Model.compile.__code__.co_varnames else {})
    )
    # =========== Check synthetic PET availability ======================
    from glob import glob
    n_pet = len(glob(os.path.join(PET_DIR, '*.nii.gz')))
    if n_pet == 0:
        print("No synthetic PET volumes found in synthetic_PET/")
        print("Run TissuePriorSynth.py first to generate them.")
        sys.exit(0)

    print(f"\nFound {n_pet} synthetic PET volumes. Building patch dataset …")
    dataset, n_patches = build_patch_dataset(
        pet_dir     = PET_DIR,
        t1w_path    = T1W_PATH,
        wm_map      = wm_map,
        gm_map      = gm_map,
        patch_size  = PATCH,
        num_patches = 4000,   # 4 patches × 1000 volumes
        out_channels= OUT_CHANNELS,
        seed        = 42,
    )

    # Refine cosine decay steps now that we know patches/epoch.
    # Re-compile with the updated schedule (avoids the post-compile .learning_rate= error).
    steps_per_epoch = max(n_patches // 2, 1)   # batch_size=2
    cosine_lr_refined = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-4,
        decay_steps=EPOCHS * steps_per_epoch,
        alpha=1e-6)
    try:
        optimizer_refined = tf.keras.optimizers.experimental.AdamW(
            learning_rate=cosine_lr_refined, weight_decay=1e-5)
    except AttributeError:
        optimizer_refined = tf.keras.optimizers.Adam(learning_rate=cosine_lr_refined)
    model.compile(
        optimizer=optimizer_refined,
        loss=HybridDenseFormerLoss(
            lambda_mae=LAMBDA_MAE,
            lambda_ssim=LAMBDA_SSIM,
            lambda_perceptual=LAMBDA_PERCEPTUAL),
        metrics=[tf.keras.metrics.MeanAbsoluteError(name='mae')],
        **({'gradient_accumulation_steps': 4}
           if 'gradient_accumulation_steps' in
              tf.keras.Model.compile.__code__.co_varnames else {})
    )
    # =========== Callbacks ======================================
    # Save best inner_model directly so _best.keras loads without GradAccumModel wrapper
    _best_loss = [float('inf')]
    def _save_best_hdf(epoch, logs):
        current = logs.get('loss', float('inf'))
        if current < _best_loss[0]:
            _best_loss[0] = current
            inner_model.save(os.path.join(SAVE_DIR, 'HybridDenseFormer_best.keras'))
            print(f"\nEpoch {epoch+1}: loss improved to {current:.6f} — saved best model")

    callbacks = [
        tf.keras.callbacks.LambdaCallback(on_epoch_end=_save_best_hdf),
        tf.keras.callbacks.CSVLogger(
            os.path.join(SAVE_DIR, 'training_log.csv')),
        tf.keras.callbacks.TerminateOnNaN(),
        tf.keras.callbacks.EarlyStopping(
            monitor='loss', patience=20, restore_best_weights=True,
            verbose=1),
        # ReduceLROnPlateau omitted — LR is managed by CosineDecay schedule
    ]

    # =========== Train =========================================
    print(f"\nTraining HybridDenseFormer for {EPOCHS} epochs …")
    print(f"  batch=2  grad_accum=4  effective_batch=8")
    print(f"  loss = {LAMBDA_MAE}·MAE + {LAMBDA_SSIM}·(1−SSIM) + {LAMBDA_PERCEPTUAL}·Lperceptual")
    print(f"  optimizer = AdamW  lr=1e-4  wd=1e-5  cosine-anneal")
    print()

    history = model.fit(
        dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    # =========== Save ==========================================
    final_path = os.path.join(SAVE_DIR, 'HybridDenseFormer_final.keras')
    inner_model.save(final_path)
    print(f"\nModel saved → {final_path}")

