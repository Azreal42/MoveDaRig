//! Configuration, output structs, Fourier 3D encoding, and 1D-RoPE helpers for `NocsPoseNet`.

use crate::model::vjepa::DEFAULT_VJEPA_DIR;
use std::f64::consts::PI;
use tch::{Kind, Tensor};

pub const DEFAULT_CHECKPOINT_PATH: &str = "models/model_p4_mono.safetensors";

#[derive(Clone, Debug)]
pub struct NocsModelConfig {
    pub backbone_dir: Option<String>,
    pub img_size: i64,
    pub out_size: i64,
    pub hidden_dim: i64,
    pub num_transformer_layers: usize,
    pub num_heads: i64,
    pub mlp_ratio: f64,
    pub fourier_freqs: i64,
    pub unfreeze_backbone_blocks: usize,
    pub tap_layers: [usize; 4],
    pub bf16: bool,
    pub fused_kernels: bool,
    pub use_cuda_graph: bool,
    pub use_vjepa_adapter: bool,
    pub vjepa_dim: i64,
    /// Dual-backbone DINOv3 + frozen V-JEPA 2.1 (`[b2, b5, b8]`) feature fusion.
    pub use_vjepa_v5: bool,
    pub vjepa_dir: String,
    pub vjepa_taps: Vec<usize>,
    pub vjepa_gate_init: f64,
    /// Built-in 1D-RoPE factorized temporal attention across ordered video frames.
    pub use_temporal: bool,
    pub num_temporal_layers: usize,
    /// High-resolution post-`up_96` occlusion-safe refinement head.
    pub use_hi_refine: bool,
    /// P3/P4 rig-agnostic root-relative kinematic completion prior (`12.33M` params).
    pub use_joint_prior: bool,
}

impl Default for NocsModelConfig {
    fn default() -> Self {
        Self {
            backbone_dir: None,
            img_size: 512,
            out_size: 128,
            hidden_dim: 384,
            num_transformer_layers: 6,
            num_heads: 6,
            mlp_ratio: 4.0,
            fourier_freqs: 6,
            unfreeze_backbone_blocks: 0,
            tap_layers: [3, 6, 9, 12],
            bf16: true,
            fused_kernels: true,
            use_cuda_graph: false,
            use_vjepa_adapter: false,
            vjepa_dim: 768,
            use_vjepa_v5: false,
            vjepa_dir: DEFAULT_VJEPA_DIR.to_owned(),
            vjepa_taps: vec![0, 1, 2],
            vjepa_gate_init: 0.1,
            use_temporal: false,
            num_temporal_layers: 2,
            use_hi_refine: false,
            use_joint_prior: false,
        }
    }
}

pub struct NocsOutput {
    pub nocs: Tensor,
    pub nocs_attn: Tensor,
    pub z_rel: Tensor,
    pub log_sigma_nocs: Tensor,
    pub log_sigma_z: Tensor,
    pub conf_nocs: Tensor,
    pub conf_z: Tensor,
    pub fg_logit: Tensor,
    pub fg_prob: Tensor,
    /// Optional post-`ViewBlocks` + V-JEPA + temporal query tokens `[B, Cq*G*G, D]` (`return_tokens=true`).
    pub q_tokens: Option<Tensor>,
}

pub struct ParamGroupSpec {
    pub name: String,
    pub tensor: Tensor,
    pub lr_scale: f64,
    pub weight_decay: f64,
}

pub fn fourier_encode_3d(x: &Tensor, num_freqs: i64) -> Tensor {
    let freqs = Tensor::pow_scalar(2.0f64, &Tensor::arange(num_freqs, (x.kind(), x.device()))) * PI;
    let angles = x.unsqueeze(-1) * freqs;
    let mut flat_shape = x.size();
    let last = flat_shape.len() - 1;
    flat_shape[last] = 3 * num_freqs;
    let sin_v = angles.sin().reshape(&flat_shape);
    let cos_v = angles.cos().reshape(&flat_shape);
    Tensor::cat(&[x, &sin_v, &cos_v], -1)
}

/// Apply 1D rotary positional embedding along sequence axis `T` of `[B, H, T, D]`.
pub fn apply_1d_rope(x: &Tensor) -> Tensor {
    let s = x.size();
    let (b, h, t, d) = (s[0], s[1], s[2], s[3]);
    let half = d / 2;
    let opts = (Kind::Float, x.device());
    let pos = Tensor::arange(t, opts);
    let omega = Tensor::arange(half, opts) / (half as f64);
    let inv_freq = Tensor::pow_scalar(10000.0f64, &-omega);
    let freq = pos.unsqueeze(-1) * inv_freq.unsqueeze(0);
    let cos = freq
        .cos()
        .repeat_interleave_self_int(2, -1, None)
        .to_kind(x.kind())
        .unsqueeze(0)
        .unsqueeze(0);
    let sin = freq
        .sin()
        .repeat_interleave_self_int(2, -1, None)
        .to_kind(x.kind())
        .unsqueeze(0)
        .unsqueeze(0);
    let pairs = x.reshape([b, h, t, half, 2]);
    let y1 = pairs.select(-1, 0);
    let y2 = pairs.select(-1, 1);
    let rot90 = Tensor::stack(&[-&y2, y1], -1).reshape([b, h, t, d]);
    x * cos + rot90 * sin
}
