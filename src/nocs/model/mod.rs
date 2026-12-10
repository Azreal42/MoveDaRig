//! Native Rust + CUDA `NocsPoseNet` (dual-backbone DINOv3 + frozen V-JEPA 2.1,
//! alternating cross-view/canonical ViewBlocks, 1D-RoPE temporal attention, DPT/FPN decoder,
//! and optional P3/P4 `RigAgnosticJointPrior`).

mod blocks;
mod config;
mod forward;
mod init;

pub use config::{
    DEFAULT_CHECKPOINT_PATH, NocsModelConfig, NocsOutput, ParamGroupSpec, apply_1d_rope,
    fourier_encode_3d,
};
pub use init::NocsPoseNet;
