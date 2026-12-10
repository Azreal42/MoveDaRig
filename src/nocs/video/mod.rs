//! Pure Rust + CUDA video/clip inference: Pass-2 tight crop-zoom, Stage-2 co-cropped
//! render-and-compare cascade, windowed `RigAgnosticJointPrior` (P3/P4), FP64 RTS smoothing,
//! and seamless-loop / root-motion post-processing.

mod camera;
mod cascade;
mod crops;
mod io;
mod pipeline;
mod stages;

pub const VIEWS: [&str; 2] = ["front", "side"];
pub const DEFAULT_GOLDEN_IMG_SIZE: i64 = 512;
pub const DEFAULT_GOLDEN_OUT_SIZE: i64 = 128;
pub const DEFAULT_CASCADE_MIN_SOURCE_PX: i64 = 384;

pub use camera::{
    camera_near_far, clamp_plucker_k, crop_calibrated_depth, crop_pinhole_camera,
    mirror_world_x_camera, needs_stereo_x_mirror,
};
pub use cascade::bake_vertex_albedo_from_canonical;
pub use crops::{compute_fg_crop_boxes, compute_local_roi_boxes};
pub use io::{
    CameraData, CanonTokens, FrameView, MotionCanonical, PairedFrame, apply_wsp_script_to_model,
    load_motion_canonical, read_paired_frames, serialize_clip_predictions,
};
pub use pipeline::{CropZoomDiag, VideoInferConfig, VideoInferResult, infer_paired_sequence};
