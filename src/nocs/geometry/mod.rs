//! Exact GPU FK/LBS, native CUDA front-surface NOCS/depth rasterization, Plücker rays, and R8 metrics.

mod camera;
mod metrics;
mod rig;
mod so3;

pub use camera::{
    RasterResult, compute_plucker_rays, fill_canonical_patch_geometry, project_points,
    rasterize_front_nocs_depth, rasterize_mesh_rgb,
};
pub use metrics::{R8Metrics, evaluate_r8_metrics};
pub use rig::{
    CanonicalCpuData, PreparedNocsRig, RigMeta, fk_from_matrices, infer_global_translation,
    lbs_deform_points, sample_surface_anchors,
};
pub use so3::{geodesic_degrees, rodrigues_exp, skew_symmetric, so3_log};
