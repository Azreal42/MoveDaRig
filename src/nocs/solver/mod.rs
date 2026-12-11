//! Zero-shot analytical batched GPU Levenberg-Marquardt LBS/IK solver (P1–P4 + RTS).
//!
//! 1. Compact stratified dense foreground correspondence extraction (`g128`, focal-invariant `ray_scale`)
//!    & k-NN rest-surface skinning binding ([`correspondences`]).
//! 2. IRLS Huber-weighted Kabsch SVD + closed-form ray-triangulated translation + 9-yaw silhouette
//!    check + 6-DOF rigid PnP/LM ([`rigid`]).
//! 3. Analytical Lie-algebra `so(3)` LM over calibrated 2D rays + 3D/centered depth + multi-view (`V>=2`)
//!    or deadzoned bidirectional monocular (`V==1`) silhouette + bilateral LCA non-crossing & trunk
//!    anti-flip + chirality ray gate + soft 135° angle limit + optional ground/foot-plant contacts
//!    + visibility-adaptive P3 `RigAgnosticJointPrior` fusion ([`constraints`], [`aniso`], [`lm_terms`], [`lm`]).
//! 4. Warm-started video tracking + 64-frame chunked bidirectional geodesic midpoint + confidence-weighted
//!    constant-velocity RTS Kalman smoother (`global_trans`) & cut-locus-free `SO(3)` manifold smoother
//!    ([`video_smoother`]).

mod aniso;
mod config;
mod constraints;
mod correspondences;
mod lm;
mod lm_terms;
mod rigid;
mod video_smoother;

pub use config::{Correspondences, SolverConfig};
pub use constraints::{
    analytical_lbs_jacobian, detect_bilateral_pairs, detect_ground_contacts, find_planted_contacts,
};
pub use correspondences::{
    extract_correspondences, merge_correspondences_filtered, merge_correspondences_roi,
    ray_space_scale,
};
pub use lm::{solve_poses_lm, solve_poses_lm_full};
pub use rigid::solve_kabsch_root;
pub use video_smoother::{
    rts_smooth_cv, rts_smooth_so3_manifold, solve_video_lm, solve_video_lm_full,
    video_observation_precision,
};
