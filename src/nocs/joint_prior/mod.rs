//! P3/P4: Rig-Agnostic Root-Relative Stage-1-Conditioned Kinematic Completion Prior (`12.33M` params).
//!
//! Pure Rust + CUDA implementation for monocular and occluded-joint completion.
//!
//! Predicts full-skeleton root-relative 3D joint positions and bone-axis-invariant physical bone
//! rotations relative to the root frame:
//! - `R_root_rel[j] = R_world_phys[root]^T @ R_world_phys[j]` in `SO(3)`
//! - `p_root_rel[j] = R_world_phys[root]^T @ (p_world[j] - p_world[root]) / mesh_scale`
//!
//! Analytic inversion `R_local[j] = A0[j]^T (R_root_rel[parent]^T R_root_rel[j]) A0[j]` recovers
//! exact local `SO(3)` rotations on any unseen rig (including `det = -1` reflected limbs) with zero
//! joint names, zero species IDs, and zero animated reference frames.

mod descriptors;
mod loss;
mod network;

pub use descriptors::{
    JointPriorConfig, JointPriorLossMetrics, JointPriorOutput, RigGraphDescriptors,
    compute_joint_obs_ratio, extract_rig_graph_descriptors, jw_to_root_rel_pose,
    local_rot_to_phys_rot, matrix_to_rot6d, mirror_rig_graph_descriptors_x, mirror_x_mat,
    mirror_x_vec, orthonormal_frame, phys_rot_to_local_rot, rot6d_to_matrix,
};
pub use loss::compute_joint_prior_loss;
pub use network::RigAgnosticJointPrior;
