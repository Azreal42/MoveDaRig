//! Solver configuration and dense correspondence batch container.

use tch::Tensor;

#[derive(Clone, Copy, Debug)]
pub struct SolverConfig {
    pub sample_grid: i64,
    pub compact_fg: bool,
    pub max_fg_points_per_view: i64,
    pub distal_stratify_bonus: i64,
    pub fg_threshold: f64,
    pub max_rest_dist_ratio: f64,
    pub knn_skin_k: i64,
    pub kabsch_iters: usize,
    pub kabsch_huber_delta: f64,
    pub multi_hyp_root: bool,
    pub rigid_lm_iters: usize,
    pub lm_iters: usize,
    pub lm_damping_init: f64,
    pub lm_damping_min: f64,
    pub lm_damping_max: f64,
    pub weight_2d: f64,
    pub weight_3d: f64,
    pub huber_2d_delta: f64,
    pub huber_3d_delta: f64,
    pub reg_nonroot: f64,
    pub reg_unobserved: f64,
    pub min_joint_obs: f64,
    pub leaf_reg_mult: f64,
    pub coarse_huber_mult: f64,
    pub silhouette_hyp_weight: f64,
    pub silhouette_lm_weight: f64,
    pub temporal_weight: f64,
    pub temporal_root_weight: f64,
    pub rts_smooth: bool,
    pub rts_q_trans: Option<f64>,
    pub rts_q_rot: Option<f64>,
    pub ground_floor_weight: f64,
    pub foot_plant_weight: f64,
    pub bilateral_noncross_weight: f64,
    pub max_joint_angle_rad: f64,
    pub joint_limit_weight: f64,
    pub fps: f64,
    pub max_step_rad: f64,
    // P1 monocular solver upgrades (inactive for V>=2 stereo)
    pub mono_centered_depth: bool,
    pub mono_ray_space_2d: bool,
    pub mono_global_depth_weight: f64,
    pub mono_silhouette_weight: f64,
    // P3 visibility-adaptive rig-agnostic kinematic completion prior weights
    pub joint_prior_rot_weight: f64,
    pub joint_prior_pos_weight: f64,
    // Anisotropic null-space monocular regularization (inactive when <= 0.0 or V >= 2)
    pub mono_aniso_tau: f64,
    pub mono_aniso_reg_inplane: f64,
    pub mono_aniso_temp_ratio: f64,
    pub mono_aniso_p3_damp: f64,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self {
            sample_grid: 128,
            compact_fg: true,
            max_fg_points_per_view: 1024,
            distal_stratify_bonus: 384,
            fg_threshold: 0.45,
            max_rest_dist_ratio: 0.25,
            knn_skin_k: 3,
            kabsch_iters: 5,
            kabsch_huber_delta: 0.15,
            multi_hyp_root: true,
            rigid_lm_iters: 8,
            lm_iters: 16,
            lm_damping_init: 1e-2,
            lm_damping_min: 1e-5,
            lm_damping_max: 1e3,
            weight_2d: 10.0,
            weight_3d: 0.4,
            huber_2d_delta: 0.04,
            huber_3d_delta: 0.12,
            reg_nonroot: 0.6,
            reg_unobserved: 14.0,
            min_joint_obs: 4.0,
            leaf_reg_mult: 1.25,
            coarse_huber_mult: 2.5,
            silhouette_hyp_weight: 0.3,
            silhouette_lm_weight: 20.0,
            temporal_weight: 0.0,
            temporal_root_weight: 0.0,
            rts_smooth: true,
            rts_q_trans: None,
            rts_q_rot: None,
            ground_floor_weight: 0.0,
            foot_plant_weight: 0.0,
            bilateral_noncross_weight: 400.0,
            max_joint_angle_rad: 2.35,
            joint_limit_weight: 10.0,
            fps: 24.0,
            max_step_rad: 0.55,
            mono_centered_depth: false,
            mono_ray_space_2d: false,
            mono_global_depth_weight: 0.05,
            mono_silhouette_weight: 0.0,
            joint_prior_rot_weight: 0.0,
            joint_prior_pos_weight: 0.0,
            mono_aniso_tau: 0.0,
            mono_aniso_reg_inplane: 0.12,
            mono_aniso_temp_ratio: 0.75,
            mono_aniso_p3_damp: 0.20,
        }
    }
}

pub struct Correspondences {
    pub rest_points: Tensor,  // [B, M, 3]
    pub skin_indices: Tensor, // [B, M, K] i64
    pub skin_weights: Tensor, // [B, M, K] f32
    pub target_3d: Tensor,    // [B, M, 3]
    pub ray_uv: Tensor,       // [B, M, 2]
    pub cam_r: Tensor,        // [B, M, 3, 3]
    pub cam_t: Tensor,        // [B, M, 3]
    pub weight_3d: Tensor,    // [B, M]
    pub weight_2d: Tensor,    // [B, M]
    pub valid: Tensor,        // [B, M] bool
    pub pred_fg: Option<Tensor>,
    pub view_w2c: Option<Tensor>,
    pub view_k: Option<Tensor>,
    pub view_res: Option<Tensor>,
    pub view_idx: Option<Tensor>,
    pub ray_scale: Option<Tensor>,
}

impl Correspondences {
    pub fn narrow_batch(&self, start: i64, len: i64) -> Self {
        Self {
            rest_points: self.rest_points.narrow(0, start, len),
            skin_indices: self.skin_indices.narrow(0, start, len),
            skin_weights: self.skin_weights.narrow(0, start, len),
            target_3d: self.target_3d.narrow(0, start, len),
            ray_uv: self.ray_uv.narrow(0, start, len),
            cam_r: self.cam_r.narrow(0, start, len),
            cam_t: self.cam_t.narrow(0, start, len),
            weight_3d: self.weight_3d.narrow(0, start, len),
            weight_2d: self.weight_2d.narrow(0, start, len),
            valid: self.valid.narrow(0, start, len),
            pred_fg: self.pred_fg.as_ref().map(|t| t.narrow(0, start, len)),
            view_w2c: self.view_w2c.as_ref().map(|t| t.narrow(0, start, len)),
            view_k: self.view_k.as_ref().map(|t| t.narrow(0, start, len)),
            view_res: self.view_res.as_ref().map(|t| t.narrow(0, start, len)),
            view_idx: self.view_idx.as_ref().map(|t| t.narrow(0, start, len)),
            ray_scale: self.ray_scale.as_ref().map(|t| t.narrow(0, start, len)),
        }
    }
}
