//! Zero-shot analytical batched GPU Levenberg-Marquardt LBS/IK solver (P1–P4 + RTS).
//!
//! Pure Rust + CUDA inference solver:
//! 1. Compact stratified dense foreground correspondence extraction (`g128`, focal-invariant `ray_scale`)
//!    & k-NN rest-surface skinning binding.
//! 2. IRLS Huber-weighted Kabsch SVD + closed-form ray-triangulated translation + 9-yaw silhouette
//!    check + 6-DOF rigid PnP/LM (supporting P1 unbiased 3D ray-space & centroid-relative depth).
//! 3. Analytical Lie-algebra `so(3)` LM over calibrated 2D rays + 3D/centered depth + multi-view (`V>=2`)
//!    or deadzoned bidirectional monocular (`V==1`) silhouette + bilateral LCA non-crossing & trunk
//!    anti-flip + chirality ray gate + soft 135° angle limit + optional ground/foot-plant contacts
//!    + visibility-adaptive P3 `RigAgnosticJointPrior` fusion.
//! 4. Warm-started video tracking + 64-frame chunked bidirectional geodesic midpoint + confidence-weighted
//!    constant-velocity RTS Kalman smoother (`global_trans`) & cut-locus-free `SO(3)` manifold smoother.

use super::geometry::{
    PreparedNocsRig, fk_from_matrices, lbs_deform_points, rodrigues_exp, skew_symmetric, so3_log,
};
use std::collections::HashSet;
use tch::{Device, Kind, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct SolverConfig {
    pub sample_grid: i64,
    pub compact_fg: bool,
    pub max_fg_points_per_view: i64,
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

#[allow(clippy::too_many_arguments)]
pub fn extract_correspondences(
    rig: &PreparedNocsRig,
    pred_nocs: &Tensor,      // [B, C, 3, H, W]
    pred_z_rel: &Tensor,     // [B, C, 1, H, W]
    pred_conf_nocs: &Tensor, // [B, C, 1, H, W]
    pred_conf_z: &Tensor,    // [B, C, 1, H, W]
    pred_fg: &Tensor,        // [B, C, 1, H, W]
    w2c: &Tensor,            // [B, C, 4, 4]
    k: &Tensor,              // [B, C, 3, 3]
    res: &Tensor,            // [B, C, 2]
    near: &Tensor,           // [B, C]
    far: &Tensor,            // [B, C]
    cfg: SolverConfig,
) -> Correspondences {
    let _ng = tch::no_grad_guard();
    let s = pred_nocs.size();
    let (b, c, h, w) = (s[0], s[1], s[3], s[4]);
    let dev = pred_nocs.device();
    let opts = (Kind::Float, dev);

    let pred_nocs = pred_nocs.to_kind(Kind::Float);
    let pred_z_rel = pred_z_rel.to_kind(Kind::Float);
    let pred_conf_nocs = pred_conf_nocs.to_kind(Kind::Float).clamp(1e-4, 1e3);
    let pred_conf_z = pred_conf_z.to_kind(Kind::Float).clamp(1e-4, 1e3);
    let pred_fg = pred_fg.to_kind(Kind::Float);
    let w2c_f = w2c.to_kind(Kind::Float);
    let k_f = k.to_kind(Kind::Float);
    let res_f = res.to_kind(Kind::Float);
    let near_f = near.to_kind(Kind::Float);
    let far_f = far.to_kind(Kind::Float);

    let ys = (Tensor::arange(h, opts) + 0.5) / (h as f64);
    let xs = (Tensor::arange(w, opts) + 0.5) / (w as f64);
    let grid = Tensor::meshgrid_indexing(&[ys, xs], "ij");
    let yy = &grid[0];
    let xx = &grid[1];

    let k_inv = Tensor::linalg_inv(&k_f);
    let d_ref = (&near_f + &far_f) * 0.5;

    let fg_plane = pred_fg.select(2, 0); // [B, C, H, W]
    let fg_ok = fg_plane.gt(cfg.fg_threshold);
    let cn_plane = pred_conf_nocs.select(2, 0);
    let neg_ones = Tensor::full_like(&fg_plane, -1.0);
    let score = (&cn_plane * &fg_plane).where_self(&fg_ok, &neg_ones);
    let fg_flat = fg_ok.reshape([b, c, h * w]);

    let g = cfg.sample_grid.min(h).min(w);
    let (top_idx, sel_fg, p_per_view) = if cfg.compact_fg {
        let (cand_idx, cand_fg) = if g == h && g == w {
            let idx = Tensor::arange(h * w, (Kind::Int64, dev))
                .reshape([1, 1, h * w])
                .expand([b, c, h * w], false);
            (idx, fg_flat.shallow_clone())
        } else if h % g == 0 && w % g == 0 {
            let sh = h / g;
            let sw = w / g;
            let score_cells = score
                .reshape([b, c, g, sh, g, sw])
                .permute([0, 1, 2, 4, 3, 5])
                .reshape([b, c, g * g, sh * sw]);
            let best_in_cell = score_cells.argmax(-1, false);
            let gy = Tensor::arange(g, (Kind::Int64, dev))
                .unsqueeze(1)
                .expand([g, g], false)
                .reshape([-1]);
            let gx = Tensor::arange(g, (Kind::Int64, dev))
                .unsqueeze(0)
                .expand([g, g], false)
                .reshape([-1]);
            let ci = (gy.unsqueeze(0).unsqueeze(0) * sh + best_in_cell.floor_divide_scalar(sw)) * w
                + (gx.unsqueeze(0).unsqueeze(0) * sw + best_in_cell.remainder(sw));
            let cf = fg_flat.gather(2, &ci, false);
            (ci, cf)
        } else {
            let ys_i = Tensor::linspace(0.0, (h - 1) as f64, g, opts).to_kind(Kind::Int64);
            let xs_i = Tensor::linspace(0.0, (w - 1) as f64, g, opts).to_kind(Kind::Int64);
            let mg = Tensor::meshgrid_indexing(&[ys_i, xs_i], "ij");
            let ci = (&mg[0] * w + &mg[1])
                .reshape([1, 1, -1])
                .expand([b, c, -1], false)
                .contiguous();
            let cf = fg_flat.gather(2, &ci, false);
            (ci, cf)
        };
        let fg_counts = cand_fg.sum_dim_intlist([-1i64].as_slice(), false, None);
        let max_fg = if fg_counts.numel() > 0 {
            fg_counts.max().int64_value(&[])
        } else {
            0
        };
        let pv = max_fg.min(cfg.max_fg_points_per_view).max(1);
        let ti = Tensor::zeros([b, c, pv], (Kind::Int64, dev));
        let sf = Tensor::zeros([b, c, pv], (Kind::Bool, dev));
        for bi in 0..b {
            for ci in 0..c {
                let nz = cand_fg.select(0, bi).select(0, ci).nonzero().squeeze_dim(-1);
                let n_k = nz.size()[0];
                if n_k == 0 {
                    continue;
                }
                let src_row = cand_idx.select(0, bi).select(0, ci);
                if n_k <= pv {
                    let vals = src_row.index_select(0, &nz);
                    let _ = ti.select(0, bi).select(0, ci).narrow(0, 0, n_k).copy_(&vals);
                    let _ = sf.select(0, bi).select(0, ci).narrow(0, 0, n_k).fill_(1);
                } else {
                    let pick = Tensor::linspace(0.0, (n_k - 1) as f64, pv, opts)
                        .round()
                        .to_kind(Kind::Int64);
                    let sel = nz.index_select(0, &pick);
                    let vals = src_row.index_select(0, &sel);
                    let _ = ti.select(0, bi).select(0, ci).copy_(&vals);
                    let _ = sf.select(0, bi).select(0, ci).fill_(1);
                }
            }
        }
        (ti, sf, pv)
    } else if h % g == 0 && w % g == 0 {
        let sh = h / g;
        let sw = w / g;
        let score_cells = score
            .reshape([b, c, g, sh, g, sw])
            .permute([0, 1, 2, 4, 3, 5])
            .reshape([b, c, g * g, sh * sw]);
        let best_in_cell = score_cells.argmax(-1, false);
        let gy = Tensor::arange(g, (Kind::Int64, dev))
            .unsqueeze(1)
            .expand([g, g], false)
            .reshape([-1]);
        let gx = Tensor::arange(g, (Kind::Int64, dev))
            .unsqueeze(0)
            .expand([g, g], false)
            .reshape([-1]);
        let iy = gy.unsqueeze(0).unsqueeze(0) * sh + best_in_cell.floor_divide_scalar(sw);
        let ix = gx.unsqueeze(0).unsqueeze(0) * sw + best_in_cell.remainder(sw);
        let ti = iy * w + ix;
        let sf = fg_flat.gather(2, &ti, false);
        (ti, sf, g * g)
    } else {
        let ys_i = Tensor::linspace(0.0, (h - 1) as f64, g.min(h), opts).to_kind(Kind::Int64);
        let xs_i = Tensor::linspace(0.0, (w - 1) as f64, g.min(w), opts).to_kind(Kind::Int64);
        let mg = Tensor::meshgrid_indexing(&[ys_i, xs_i], "ij");
        let ti = (&mg[0] * w + &mg[1])
            .reshape([1, 1, -1])
            .expand([b, c, -1], false)
            .contiguous();
        let pv = ti.size()[2];
        let sf = fg_flat.gather(2, &ti, false);
        (ti, sf, pv)
    };
    let m = c * p_per_view;

    let nocs_flat = pred_nocs.reshape([b, c, 3, h * w]).permute([0, 1, 3, 2]);
    let zrel_flat = pred_z_rel.reshape([b, c, h * w]);
    let cn_flat = pred_conf_nocs.reshape([b, c, h * w]);
    let cz_flat = pred_conf_z.reshape([b, c, h * w]);

    let idx3 = top_idx.unsqueeze(-1).expand([b, c, p_per_view, 3], false);
    let sel_nocs = nocs_flat.gather(2, &idx3, false);
    let sel_zrel = zrel_flat.gather(2, &top_idx, false);
    let sel_cn = cn_flat.gather(2, &top_idx, false);
    let sel_cz = cz_flat.gather(2, &top_idx, false);

    let ux_flat = xx.reshape([1, 1, h * w]).expand([b, c, h * w], false);
    let uy_flat = yy.reshape([1, 1, h * w]).expand([b, c, h * w], false);
    let u_px = ux_flat.gather(2, &top_idx, false) * res_f.narrow(2, 0, 1);
    let v_px = uy_flat.gather(2, &top_idx, false) * res_f.narrow(2, 1, 1);
    let pix = Tensor::stack(&[&u_px, &v_px, &Tensor::ones_like(&u_px)], -1);
    let rays = pix.matmul(&k_inv.transpose(-1, -2));
    let ray_uv = rays.narrow(-1, 0, 2);

    let z_raw = d_ref.unsqueeze(-1) + &sel_zrel * rig.mesh_scale;
    let z_min = (&near_f * 0.5).unsqueeze(-1);
    let z_max = (&far_f * 1.5).unsqueeze(-1);
    let z_abs = z_raw.maximum(&z_min).minimum(&z_max);
    let p_cam = &rays * z_abs.unsqueeze(-1);

    let r_w2c = w2c_f.narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t_w2c = w2c_f.narrow(-2, 0, 3).select(-1, 3);
    let p_world = (&p_cam - t_w2c.unsqueeze(2)).matmul(&r_w2c);

    let pred_rest_m =
        (rig.mesh_center.view([1, 1, 1, 3]) + &sel_nocs * rig.mesh_scale).reshape([b, m, 3]);

    let v_cnt = rig.vertices.size()[0];
    let k_nn = cfg.knn_skin_k.min(v_cnt);
    let mut dists_list = Vec::new();
    let mut nn_idx_list = Vec::new();
    let mut b_s = 0i64;
    while b_s < b {
        let b_e = (b_s + 16).min(b);
        let nb = b_e - b_s;
        let d_mat = Tensor::cdist(
            &pred_rest_m.narrow(0, b_s, nb),
            &rig.vertices.unsqueeze(0).expand([nb, v_cnt, 3], false),
            2.0,
            None,
        );
        let (dk, ik) = d_mat.topk(k_nn, -1, false, true);
        dists_list.push(dk);
        nn_idx_list.push(ik);
        b_s = b_e;
    }
    let nn_dists = Tensor::cat(&dists_list, 0);
    let nn_idx = Tensor::cat(&nn_idx_list, 0);

    let min_dist = nn_dists.select(-1, 0);
    let on_mesh = min_dist.le(cfg.max_rest_dist_ratio * rig.mesh_scale);
    let valid = sel_fg.reshape([b, m]).logical_and(&on_mesh);

    let inv_w_raw = (&nn_dists + 1e-4 * rig.mesh_scale).reciprocal();
    let inv_w = &inv_w_raw / inv_w_raw.sum_dim_intlist([-1i64].as_slice(), true, None);
    let nn_verts = rig
        .vertices
        .index_select(0, &nn_idx.reshape([-1]))
        .reshape([b, m, k_nn, 3]);
    let snapped_rest = (&nn_verts * inv_w.unsqueeze(-1))
        .sum_dim_intlist([2i64].as_slice(), false, None);

    let nearest_v = nn_idx.select(-1, 0).reshape([-1]);
    let k_skin = rig.skin_indices.size()[1];
    let skin_indices = rig
        .skin_indices
        .index_select(0, &nearest_v)
        .reshape([b, m, k_skin]);
    let skin_weights = rig
        .skin_weights
        .index_select(0, &nearest_v)
        .reshape([b, m, k_skin]);

    let valid_f = valid.to_kind(Kind::Float);
    let valid_cnt = valid_f
        .sum_dim_intlist([-1i64].as_slice(), true, None)
        .clamp_min(1.0);
    let w_n = sel_cn.reshape([b, m]) * &valid_f;
    let w_z = (&sel_cn * &sel_cz).sqrt().reshape([b, m]) * &valid_f;
    let w_n_mean =
        (w_n.sum_dim_intlist([-1i64].as_slice(), true, None) / &valid_cnt).clamp_min(1e-4);
    let w_z_mean =
        (w_z.sum_dim_intlist([-1i64].as_slice(), true, None) / &valid_cnt).clamp_min(1e-4);
    let weight_2d = (&w_n / w_n_mean).clamp(0.0, 4.0) * &valid_f;
    let weight_3d = (&w_z / w_z_mean).clamp(0.0, 4.0) * &valid_f;

    let cam_r = r_w2c
        .unsqueeze(2)
        .expand([b, c, p_per_view, 3, 3], false)
        .reshape([b, m, 3, 3]);
    let cam_t = t_w2c
        .unsqueeze(2)
        .expand([b, c, p_per_view, 3], false)
        .reshape([b, m, 3]);
    let view_idx = Tensor::arange(c, (Kind::Int64, dev))
        .view([1, c, 1])
        .expand([b, c, p_per_view], false)
        .reshape([b, m]);
    let f_ratio_xy = Tensor::stack(
        &[
            k_f.select(-2, 0).select(-1, 0) / res_f.select(-1, 0).clamp_min(1.0),
            k_f.select(-2, 1).select(-1, 1) / res_f.select(-1, 1).clamp_min(1.0),
        ],
        -1,
    ) / 1.25;
    let ray_scale = f_ratio_xy
        .unsqueeze(2)
        .expand([b, c, p_per_view, 2], false)
        .reshape([b, m, 2]);

    Correspondences {
        rest_points: snapped_rest,
        skin_indices,
        skin_weights,
        target_3d: p_world.reshape([b, m, 3]),
        ray_uv: ray_uv.reshape([b, m, 2]),
        cam_r,
        cam_t,
        weight_3d,
        weight_2d,
        valid,
        pred_fg: Some(pred_fg),
        view_w2c: Some(w2c_f),
        view_k: Some(k_f),
        view_res: Some(res_f),
        view_idx: Some(view_idx),
        ray_scale: Some(ray_scale),
    }
}

/// Fuse full-body `base` correspondences with higher-resolution local-ROI `detail` in ray space.
pub fn merge_correspondences_roi(
    base: &Correspondences,
    detail: &Correspondences,
    detail_ray_bounds: &Tensor, // [B, C, 4] (umin, umax, vmin, vmax)
    detail_active: &Tensor,     // [B, C] bool
    detail_weight_scale: f64,
    inner_margin: f64,
) -> Result<Correspondences, String> {
    let _ng = tch::no_grad_guard();
    let b = base.rest_points.size()[0];
    let dev = base.rest_points.device();
    let b_vidx = base
        .view_idx
        .as_ref()
        .ok_or("merge_correspondences_roi requires view_idx on base")?;
    let d_vidx = detail
        .view_idx
        .as_ref()
        .ok_or("merge_correspondences_roi requires view_idx on detail")?;

    let u0 = detail_ray_bounds.select(-1, 0);
    let u1 = detail_ray_bounds.select(-1, 1);
    let v0 = detail_ray_bounds.select(-1, 2);
    let v1 = detail_ray_bounds.select(-1, 3);
    let du = (&u1 - &u0) * inner_margin;
    let dv = (&v1 - &v0) * inner_margin;
    let u_lo = &u0 + &du;
    let u_hi = &u1 - &du;
    let v_lo = &v0 + &dv;
    let v_hi = &v1 - &dv;

    let in_roi = |corr: &Correspondences, vidx: &Tensor| -> (Tensor, Tensor) {
        let act = detail_active.gather(1, vidx, false);
        let ul = u_lo.gather(1, vidx, false);
        let uh = u_hi.gather(1, vidx, false);
        let vl = v_lo.gather(1, vidx, false);
        let vh = v_hi.gather(1, vidx, false);
        let u = corr.ray_uv.select(-1, 0);
        let v = corr.ray_uv.select(-1, 1);
        let inside = u
            .ge_tensor(&ul)
            .logical_and(&u.le_tensor(&uh))
            .logical_and(&v.ge_tensor(&vl))
            .logical_and(&v.le_tensor(&vh));
        (act, inside)
    };
    let (b_act, b_in) = in_roi(base, b_vidx);
    let (d_act, d_in) = in_roi(detail, d_vidx);

    let base_keep = base.valid.logical_and(&b_act.logical_and(&b_in).logical_not());
    let det_keep = detail.valid.logical_and(&d_act).logical_and(&d_in);

    let cat_valid = Tensor::cat(&[&base_keep, &det_keep], 1);
    let cat_rest = Tensor::cat(&[&base.rest_points, &detail.rest_points], 1);
    let cat_si = Tensor::cat(&[&base.skin_indices, &detail.skin_indices], 1);
    let cat_sw = Tensor::cat(&[&base.skin_weights, &detail.skin_weights], 1);
    let cat_t3 = Tensor::cat(&[&base.target_3d, &detail.target_3d], 1);
    let cat_uv = Tensor::cat(&[&base.ray_uv, &detail.ray_uv], 1);
    let cat_r = Tensor::cat(&[&base.cam_r, &detail.cam_r], 1);
    let cat_t = Tensor::cat(&[&base.cam_t, &detail.cam_t], 1);
    let cat_w3 = Tensor::cat(
        &[
            &base.weight_3d * base_keep.to_kind(Kind::Float),
            &detail.weight_3d * detail_weight_scale * det_keep.to_kind(Kind::Float),
        ],
        1,
    );
    let cat_w2 = Tensor::cat(
        &[
            &base.weight_2d * base_keep.to_kind(Kind::Float),
            &detail.weight_2d * detail_weight_scale * det_keep.to_kind(Kind::Float),
        ],
        1,
    );
    let cat_vidx = Tensor::cat(&[b_vidx, d_vidx], 1);
    let cat_rs = if let (Some(brs), Some(bk), Some(bres)) =
        (&base.ray_scale, &base.view_k, &base.view_res)
    {
        let base_fr = Tensor::stack(
            &[
                bk.select(-2, 0).select(-1, 0) / bres.select(-1, 0).clamp_min(1.0),
                bk.select(-2, 1).select(-1, 1) / bres.select(-1, 1).clamp_min(1.0),
            ],
            -1,
        ) / 1.25;
        let det_rs = base_fr.gather(1, &d_vidx.unsqueeze(-1).expand([-1, -1, 2], false), false);
        Some(Tensor::cat(&[brs, &det_rs], 1))
    } else if let (Some(brs), Some(drs)) = (&base.ray_scale, &detail.ray_scale) {
        Some(Tensor::cat(&[brs, drs], 1))
    } else {
        None
    };

    let max_k = cat_valid
        .sum_dim_intlist([1i64].as_slice(), false, None)
        .max()
        .int64_value(&[])
        .max(1);
    let k_skin = cat_si.size()[2];
    let out_rest = Tensor::zeros([b, max_k, 3], (Kind::Float, dev));
    let out_si = Tensor::zeros([b, max_k, k_skin], (Kind::Int64, dev));
    let out_sw = Tensor::zeros([b, max_k, k_skin], (Kind::Float, dev));
    let out_t3 = Tensor::zeros([b, max_k, 3], (Kind::Float, dev));
    let out_uv = Tensor::zeros([b, max_k, 2], (Kind::Float, dev));
    let out_r = Tensor::zeros([b, max_k, 3, 3], (Kind::Float, dev));
    let out_t = Tensor::zeros([b, max_k, 3], (Kind::Float, dev));
    let out_w3 = Tensor::zeros([b, max_k], (Kind::Float, dev));
    let out_w2 = Tensor::zeros([b, max_k], (Kind::Float, dev));
    let out_valid = Tensor::zeros([b, max_k], (Kind::Bool, dev));
    let out_vidx = Tensor::zeros([b, max_k], (Kind::Int64, dev));
    let out_rs = cat_rs
        .as_ref()
        .map(|_| Tensor::ones([b, max_k, 2], (Kind::Float, dev)));

    for bi in 0..b {
        let nz = cat_valid.select(0, bi).nonzero().squeeze_dim(-1);
        let n = nz.size()[0];
        if n == 0 {
            continue;
        }
        let _ = out_rest.select(0, bi).narrow(0, 0, n).copy_(&cat_rest.select(0, bi).index_select(0, &nz));
        let _ = out_si.select(0, bi).narrow(0, 0, n).copy_(&cat_si.select(0, bi).index_select(0, &nz));
        let _ = out_sw.select(0, bi).narrow(0, 0, n).copy_(&cat_sw.select(0, bi).index_select(0, &nz));
        let _ = out_t3.select(0, bi).narrow(0, 0, n).copy_(&cat_t3.select(0, bi).index_select(0, &nz));
        let _ = out_uv.select(0, bi).narrow(0, 0, n).copy_(&cat_uv.select(0, bi).index_select(0, &nz));
        let _ = out_r.select(0, bi).narrow(0, 0, n).copy_(&cat_r.select(0, bi).index_select(0, &nz));
        let _ = out_t.select(0, bi).narrow(0, 0, n).copy_(&cat_t.select(0, bi).index_select(0, &nz));
        let _ = out_w3.select(0, bi).narrow(0, 0, n).copy_(&cat_w3.select(0, bi).index_select(0, &nz));
        let _ = out_w2.select(0, bi).narrow(0, 0, n).copy_(&cat_w2.select(0, bi).index_select(0, &nz));
        let _ = out_valid.select(0, bi).narrow(0, 0, n).fill_(1);
        let _ = out_vidx.select(0, bi).narrow(0, 0, n).copy_(&cat_vidx.select(0, bi).index_select(0, &nz));
        if let (Some(ors), Some(crs)) = (out_rs.as_ref(), cat_rs.as_ref()) {
            let _ = ors.select(0, bi).narrow(0, 0, n).copy_(&crs.select(0, bi).index_select(0, &nz));
        }
    }

    Ok(Correspondences {
        rest_points: out_rest,
        skin_indices: out_si,
        skin_weights: out_sw,
        target_3d: out_t3,
        ray_uv: out_uv,
        cam_r: out_r,
        cam_t: out_t,
        weight_3d: out_w3,
        weight_2d: out_w2,
        valid: out_valid,
        pred_fg: base.pred_fg.as_ref().map(Tensor::shallow_clone),
        view_w2c: base.view_w2c.as_ref().map(Tensor::shallow_clone),
        view_k: base.view_k.as_ref().map(Tensor::shallow_clone),
        view_res: base.view_res.as_ref().map(Tensor::shallow_clone),
        view_idx: Some(out_vidx),
        ray_scale: out_rs,
    })
}

fn is_mono_view(corr: &Correspondences) -> bool {
    if let Some(p_fg) = &corr.pred_fg {
        return p_fg.size()[1] == 1;
    }
    if let Some(vidx) = &corr.view_idx {
        return vidx.max().int64_value(&[]) == 0;
    }
    true
}

fn is_mono_centered(corr: &Correspondences, cfg: SolverConfig) -> bool {
    cfg.mono_centered_depth && is_mono_view(corr)
}

fn is_mono_ray_space(corr: &Correspondences, cfg: SolverConfig) -> bool {
    cfg.mono_ray_space_2d && is_mono_view(corr)
}

/// Metric 3D ray-space normalization matching R8 nominal depth (`2.85*s`): exact zero `+Z` bias.
pub fn ray_space_scale(corr: &Correspondences, inv_scale: f64) -> Tensor {
    let inv_rlen = (corr
        .ray_uv
        .square()
        .sum_dim_intlist([-1i64].as_slice(), true, None)
        + 1.0)
        .rsqrt();
    inv_rlen * (inv_scale / 2.85)
}

/// Smooth telephoto / quasi-orthographic optical-axis anchor weight for `V == 1`.
/// Strictly zero for standard perspective lenses and Pass-2 crops (`f_ratio <= 3.5`),
/// ramping smoothly into a non-Huberized L2 axial depth anchor as FOV narrows (`f_ratio > 3.5`)
/// so optical-axis depth cannot drift in the weak-perspective nullspace.
fn mono_telephoto_depth_weight(corr: &Correspondences) -> Option<Tensor> {
    if !is_mono_view(corr) {
        return None;
    }
    let f_ratio = if let (Some(vk), Some(vres)) = (&corr.view_k, &corr.view_res) {
        let fx = vk.select(1, 0).select(-2, 0).select(-1, 0)
            / vres.select(1, 0).select(-1, 0).clamp_min(1.0);
        let fy = vk.select(1, 0).select(-2, 1).select(-1, 1)
            / vres.select(1, 0).select(-1, 1).clamp_min(1.0);
        fx.maximum(&fy)
    } else if let Some(rs) = &corr.ray_scale {
        rs.select(1, 0).select(-1, 0).maximum(&rs.select(1, 0).select(-1, 1)) * 1.25
    } else {
        return None;
    };
    let excess = (f_ratio - 3.5).relu();
    if excess.max().double_value(&[]) <= 0.0 {
        return None;
    }
    Some((excess / 2.0).clamp_max(12.0).square() * 0.5)
}

/// Shift-invariant centroid-relative camera depth cost & IRLS weights for `V == 1`.
fn mono_centered_depth_eval(
    p_cam: &Tensor,    // [B, M, 3]
    z_target: &Tensor, // [B, M]
    w3_base: &Tensor,  // [B, M]
    inv_scale: f64,
    h3_delta: f64,
    global_weight: f64,
    tele_global_weight: Option<&Tensor>, // [B] non-Huberized L2 anchor for telephoto/ortho cameras
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let dz = (p_cam.select(-1, 2) - z_target) * inv_scale;
    let w_sum0 = w3_base
        .sum_dim_intlist([1i64].as_slice(), true, None)
        .clamp_min(1e-6);
    let dz_bar0 = (w3_base * &dz).sum_dim_intlist([1i64].as_slice(), true, None) / w_sum0;
    let e_rel = (&dz - &dz_bar0).abs().clamp_min(1e-6);
    let h_rel = Tensor::ones_like(&e_rel)
        .where_self(&e_rel.le(h3_delta), &(e_rel.reciprocal() * h3_delta));
    let w_rel = w3_base * h_rel;
    let w_rel_sum = w_rel
        .sum_dim_intlist([1i64].as_slice(), true, None)
        .clamp_min(1e-6);
    let dz_bar = (&w_rel * &dz).sum_dim_intlist([1i64].as_slice(), true, None) / &w_rel_sum;
    let rz_rel = &dz - &dz_bar;

    let mut cost =
        0.5 * (&w_rel * rz_rel.square()).sum_dim_intlist([-1i64].as_slice(), false, None);
    let dz_b0 = dz_bar.select(-1, 0);
    let mut w_glob = if global_weight > 0.0 {
        let eg = dz_b0.abs().clamp_min(1e-6);
        let hg = Tensor::ones_like(&eg).where_self(&eg.le(h3_delta), &(eg.reciprocal() * h3_delta));
        let wg = w_rel_sum.select(-1, 0) * global_weight * hg;
        cost = cost + 0.5 * &wg * dz_b0.square();
        wg
    } else {
        Tensor::zeros_like(&cost)
    };
    if let Some(tw) = tele_global_weight {
        let wt = w_rel_sum.select(-1, 0) * tw;
        cost = cost + 0.5 * &wt * dz_b0.square();
        w_glob = w_glob + wt;
    }
    (cost, rz_rel, w_rel, dz_bar, w_glob)
}

fn extract_fg_boundary_ndc(pred_fg: &Tensor, max_pts: i64) -> (Tensor, Tensor) {
    let ps = pred_fg.size();
    let (b, h, w) = (ps[0], ps[3], ps[4]);
    let dev = pred_fg.device();
    let fg = pred_fg.select(1, 0).select(1, 0).gt(0.5).to_kind(Kind::Float); // [B, H, W]
    let eroded = -(-fg.unsqueeze(1))
        .max_pool2d([3, 3], [1, 1], [1, 1], [1, 1], false)
        .select(1, 0);
    let boundary = fg.gt(0.5).logical_and(&eroded.lt(0.5));
    let pts = Tensor::zeros([b, max_pts, 2], (Kind::Float, dev));
    let valid = Tensor::zeros([b, max_pts], (Kind::Bool, dev));
    for bi in 0..b {
        let mut nz = boundary.select(0, bi).nonzero(); // [K, 2] (y, x)
        let mut k = nz.size()[0];
        if k == 0 {
            continue;
        }
        if k > max_pts {
            let sel = Tensor::linspace(0.0, (k - 1) as f64, max_pts, (Kind::Float, dev))
                .round()
                .to_kind(Kind::Int64);
            nz = nz.index_select(0, &sel);
            k = max_pts;
        }
        let u_ndc = 2.0 * (nz.select(1, 1).to_kind(Kind::Float) + 0.5) / (w as f64) - 1.0;
        let v_ndc = 2.0 * (nz.select(1, 0).to_kind(Kind::Float) + 0.5) / (h as f64) - 1.0;
        let _ = pts.select(0, bi).narrow(0, 0, k).select(1, 0).copy_(&u_ndc);
        let _ = pts.select(0, bi).narrow(0, 0, k).select(1, 1).copy_(&v_ndc);
        let _ = valid.select(0, bi).narrow(0, 0, k).fill_(1);
    }
    (pts, valid)
}

fn weighted_kabsch(src: &Tensor, dst: &Tensor, weights: &Tensor) -> (Tensor, Tensor) {
    let b = src.size()[0];
    let dev = src.device();
    let kind = src.kind();

    let w = weights.clamp_min(0.0);
    let w_sum = w
        .sum_dim_intlist([-1i64].as_slice(), true, None)
        .clamp_min(1e-6);
    let wn = &w / &w_sum;

    let src_mean = (wn.unsqueeze(-1) * src).sum_dim_intlist([1i64].as_slice(), false, None);
    let dst_mean = (wn.unsqueeze(-1) * dst).sum_dim_intlist([1i64].as_slice(), false, None);
    let x = src - src_mean.unsqueeze(1);
    let y = dst - dst_mean.unsqueeze(1);

    let mut h = (&y * wn.unsqueeze(-1)).transpose(1, 2).bmm(&x);
    let eye = Tensor::eye(3, (kind, dev))
        .unsqueeze(0)
        .expand([b, 3, 3], false);
    let bad = w.sum_dim_intlist([-1i64].as_slice(), false, None).lt(1e-5);
    h = eye.where_self(&bad.unsqueeze(-1).unsqueeze(-1), &h);

    let (u, _, v) = h.svd(false, true);
    let vt = v.transpose(-1, -2);
    let det = Tensor::linalg_det(&u.matmul(&vt));
    let ones2 = Tensor::ones([b, 2], (kind, dev));
    let s2 = Tensor::full_like(&det, -1.0)
        .where_self(&det.lt(0.0), &Tensor::ones_like(&det))
        .unsqueeze(-1);
    let sign = Tensor::cat(&[&ones2, &s2], -1);
    let mut r = (&u * sign.unsqueeze(1)).matmul(&vt);
    r = eye.where_self(&bad.unsqueeze(-1).unsqueeze(-1), &r);
    let mut t = &dst_mean - r.matmul(&src_mean.unsqueeze(-1)).squeeze_dim(-1);
    t = Tensor::zeros_like(&t).where_self(&bad.unsqueeze(-1), &t);
    (r, t)
}

fn silhouette_miss_penalty(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    r: &Tensor,
    t: &Tensor,
) -> Tensor {
    let (Some(pred_fg), Some(view_w2c), Some(view_k), Some(view_res)) =
        (&corr.pred_fg, &corr.view_w2c, &corr.view_k, &corr.view_res)
    else {
        return Tensor::zeros([r.size()[0]], (r.kind(), r.device()));
    };
    let ps = pred_fg.size();
    let (b, c, h, w) = (ps[0], ps[1], ps[3], ps[4]);
    let v_cnt = rig.vertices.size()[0];
    let step = (v_cnt / 256).max(1);
    let verts_sub = rig.vertices.slice(0, 0, v_cnt, step);
    let p = verts_sub.size()[0];

    let y = verts_sub.unsqueeze(0).matmul(&r.transpose(-1, -2)) + t.unsqueeze(1);
    let cv = y
        .unsqueeze(1)
        .matmul(&view_w2c.narrow(-2, 0, 3).narrow(-1, 0, 3).transpose(-1, -2))
        + view_w2c.narrow(-2, 0, 3).select(-1, 3).unsqueeze(-2);
    let z = cv.select(-1, 2).clamp_min(1e-3);
    let px = cv.matmul(&view_k.transpose(-1, -2));
    let u_ndc = 2.0 * (px.select(-1, 0) / &z) / view_res.narrow(-1, 0, 1) - 1.0;
    let v_ndc = 2.0 * (px.select(-1, 1) / &z) / view_res.narrow(-1, 1, 1) - 1.0;
    let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1).reshape([b * c, p, 1, 2]);
    let fg_flat = pred_fg.reshape([b * c, 1, h, w]);
    let sampled = fg_flat.grid_sampler(&grid, 0, 0, false);
    let miss = (-sampled.reshape([b, c * p]) + 1.0).mean_dim([-1i64].as_slice(), false, None);
    miss * corr
        .weight_2d
        .sum_dim_intlist([-1i64].as_slice(), false, None)
}

fn score_rigid_2d_3d(
    corr: &Correspondences,
    r: &Tensor,
    t: &Tensor,
    mesh_scale: f64,
    cfg: SolverConfig,
    rig: Option<&PreparedNocsRig>,
) -> Tensor {
    let y = corr.rest_points.matmul(&r.transpose(-1, -2)) + t.unsqueeze(1);
    let inv_scale = 1.0 / mesh_scale.max(1e-4);
    let p_cam = corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t;

    let c3 = if is_mono_centered(corr, cfg) && cfg.weight_3d > 0.0 {
        let z_tgt = (corr.cam_r.matmul(&corr.target_3d.unsqueeze(-1)).squeeze_dim(-1)
            + &corr.cam_t)
            .select(-1, 2);
        let tele_w = mono_telephoto_depth_weight(corr);
        mono_centered_depth_eval(
            &p_cam,
            &z_tgt,
            &(&corr.weight_3d * cfg.weight_3d),
            inv_scale,
            cfg.huber_3d_delta,
            cfg.mono_global_depth_weight,
            tele_w.as_ref(),
        )
        .0
    } else {
        let r3 = (&y - &corr.target_3d) * inv_scale;
        let e3 = r3.linalg_norm(2.0, [-1i64].as_slice(), false, None);
        let h3 = (e3.square() * 0.5).where_self(
            &e3.le(cfg.huber_3d_delta),
            &((&e3 - 0.5 * cfg.huber_3d_delta) * cfg.huber_3d_delta),
        );
        (&corr.weight_3d * cfg.weight_3d * h3).sum_dim_intlist([-1i64].as_slice(), false, None)
    };

    let z_thresh = 0.1 * mesh_scale;
    let z_c = p_cam.select(-1, 2).clamp_min(z_thresh);
    let behind = p_cam.select(-1, 2).le(z_thresh).to_kind(Kind::Float);
    let r2 = if is_mono_ray_space(corr, cfg) {
        (p_cam.narrow(-1, 0, 2) - p_cam.narrow(-1, 2, 1) * &corr.ray_uv)
            * ray_space_scale(corr, inv_scale)
    } else {
        let base = p_cam.narrow(-1, 0, 2) / z_c.unsqueeze(-1) - &corr.ray_uv;
        match &corr.ray_scale {
            Some(rs) => base * rs,
            None => base,
        }
    };
    let e2 = r2.linalg_norm(2.0, [-1i64].as_slice(), false, None);
    let h2 = (e2.square() * 0.5).where_self(
        &e2.le(cfg.huber_2d_delta),
        &((&e2 - 0.5 * cfg.huber_2d_delta) * cfg.huber_2d_delta),
    );
    let c2 = (&corr.weight_2d * cfg.weight_2d * (h2 + behind))
        .sum_dim_intlist([-1i64].as_slice(), false, None);

    let mut score = c2 + c3;
    if let Some(rg) = rig {
        if cfg.silhouette_hyp_weight > 0.0 {
            score = score + cfg.silhouette_hyp_weight * silhouette_miss_penalty(rg, corr, r, t);
        }
    }
    score
}

fn refine_rigid_pnp_lm(
    corr: &Correspondences,
    r_init: &Tensor,
    t_init: &Tensor,
    mesh_scale: f64,
    cfg: SolverConfig,
) -> (Tensor, Tensor) {
    let b = r_init.size()[0];
    let m = corr.rest_points.size()[1];
    let dev = r_init.device();
    let kind = r_init.kind();
    let inv_scale = 1.0 / mesh_scale.max(1e-4);
    let z_thresh = 0.1 * mesh_scale;

    let mut r = r_init.copy();
    let mut t = t_init.copy();
    let mut lam = Tensor::full([b], cfg.lm_damping_init, (kind, dev));
    let eye6 = Tensor::eye(6, (kind, dev)).unsqueeze(0);
    let eye3 = Tensor::eye(3, (kind, dev))
        .unsqueeze(0)
        .unsqueeze(0)
        .expand([b, m, 3, 3], false);

    let mono_centered = is_mono_centered(corr, cfg);
    let mono_ray_2d = is_mono_ray_space(corr, cfg);
    let tele_w = if mono_centered {
        mono_telephoto_depth_weight(corr)
    } else {
        None
    };
    let ray_sp_s = if mono_ray_2d {
        Some(ray_space_scale(corr, inv_scale))
    } else {
        None
    };
    let z_tgt_cam = if mono_centered {
        Some(
            (corr.cam_r.matmul(&corr.target_3d.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t)
                .select(-1, 2),
        )
    } else {
        None
    };

    let eval_rigid = |rc: &Tensor, tc: &Tensor| {
        let y = corr.rest_points.matmul(&rc.transpose(-1, -2)) + tc.unsqueeze(1);
        let p_cam = corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t;
        let (c3, r3, w3, dz_bar, w_glob) = if let (true, Some(zt), true) =
            (mono_centered, z_tgt_cam.as_ref(), cfg.weight_3d > 0.0)
        {
            let (c3v, rz_rel, w3v, dzb, wg) = mono_centered_depth_eval(
                &p_cam,
                zt,
                &(&corr.weight_3d * cfg.weight_3d),
                inv_scale,
                cfg.huber_3d_delta,
                cfg.mono_global_depth_weight,
                tele_w.as_ref(),
            );
            (c3v, rz_rel.unsqueeze(-1), w3v, Some(dzb), Some(wg))
        } else {
            let r3v = (&y - &corr.target_3d) * inv_scale;
            let e3 = r3v
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let h3 = Tensor::ones_like(&e3)
                .where_self(&e3.le(cfg.huber_3d_delta), &(e3.reciprocal() * cfg.huber_3d_delta));
            let w3v = &corr.weight_3d * cfg.weight_3d * h3;
            let c3v = 0.5
                * (&w3v * r3v.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None);
            (c3v, r3v, w3v, None, None)
        };
        let z_c = p_cam.select(-1, 2).clamp_min(z_thresh);
        let in_front = p_cam.select(-1, 2).gt(z_thresh).to_kind(Kind::Float);
        let r2 = if let Some(ref rss) = ray_sp_s {
            (p_cam.narrow(-1, 0, 2) - p_cam.narrow(-1, 2, 1) * &corr.ray_uv) * rss
        } else {
            let base = p_cam.narrow(-1, 0, 2) / z_c.unsqueeze(-1) - &corr.ray_uv;
            match &corr.ray_scale {
                Some(rs) => base * rs,
                None => base,
            }
        };
        let e2 = r2
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .clamp_min(1e-6);
        let h2 = Tensor::ones_like(&e2)
            .where_self(&e2.le(cfg.huber_2d_delta), &(e2.reciprocal() * cfg.huber_2d_delta));
        let w2 = &corr.weight_2d * cfg.weight_2d * h2 * &in_front;
        let cost: Tensor = c3
            + 0.5
                * (&w2 * r2.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None)
            + (&corr.weight_2d * cfg.weight_2d * (-&in_front + 1.0))
                .sum_dim_intlist([-1i64].as_slice(), false, None);
        (cost, y, p_cam, r3, r2, Tensor::stack(&[&w3, &w2], -1), dz_bar, w_glob)
    };

    let (
        mut cur_cost,
        mut cur_y,
        mut cur_pc,
        mut cur_r3,
        mut cur_r2,
        mut cur_ws,
        mut cur_dzb,
        mut cur_wg,
    ) = eval_rigid(&r, &t);

    let r0 = corr.cam_r.select(2, 0);
    let r1 = corr.cam_r.select(2, 1);
    let r2_row = corr.cam_r.select(2, 2);
    let n_iters = if mono_centered && cfg.rigid_lm_iters > 0 {
        cfg.rigid_lm_iters.max(12)
    } else {
        cfg.rigid_lm_iters
    };

    for _ in 0..n_iters {
        let j_y = Tensor::cat(&[-skew_symmetric(&(&cur_y - t.unsqueeze(1))), eye3.shallow_clone()], -1);
        let w3 = cur_ws.select(-1, 0);
        let w2 = cur_ws.select(-1, 1);

        let (mut h_mat, mut g_vec) = if mono_centered && z_tgt_cam.is_some() && cfg.weight_3d > 0.0
        {
            let jz = r2_row.unsqueeze(2).matmul(&j_y).squeeze_dim(2) * inv_scale; // [B, M, 6]
            let w3_s = w3
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .clamp_min(1e-6);
            let jz_bar = (w3.unsqueeze(-1) * &jz)
                .sum_dim_intlist([1i64].as_slice(), true, None)
                / w3_s.unsqueeze(-1);
            let jz_rel = &jz - &jz_bar;
            let wjz = (&jz_rel * w3.unsqueeze(-1)).transpose(1, 2);
            let mut hm = wjz.bmm(&jz_rel);
            let mut gv = wjz
                .bmm(&cur_r3.select(-1, 0).unsqueeze(-1))
                .squeeze_dim(-1);
            if let (Some(wg), Some(dzb), true) = (
                cur_wg.as_ref(),
                cur_dzb.as_ref(),
                cfg.mono_global_depth_weight > 0.0 || tele_w.is_some(),
            ) {
                let jb = jz_bar.select(1, 0); // [B, 6]
                hm = hm + wg.view([b, 1, 1]) * (jb.unsqueeze(-1) * jb.unsqueeze(-2));
                gv = gv + (wg * dzb.select(-1, 0)).unsqueeze(-1) * jb;
            }
            (hm, gv)
        } else {
            let j3 = &j_y * inv_scale;
            let wj3 = (&j3 * w3.unsqueeze(-1).unsqueeze(-1))
                .reshape([b, m * 3, 6])
                .transpose(1, 2);
            let hm = wj3.bmm(&j3.reshape([b, m * 3, 6]));
            let gv = wj3.bmm(&cur_r3.reshape([b, m * 3, 1])).squeeze_dim(-1);
            (hm, gv)
        };

        let p2 = if let Some(ref rss) = ray_sp_s {
            Tensor::stack(
                &[
                    &r0 - corr.ray_uv.narrow(-1, 0, 1) * &r2_row,
                    &r1 - corr.ray_uv.narrow(-1, 1, 1) * &r2_row,
                ],
                2,
            ) * rss.unsqueeze(-1)
        } else {
            let inv_z = cur_pc.select(-1, 2).clamp_min(z_thresh).reciprocal();
            let ux = cur_pc.select(-1, 0) * &inv_z;
            let uy = cur_pc.select(-1, 1) * &inv_z;
            let mut p2 = Tensor::stack(
                &[
                    (&r0 - ux.unsqueeze(-1) * &r2_row) * inv_z.unsqueeze(-1),
                    (&r1 - uy.unsqueeze(-1) * &r2_row) * inv_z.unsqueeze(-1),
                ],
                2,
            );
            if let Some(ref rs) = corr.ray_scale {
                p2 = p2 * rs.unsqueeze(-1);
            }
            p2
        };
        let j2 = p2.matmul(&j_y);
        let wj2 = (&j2 * w2.unsqueeze(-1).unsqueeze(-1))
            .reshape([b, m * 2, 6])
            .transpose(1, 2);
        h_mat = h_mat + wj2.bmm(&j2.reshape([b, m * 2, 6]));
        g_vec = g_vec + wj2.bmm(&cur_r2.reshape([b, m * 2, 1])).squeeze_dim(-1);

        let diag_h = h_mat.diagonal(0, -2, -1).clamp_min(1e-3);
        let h_damped =
            &h_mat + lam.unsqueeze(-1).unsqueeze(-1) * (diag_h.diag_embed(0, -2, -1) + 1e-3 * &eye6);
        let delta = Tensor::linalg_solve_ex(&h_damped, &(-&g_vec).unsqueeze(-1), true, false)
            .0
            .squeeze_dim(-1)
            .nan_to_num(0.0, 0.0, 0.0);

        let d_g_raw = delta.narrow(1, 0, 3);
        let d_gn = d_g_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-8);
        let d_g = &d_g_raw * (d_gn.reciprocal() * cfg.max_step_rad).clamp_max(1.0);
        let cand_r = rodrigues_exp(&d_g).matmul(&r);
        let cand_t = &t + delta.narrow(1, 3, 3);

        let (cand_cost, cand_y, cand_pc, cand_r3, cand_r2, cand_ws, cand_dzb, cand_wg) =
            eval_rigid(&cand_r, &cand_t);
        let accept = cand_cost.lt_tensor(&cur_cost);
        let acc1 = accept.unsqueeze(-1);
        let acc2 = acc1.unsqueeze(-1);
        r = cand_r.where_self(&acc2, &r);
        t = cand_t.where_self(&acc1, &t);
        cur_cost = cand_cost.where_self(&accept, &cur_cost);
        cur_y = cand_y.where_self(&acc2, &cur_y);
        cur_pc = cand_pc.where_self(&acc2, &cur_pc);
        cur_r3 = cand_r3.where_self(&acc2, &cur_r3);
        cur_r2 = cand_r2.where_self(&acc2, &cur_r2);
        cur_ws = cand_ws.where_self(&acc2, &cur_ws);
        if let (Some(cd), Some(od)) = (cand_dzb, cur_dzb.as_ref()) {
            cur_dzb = Some(cd.where_self(&acc1, od));
        }
        if let (Some(cw), Some(ow)) = (cand_wg, cur_wg.as_ref()) {
            cur_wg = Some(cw.where_self(&accept, ow));
        }
        lam = (&lam * 0.5)
            .clamp_min(cfg.lm_damping_min)
            .where_self(&accept, &(&lam * 4.0).clamp_max(cfg.lm_damping_max));
    }
    (r, t)
}

fn ray_triangulate_translation(
    corr: &Correspondences,
    r: &Tensor,
    t_fallback: &Tensor,
    prior_weight: f64,
) -> Tensor {
    let dev = r.device();
    let kind = r.kind();
    let r_c = &corr.cam_r;
    let t_c = &corr.cam_t;
    let cam_o = -r_c
        .transpose(-1, -2)
        .matmul(&t_c.unsqueeze(-1))
        .squeeze_dim(-1);
    let ones_z = Tensor::ones_like(&corr.ray_uv.narrow(-1, 0, 1));
    let d_cam_raw = Tensor::cat(&[&corr.ray_uv, &ones_z], -1);
    let d_cam = &d_cam_raw
        / d_cam_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-6);
    let d_w = r_c
        .transpose(-1, -2)
        .matmul(&d_cam.unsqueeze(-1))
        .squeeze_dim(-1);

    let eye3 = Tensor::eye(3, (kind, dev));
    let p_mat = &eye3 - d_w.unsqueeze(-1) * d_w.unsqueeze(-2);
    let w = &corr.weight_2d;
    let w_sum = w
        .sum_dim_intlist([-1i64].as_slice(), true, None)
        .clamp_min(1e-6);
    let q = corr.rest_points.matmul(&r.transpose(-1, -2));

    let mut reg = (&w_sum * prior_weight).unsqueeze(-1) * eye3.unsqueeze(0);
    let mut rhs_prior = (&w_sum * prior_weight) * t_fallback;
    // In narrow-FOV / quasi-orthographic monocular views, all rays are nearly parallel along `d_bar`
    // (`sin2_mean << 0.004`), making depth triangulation singular. Anchor strictly along `d_bar`
    // toward Kabsch `t_fallback` while leaving the 2D image plane completely unconstrained.
    if is_mono_view(corr) {
        let d_bar_raw = (w.unsqueeze(-1) * &d_w).sum_dim_intlist([1i64].as_slice(), false, None);
        let d_bar = &d_bar_raw
            / d_bar_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-6);
        let cos_d = (&d_w * d_bar.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
        let sin2_mean = (w * (-(cos_d.square()) + 1.0).clamp_min(0.0))
            .sum_dim_intlist([-1i64].as_slice(), false, None)
            / w_sum.select(-1, 0);
        let axial_scale = ((sin2_mean.clamp_min(1e-7).reciprocal() * 0.004 - 1.0).relu())
            .clamp_max(50.0)
            * 0.5;
        if axial_scale.max().double_value(&[]) > 0.0 {
            let d_outer = d_bar.unsqueeze(-1) * d_bar.unsqueeze(-2);
            let axial_reg = (&w_sum * axial_scale.unsqueeze(-1)).unsqueeze(-1) * &d_outer;
            rhs_prior = rhs_prior + axial_reg.matmul(&t_fallback.unsqueeze(-1)).squeeze_dim(-1);
            reg = reg + axial_reg;
        }
    }
    let a = (w.unsqueeze(-1).unsqueeze(-1) * &p_mat)
        .sum_dim_intlist([1i64].as_slice(), false, None)
        + reg;
    let rhs = (w.unsqueeze(-1) * p_mat.matmul(&(&cam_o - &q).unsqueeze(-1)).squeeze_dim(-1))
        .sum_dim_intlist([1i64].as_slice(), false, None)
        + rhs_prior;
    let t_tri = Tensor::linalg_solve_ex(&a, &rhs.unsqueeze(-1), true, false)
        .0
        .squeeze_dim(-1);
    let bad = w
        .sum_dim_intlist([-1i64].as_slice(), false, None)
        .lt(1e-5)
        .logical_or(&t_tri.isfinite().all_dim(-1, false).logical_not());
    t_fallback.where_self(&bad.unsqueeze(-1), &t_tri)
}

pub fn solve_kabsch_root(
    corr: &Correspondences,
    mesh_scale: f64,
    cfg: SolverConfig,
    rig: Option<&PreparedNocsRig>,
) -> (Tensor, Tensor) {
    let delta = cfg.kabsch_huber_delta * mesh_scale;
    let (mut r, mut t) = weighted_kabsch(&corr.rest_points, &corr.target_3d, &corr.weight_3d);
    for _ in 0..cfg.kabsch_iters.saturating_sub(1) {
        let pred = corr.rest_points.matmul(&r.transpose(-1, -2)) + t.unsqueeze(1);
        let err = (&pred - &corr.target_3d)
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .clamp_min(1e-6);
        let huber =
            Tensor::ones_like(&err).where_self(&err.le(delta), &(err.reciprocal() * delta));
        let (rn, tn) =
            weighted_kabsch(&corr.rest_points, &corr.target_3d, &(&corr.weight_3d * huber));
        r = rn;
        t = tn;
    }

    let use_ray_tri = (cfg.weight_3d <= 0.05)
        || (is_mono_centered(corr, cfg) && cfg.mono_global_depth_weight < 0.25);
    if use_ray_tri {
        t = ray_triangulate_translation(corr, &r, &t, 1e-3);
    }

    if cfg.rigid_lm_iters > 0 {
        let (rn, tn) = refine_rigid_pnp_lm(corr, &r, &t, mesh_scale, cfg);
        r = rn;
        t = tn;
    }

    if cfg.multi_hyp_root {
        let dev = r.device();
        let kind = r.kind();
        let src_c = (&corr.rest_points * corr.weight_2d.unsqueeze(-1))
            .sum_dim_intlist([1i64].as_slice(), false, None)
            / corr
                .weight_2d
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .clamp_min(1e-6);
        let dst_c = r.matmul(&src_c.unsqueeze(-1)).squeeze_dim(-1) + &t;
        let mut best_r = r.shallow_clone();
        let mut best_t = t.shallow_clone();
        let mut best_score = score_rigid_2d_3d(corr, &r, &t, mesh_scale, cfg, rig);

        let flips_data: [[f32; 9]; 9] = [
            [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0],
        ];
        let short_cfg = SolverConfig {
            rigid_lm_iters: cfg.rigid_lm_iters.min(4),
            ..cfg
        };
        for f_arr in &flips_data {
            let f_mat = Tensor::from_slice(f_arr)
                .reshape([1, 3, 3])
                .to_kind(kind)
                .to_device(dev);
            let mut cand_r = r.matmul(&f_mat);
            let mut cand_t = &dst_c - cand_r.matmul(&src_c.unsqueeze(-1)).squeeze_dim(-1);
            if use_ray_tri {
                cand_t = ray_triangulate_translation(corr, &cand_r, &cand_t, 1e-3);
            }
            if short_cfg.rigid_lm_iters > 0 {
                let (rn, tn) = refine_rigid_pnp_lm(corr, &cand_r, &cand_t, mesh_scale, short_cfg);
                cand_r = rn;
                cand_t = tn;
            }
            let sc = score_rigid_2d_3d(corr, &cand_r, &cand_t, mesh_scale, cfg, rig);
            let better = sc.lt_tensor(&best_score);
            best_r = cand_r.where_self(&better.unsqueeze(-1).unsqueeze(-1), &best_r);
            best_t = cand_t.where_self(&better.unsqueeze(-1), &best_t);
            best_score = sc.where_self(&better, &best_score);
        }
        r = best_r;
        t = best_t;
    }
    (r, t)
}

/// Exact analytical Lie-algebra Jacobian `dy/dtheta` (`[B, M, 3, D]`), valid on reflected/non-uniform scales.
pub fn analytical_lbs_jacobian(
    rig: &PreparedNocsRig,
    joint_world: &Tensor,
    rest_points: &Tensor,
    skin_indices: &Tensor,
    skin_weights: &Tensor,
    global_translation: &Tensor,
    include_global_rot: bool,
) -> (Tensor, Tensor) {
    let jws = joint_world.size();
    let sis = skin_indices.size();
    let (b, j) = (jws[0], jws[1]);
    let (m, k) = (sis[1], sis[2]);
    let dev = joint_world.device();
    let kind = joint_world.kind();

    let skin = joint_world
        .matmul(&rig.inverse_bind.unsqueeze(0))
        .narrow(-2, 0, 3);
    let b_offsets = (Tensor::arange(b, (Kind::Int64, dev)) * j).view([b, 1, 1]);
    let flat_idx = (skin_indices + b_offsets).reshape([-1]);
    let inf = skin
        .reshape([b * j, 3, 4])
        .index_select(0, &flat_idx)
        .reshape([b, m, k, 3, 4]);
    let q_infl = inf
        .narrow(-1, 0, 3)
        .matmul(&rest_points.unsqueeze(2).unsqueeze(-1))
        .squeeze_dim(-1)
        + inf.select(-1, 3);
    let y = (&q_infl * skin_weights.unsqueeze(-1)).sum_dim_intlist([2i64].as_slice(), false, None);

    let anc_l = rig
        .joint_ancestors
        .index_select(0, &skin_indices.reshape([-1]))
        .reshape([b, m, k, j]);
    let wa = skin_weights.unsqueeze(-1) * anc_l;
    let w_mass = wa.sum_dim_intlist([2i64].as_slice(), false, None);
    let wq = wa.transpose(-1, -2).matmul(&q_infl);

    let p_a = joint_world.narrow(-2, 0, 3).select(-1, 3);
    let rel = wq - w_mass.unsqueeze(-1) * p_a.unsqueeze(1);

    let a_a = joint_world.narrow(-2, 0, 3).narrow(-1, 0, 3)
        / rig.rest_scale.unsqueeze(0).unsqueeze(2);
    let a_inv = Tensor::linalg_inv(&a_a);

    let u = a_inv
        .unsqueeze(1)
        .matmul(&rel.unsqueeze(-1))
        .squeeze_dim(-1);
    let u_skew = skew_symmetric(&u);
    let j_joints = (-a_a.unsqueeze(1).matmul(&u_skew))
        .permute([0, 1, 3, 2, 4])
        .reshape([b, m, 3, 3 * j]);

    let eye3 = Tensor::eye(3, (kind, dev))
        .unsqueeze(0)
        .unsqueeze(0)
        .expand([b, m, 3, 3], false);
    let j_mat = if include_global_rot {
        let j_grot = -skew_symmetric(&(&y - global_translation.unsqueeze(1)));
        Tensor::cat(&[&j_joints, &j_grot, &eye3], -1)
    } else {
        Tensor::cat(&[&j_joints, &eye3], -1)
    };
    (y, j_mat)
}

fn fold_global_into_single_root(
    rig: &PreparedNocsRig,
    r_global: &Tensor,
    t_global: &Tensor,
) -> (Tensor, Tensor, Tensor) {
    let b = r_global.size()[0];
    let j = rig.joint_nodes.size()[0];
    let dev = r_global.device();
    let kind = r_global.kind();
    let eye3 = Tensor::eye(3, (kind, dev));
    let joint_rot = eye3
        .unsqueeze(0)
        .unsqueeze(0)
        .expand([b, j, 3, 3], false)
        .copy();

    if rig.root_joints.len() != 1 {
        return (joint_rot, r_global.shallow_clone(), t_global.shallow_clone());
    }
    let r_idx = rig.root_joints[0] as i64;
    let r_node = rig.joint_nodes.int64_value(&[r_idx]);
    let a0 = rig
        .rest_world
        .select(0, r_node)
        .narrow(0, 0, 3)
        .narrow(1, 0, 3)
        / rig.rest_scale.select(0, r_idx).unsqueeze(0);
    let ortho_err = (a0.transpose(0, 1).matmul(&a0) - &eye3)
        .abs()
        .max()
        .double_value(&[]);
    if ortho_err > 1e-3 {
        return (joint_rot, r_global.shallow_clone(), t_global.shallow_clone());
    }

    let p0 = rig.rest_joints.select(0, r_idx);
    let r_root_local = a0
        .transpose(0, 1)
        .unsqueeze(0)
        .matmul(r_global)
        .matmul(&a0.unsqueeze(0));
    let _ = joint_rot.select(1, r_idx).copy_(&r_root_local);
    let t_folded = t_global
        + r_global
            .matmul(&p0.unsqueeze(0).unsqueeze(-1))
            .squeeze_dim(-1)
        - p0.unsqueeze(0);
    (
        joint_rot,
        eye3.unsqueeze(0).expand([b, 3, 3], false).copy(),
        t_folded,
    )
}

fn compute_fg_dist_field(pred_fg: &Tensor, iters: usize) -> (Tensor, Tensor, Tensor) {
    let ps = pred_fg.size();
    let (b, c, h, w) = (ps[0], ps[1], ps[3], ps[4]);
    let fg_bin = pred_fg.reshape([b * c, 1, h, w]).gt(0.5).to_kind(Kind::Float);
    let zeros = Tensor::zeros_like(&fg_bin);
    let init_far = Tensor::full_like(&fg_bin, iters as f64);
    let mut d = zeros.where_self(&fg_bin.gt(0.5), &init_far);
    for _ in 0..iters {
        let nbr = -(-&d).max_pool2d([3, 3], [1, 1], [1, 1], [1, 1], false) + 1.0;
        d = d.minimum(&nbr);
    }
    d = d.avg_pool2d([3, 3], [1, 1], [1, 1], false, true, None) * (-&fg_bin + 1.0);
    d = d / (h.max(w) as f64);
    let d_r = Tensor::cat(&[d.narrow(3, 1, w - 1), d.narrow(3, w - 1, 1)], 3);
    let d_l = Tensor::cat(&[d.narrow(3, 0, 1), d.narrow(3, 0, w - 1)], 3);
    let d_d = Tensor::cat(&[d.narrow(2, 1, h - 1), d.narrow(2, h - 1, 1)], 2);
    let d_u = Tensor::cat(&[d.narrow(2, 0, 1), d.narrow(2, 0, h - 1)], 2);
    let gx = (d_r - d_l) * (0.25 * (w as f64));
    let gy = (d_d - d_u) * (0.25 * (h as f64));
    (
        d.reshape([b, c, 1, h, w]),
        gx.reshape([b, c, 1, h, w]),
        gy.reshape([b, c, 1, h, w]),
    )
}

/// Morphology-agnostic detection of ground-contact joints from rest geometry alone.
pub fn detect_ground_contacts(rig: &PreparedNocsRig, height_frac: f64) -> (Tensor, Tensor) {
    let _ng = tch::no_grad_guard();
    let dev = rig.rest_joints.device();
    let z_min = rig.vertices.select(1, 2).min().double_value(&[]);
    let z_max = rig.vertices.select(1, 2).max().double_value(&[]);
    let height = (z_max - z_min).max(1e-4);
    let thresh = z_min + height_frac * height;
    let j_cnt = rig.rest_joints.size()[0] as usize;
    let rj_cpu: Vec<f32> = Vec::try_from(
        rig.rest_joints
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let roots: HashSet<usize> = rig.root_joints.iter().copied().collect();
    let mut c_idx = Vec::new();
    for j in 0..j_cnt {
        if !roots.contains(&j) && (rj_cpu[j * 3 + 2] as f64) <= thresh {
            c_idx.push(j as i64);
        }
    }
    if c_idx.is_empty() {
        return (
            Tensor::zeros([0], (Kind::Int64, dev)),
            Tensor::zeros([0], (Kind::Float, dev)),
        );
    }
    let idx_t = Tensor::from_slice(&c_idx).to_device(dev);
    let hz = rig
        .rest_joints
        .index_select(0, &idx_t)
        .select(1, 2)
        .to_kind(Kind::Float);
    (idx_t, hz)
}

/// Morphology-agnostic detection of mirror-symmetric left/right joint pairs from rest geometry alone.
pub fn detect_bilateral_pairs(
    rig: &PreparedNocsRig,
    sym_tol_frac: f64,
    min_sep_frac: f64,
) -> (Tensor, Tensor, Tensor, Tensor) {
    let _ng = tch::no_grad_guard();
    let dev = rig.rest_joints.device();
    let j_cnt = rig.rest_joints.size()[0] as usize;
    let rj: Vec<f32> = Vec::try_from(
        rig.rest_joints
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let center: Vec<f32> =
        Vec::try_from(rig.mesh_center.to_device(Device::Cpu).to_kind(Kind::Float))
            .unwrap_or_else(|_| vec![0.0; 3]);
    let scale = rig.mesh_scale.max(1e-4);
    let roots: HashSet<usize> = rig.root_joints.iter().copied().collect();
    let tol = sym_tol_frac * scale;
    let min_sep = min_sep_frac * scale;

    let mut best_pairs: Vec<(i64, i64, f32)> = Vec::new();
    let mut best_axis = 0usize;
    for ax in 0..2usize {
        let others: Vec<usize> = (0..3).filter(|&k| k != ax).collect();
        let mut cand: Vec<(f64, usize, usize, f64)> = Vec::new();
        for i in 0..j_cnt {
            if roots.contains(&i) {
                continue;
            }
            for j in (i + 1)..j_cnt {
                if roots.contains(&j) {
                    continue;
                }
                let sep = ((rj[i * 3 + ax] - rj[j * 3 + ax]) as f64).abs();
                if sep < min_sep {
                    continue;
                }
                let mid_err = (((rj[i * 3 + ax] - center[ax]) + (rj[j * 3 + ax] - center[ax]))
                    as f64)
                    .abs();
                let o_err = others
                    .iter()
                    .map(|&o| ((rj[i * 3 + o] - rj[j * 3 + o]) as f64).abs())
                    .fold(0.0f64, f64::max);
                if mid_err <= tol && o_err <= tol {
                    cand.push((mid_err + o_err, i, j, sep));
                }
            }
        }
        cand.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = vec![false; j_cnt];
        let mut pairs = Vec::new();
        for (_, i, j, sep) in cand {
            if used[i] || used[j] {
                continue;
            }
            used[i] = true;
            used[j] = true;
            let (pi, ni) = if rj[i * 3 + ax] > rj[j * 3 + ax] {
                (i as i64, j as i64)
            } else {
                (j as i64, i as i64)
            };
            pairs.push((pi, ni, sep as f32));
        }
        if pairs.len() > best_pairs.len() {
            best_pairs = pairs;
            best_axis = ax;
        }
    }

    let mut lv = [0.0f32; 3];
    lv[best_axis] = 1.0;
    let lat_vec = Tensor::from_slice(&lv).to_device(dev);
    if best_pairs.is_empty() {
        return (
            Tensor::zeros([0], (Kind::Int64, dev)),
            Tensor::zeros([0], (Kind::Int64, dev)),
            Tensor::zeros([0], (Kind::Float, dev)),
            lat_vec,
        );
    }
    let pos_v: Vec<i64> = best_pairs.iter().map(|p| p.0).collect();
    let neg_v: Vec<i64> = best_pairs.iter().map(|p| p.1).collect();
    let sep_v: Vec<f32> = best_pairs.iter().map(|p| p.2).collect();
    (
        Tensor::from_slice(&pos_v).to_device(dev),
        Tensor::from_slice(&neg_v).to_device(dev),
        Tensor::from_slice(&sep_v).to_device(dev),
        lat_vec,
    )
}

fn clean_contact_runs(mask: &[bool], fill: usize, shortest: usize) -> Vec<(usize, usize)> {
    let mut m = mask.to_vec();
    let t_len = m.len();
    let mut t = 0;
    while t < t_len {
        if !m[t] {
            let mut e = t;
            while e < t_len && !m[e] {
                e += 1;
            }
            if t > 0 && e < t_len && (e - t) <= fill {
                for item in &mut m[t..e] {
                    *item = true;
                }
            }
            t = e;
        } else {
            t += 1;
        }
    }
    let mut out = Vec::new();
    t = 0;
    while t < t_len {
        if m[t] {
            let mut e = t;
            while e < t_len && m[e] {
                e += 1;
            }
            if (e - t) >= shortest {
                out.push((t, e));
            }
            t = e;
        } else {
            t += 1;
        }
    }
    out
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

pub fn find_planted_contacts(
    joints_3d: &Tensor,       // [T, J, 3]
    contact_indices: &Tensor, // [K_c] i64
    rest_heights: &Tensor,    // [K_c] f32
    fps: f64,
) -> (Tensor, Tensor, Vec<Vec<(usize, usize)>>, Tensor) {
    let _ng = tch::no_grad_guard();
    let t_len = joints_3d.size()[0] as usize;
    let k_c = contact_indices.size()[0] as usize;
    let dev = joints_3d.device();
    if t_len < 4 || k_c == 0 {
        return (
            Tensor::zeros([t_len as i64, k_c as i64, 3], (Kind::Float, dev)),
            Tensor::zeros([t_len as i64, k_c as i64], (Kind::Float, dev)),
            vec![Vec::new(); k_c],
            Tensor::zeros([2], (Kind::Float, dev)),
        );
    }
    let j_cnt = joints_3d.size()[1] as usize;
    let j_cpu: Vec<f32> = Vec::try_from(
        joints_3d
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let cidx: Vec<i64> =
        Vec::try_from(contact_indices.to_device(Device::Cpu)).unwrap_or_default();
    let h0: Vec<f32> =
        Vec::try_from(rest_heights.to_device(Device::Cpu).to_kind(Kind::Float)).unwrap_or_default();

    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for i in 0..(t_len * j_cnt) {
        let z = j_cpu[i * 3 + 2] as f64;
        z_min = z_min.min(z);
        z_max = z_max.max(z);
    }
    let tall = (z_max - z_min).max(0.2);
    let tol_z = (0.02 * tall).max(0.02);
    let tol_v = (0.008 * tall).max(0.010) * (24.0 / fps.max(1.0));

    let mut pos = vec![[0.0f64; 3]; t_len * k_c];
    for t in 0..t_len {
        for k in 0..k_c {
            let ji = cidx[k] as usize;
            let base = (t * j_cnt + ji) * 3;
            pos[t * k_c + k] = [
                j_cpu[base] as f64,
                j_cpu[base + 1] as f64,
                j_cpu[base + 2] as f64,
            ];
        }
    }
    let mut vel = vec![[0.0f64; 2]; t_len * k_c];
    for k in 0..k_c {
        for t in 0..t_len {
            let (p_prev, p_next, denom) = if t == 0 {
                (pos[k], pos[k_c + k], 1.0)
            } else if t + 1 == t_len {
                (pos[(t_len - 2) * k_c + k], pos[(t_len - 1) * k_c + k], 1.0)
            } else {
                (pos[(t - 1) * k_c + k], pos[(t + 1) * k_c + k], 2.0)
            };
            vel[t * k_c + k] = [(p_next[0] - p_prev[0]) / denom, (p_next[1] - p_prev[1]) / denom];
        }
    }
    let mut near = vec![false; t_len * k_c];
    let mut gx_vals = Vec::new();
    let mut gy_vals = Vec::new();
    for t in 0..t_len {
        for k in 0..k_c {
            if pos[t * k_c + k][2] - (h0[k] as f64) < tol_z {
                near[t * k_c + k] = true;
                gx_vals.push(vel[t * k_c + k][0]);
                gy_vals.push(vel[t * k_c + k][1]);
            }
        }
    }
    let mut g = if gx_vals.len() >= 10 {
        [median_f64(&mut gx_vals), median_f64(&mut gy_vals)]
    } else {
        [0.0, 0.0]
    };
    if (g[0] * g[0] + g[1] * g[1]).sqrt() < 0.25 * tol_v {
        g = [0.0, 0.0];
    }

    let mut runs_list = Vec::with_capacity(k_c);
    let mut tgt = vec![0.0f32; t_len * k_c * 3];
    let mut w = vec![0.0f32; t_len * k_c];
    for k in 0..k_c {
        let planted: Vec<bool> = (0..t_len)
            .map(|t| {
                if !near[t * k_c + k] {
                    return false;
                }
                let vx = vel[t * k_c + k][0] - g[0];
                let vy = vel[t * k_c + k][1] - g[1];
                (vx * vx + vy * vy).sqrt() < tol_v
            })
            .collect();
        let rr = clean_contact_runs(&planted, 2, 4);
        for &(a, b) in &rr {
            let len = (b - a) as f64;
            let mut p0x = 0.0;
            let mut p0y = 0.0;
            for t in a..b {
                let dt = (t - a) as f64;
                p0x += pos[t * k_c + k][0] - g[0] * dt;
                p0y += pos[t * k_c + k][1] - g[1] * dt;
            }
            p0x /= len;
            p0y /= len;
            for t in a..b {
                let dt = (t - a) as f64;
                let idx = (t * k_c + k) * 3;
                tgt[idx] = (p0x + g[0] * dt) as f32;
                tgt[idx + 1] = (p0y + g[1] * dt) as f32;
                tgt[idx + 2] = h0[k];
                w[t * k_c + k] = if t == a || t + 1 == b { 0.5 } else { 1.0 };
            }
        }
        runs_list.push(rr);
    }

    (
        Tensor::from_slice(&tgt)
            .reshape([t_len as i64, k_c as i64, 3])
            .to_device(dev),
        Tensor::from_slice(&w)
            .reshape([t_len as i64, k_c as i64])
            .to_device(dev),
        runs_list,
        Tensor::from_slice(&[g[0] as f32, g[1] as f32]).to_device(dev),
    )
}

/// Backwards-compatible 7-arg `solve_poses_lm` wrapper delegating to `solve_poses_lm_full`.
#[allow(clippy::too_many_arguments)]
pub fn solve_poses_lm(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
    init_joint_rot: Option<&Tensor>,
    init_global_rot: Option<&Tensor>,
    init_global_trans: Option<&Tensor>,
    temporal_prev_rot: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor), String> {
    solve_poses_lm_full(
        rig,
        corr,
        cfg,
        init_joint_rot,
        init_global_rot,
        init_global_trans,
        temporal_prev_rot,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

struct TrunkInfo {
    t_lca: Tensor,
    r_rest_tlca: Tensor,
    t_between: Vec<Vec<i64>>,
}

struct BilatData {
    k_b: i64,
    b_rest: Tensor,
    b_si: Tensor,
    b_sw: Tensor,
    b_sep: Tensor,
    lat_vec: Tensor,
    b_lca: Tensor,
    r_rest_lca: Tensor,
    b_jmask: Tensor,
    trunk_info: Option<TrunkInfo>,
    r_fallback: i64,
    r_rest_root: Tensor,
    x_rest_corr_s: Tensor,
}

impl BilatData {
    fn pair_lat_axes(&self, jw: &Tensor) -> Tensor {
        let r_cur_raw = jw
            .index_select(1, &self.b_lca)
            .narrow(-2, 0, 3)
            .narrow(-1, 0, 3);
        let r_cur = &r_cur_raw
            / r_cur_raw
                .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                .clamp_min(1e-6);
        let r_delta = r_cur.matmul(&self.r_rest_lca.transpose(-1, -2).unsqueeze(0));
        r_delta.matmul(&self.lat_vec.unsqueeze(-1)).squeeze_dim(-1)
    }

    fn root_lat_axis(&self, jw: &Tensor) -> Tensor {
        let r_raw = jw.select(1, self.r_fallback).narrow(-2, 0, 3).narrow(-1, 0, 3);
        let r_r = &r_raw
            / r_raw
                .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                .clamp_min(1e-6);
        r_r.matmul(&self.r_rest_root.transpose(0, 1).unsqueeze(0))
            .matmul(&self.lat_vec.unsqueeze(-1))
            .squeeze_dim(-1)
    }

    fn chirality_gate(&self, jw: &Tensor, corr: &Correspondences, mesh_scale: f64) -> Tensor {
        let inv_scale = 1.0 / mesh_scale.max(1e-4);
        let u_r = self.root_lat_axis(jw); // [B, 3]
        let p_root = jw.select(1, self.r_fallback).narrow(-2, 0, 3).select(-1, 3); // [B, 3]
        let cam_z = corr.cam_r.select(2, 2); // [B, M, 3]
        let lat_vis = (-(cam_z * u_r.unsqueeze(1))
            .sum_dim_intlist([-1i64].as_slice(), false, None)
            .square()
            + 1.0)
            .clamp_min(0.0)
            .sqrt();
        let p_rcam = corr
            .cam_r
            .matmul(&p_root.unsqueeze(1).unsqueeze(-1))
            .squeeze_dim(-1)
            + &corr.cam_t;
        let z_r = p_rcam.select(-1, 2).clamp_min(0.1 * mesh_scale);
        let p_ray_cam = Tensor::stack(
            &[
                corr.ray_uv.select(-1, 0) * &z_r,
                corr.ray_uv.select(-1, 1) * &z_r,
                z_r,
            ],
            -1,
        );
        let p_ray_w = corr
            .cam_r
            .transpose(-1, -2)
            .matmul(&(p_ray_cam - &corr.cam_t).unsqueeze(-1))
            .squeeze_dim(-1);
        let x_obs_s = ((p_ray_w - p_root.unsqueeze(1)) * u_r.unsqueeze(1))
            .sum_dim_intlist([-1i64].as_slice(), false, None)
            * inv_scale;
        let flipped = lat_vis
            .gt(0.5)
            .logical_and(&(&self.x_rest_corr_s * x_obs_s).lt(-0.05));
        Tensor::full_like(&self.x_rest_corr_s, 0.02)
            .where_self(&flipped, &Tensor::ones_like(&self.x_rest_corr_s))
    }

    fn trunk_lat_axes(&self, jw: &Tensor) -> Option<(Tensor, Tensor)> {
        let tr = self.trunk_info.as_ref()?;
        let u_r = self.root_lat_axis(jw);
        let r_raw = jw
            .index_select(1, &tr.t_lca)
            .narrow(-2, 0, 3)
            .narrow(-1, 0, 3);
        let r_t = &r_raw
            / r_raw
                .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                .clamp_min(1e-6);
        let u_t = r_t
            .matmul(&tr.r_rest_tlca.transpose(-1, -2).unsqueeze(0))
            .matmul(&self.lat_vec.unsqueeze(-1))
            .squeeze_dim(-1);
        Some((u_r, u_t))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn solve_poses_lm_full(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
    init_joint_rot: Option<&Tensor>,
    init_global_rot: Option<&Tensor>,
    init_global_trans: Option<&Tensor>,
    temporal_prev_rot: Option<&Tensor>,
    contact_indices: Option<&Tensor>,
    contact_rest_z: Option<&Tensor>,
    plant_target: Option<&Tensor>,
    plant_weight: Option<&Tensor>,
    prior_joint_rot: Option<&Tensor>,
    prior_rot_conf: Option<&Tensor>,
    prior_joint_pos_rel: Option<&Tensor>,
    prior_pos_conf: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let rs = corr.rest_points.size();
    let (b, m) = (rs[0], rs[1]);
    let j = rig.joint_nodes.size()[0];
    let dev = corr.rest_points.device();
    let kind = Kind::Float;
    let eye3 = Tensor::eye(3, (kind, dev));

    let (mut joint_rot, mut global_rot, mut global_trans) = match init_joint_rot {
        None => {
            let (r_kab, t_kab) = solve_kabsch_root(corr, rig.mesh_scale, cfg, Some(rig));
            fold_global_into_single_root(rig, &r_kab, &t_kab)
        }
        Some(ijr) => {
            let jr = ijr.to_kind(kind).copy();
            let gr = match init_global_rot {
                Some(g) => g.to_kind(kind).copy(),
                None => eye3.unsqueeze(0).expand([b, 3, 3], false).copy(),
            };
            let gt = match init_global_trans {
                Some(t) => t.to_kind(kind).copy(),
                None => Tensor::zeros([b, 3], (kind, dev)),
            };
            (jr, gr, gt)
        }
    };

    let include_grot = rig.root_joints.len() != 1
        || (&global_rot - eye3.unsqueeze(0))
            .abs()
            .max()
            .double_value(&[])
            > 1e-4;
    let d = 3 * j + if include_grot { 6 } else { 3 };

    let mut nonroot_vec = vec![true; j as usize];
    for &r in &rig.root_joints {
        if r < j as usize {
            nonroot_vec[r] = false;
        }
    }
    let nonroot_mask = Tensor::from_slice(&nonroot_vec).to_device(dev);
    let nonroot_f = nonroot_mask.to_kind(kind);

    let k_skin = corr.skin_indices.size()[2];
    let anc_l = rig
        .joint_ancestors
        .index_select(0, &corr.skin_indices.reshape([-1]))
        .reshape([b, m, k_skin, j]);
    let eff_w = corr.skin_weights.unsqueeze(-1) * anc_l;
    let joint_obs = (eff_w.sum_dim_intlist([2i64].as_slice(), false, None)
        * corr.weight_2d.unsqueeze(-1))
    .sum_dim_intlist([1i64].as_slice(), false, None);

    let obs_ratio = (joint_obs / cfg.min_joint_obs.max(1e-3)).clamp(0.0, 1.0);
    let reg_core_t = Tensor::full([b, j], cfg.reg_nonroot, (kind, dev));
    let reg_leaf_t = Tensor::full([b, j], cfg.reg_nonroot * cfg.leaf_reg_mult, (kind, dev));
    let reg_base = reg_core_t.where_self(&rig.core_mask.unsqueeze(0), &reg_leaf_t);
    let reg_val = (-&obs_ratio + 1.0) * cfg.reg_unobserved + &obs_ratio * reg_base;
    let mut reg_j = reg_val.where_self(&nonroot_mask.unsqueeze(0), &Tensor::zeros_like(&reg_val));

    // Optional P3 visibility-adaptive rig-agnostic kinematic completion prior
    let prior_rot_f = prior_joint_rot.map(|t| t.to_device(dev).to_kind(kind));
    let w_prior_rot = if let (Some(_), true) = (prior_rot_f.as_ref(), cfg.joint_prior_rot_weight > 0.0)
    {
        let conf_r = match prior_rot_conf {
            Some(c) => c.to_device(dev).to_kind(kind).clamp(0.0, 1.0),
            None => Tensor::ones([b, j], (kind, dev)),
        };
        let occ_boost = -&obs_ratio * 0.75 + 1.0;
        let wpr = (&conf_r * &occ_boost * cfg.joint_prior_rot_weight)
            .where_self(&nonroot_mask.unsqueeze(0), &Tensor::zeros_like(&conf_r));
        reg_j = &reg_j * (-(&conf_r * (-&obs_ratio + 1.0) * 0.85) + 1.0).clamp_min(0.15);
        Some(wpr)
    } else {
        None
    };

    let use_mono_aniso = cfg.mono_aniso_tau > 0.0 && is_mono_view(corr);

    let prior_pos_f = prior_joint_pos_rel.map(|t| t.to_device(dev).to_kind(kind));
    let prior_pos_data = if let (Some(_), true) =
        (prior_pos_f.as_ref(), cfg.joint_prior_pos_weight > 0.0)
    {
        let conf_p = match prior_pos_conf {
            Some(c) => c.to_device(dev).to_kind(kind).clamp(0.0, 1.0),
            None => Tensor::ones([b, j], (kind, dev)),
        };
        let occ_boost_p = -&obs_ratio * 0.75 + 1.0;
        let wpp = (&conf_p * &occ_boost_p * cfg.joint_prior_pos_weight)
            .where_self(&nonroot_mask.unsqueeze(0), &Tensor::zeros_like(&conf_p));
        let j_rest_all = rig.rest_joints.unsqueeze(0).expand([b, j, 3], false).contiguous();
        let j_si_all = Tensor::arange(j, (Kind::Int64, dev))
            .view([1, j, 1])
            .expand([b, j, 1], false)
            .contiguous();
        let j_sw_all = Tensor::ones([b, j, 1], (kind, dev));
        let r_pidx = rig.root_joints.first().copied().unwrap_or(0) as i64;
        Some((wpp, j_rest_all, j_si_all, j_sw_all, r_pidx))
    } else {
        None
    };

    let inv_scale = 1.0 / rig.mesh_scale.max(1e-4);
    let z_thresh = 0.1 * rig.mesh_scale;
    let use_mono_centered = is_mono_centered(corr, cfg) && cfg.weight_3d > 0.0;
    let use_mono_ray_2d = is_mono_ray_space(corr, cfg);
    let tele_w_lm = if use_mono_centered {
        mono_telephoto_depth_weight(corr)
    } else {
        None
    };
    let ray_sp_s_lm = if use_mono_ray_2d {
        Some(ray_space_scale(corr, inv_scale))
    } else {
        None
    };
    let z_target_cam = if use_mono_centered {
        Some(
            (corr.cam_r.matmul(&corr.target_3d.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t)
                .select(-1, 2),
        )
    } else {
        None
    };

    // Multi-view V>=2 outside chamfer silhouette OR V==1 deadzoned bidirectional contour silhouette
    let mut sil_data: Option<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> = None;
    let mut mono_sil_data: Option<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> =
        None;
    if let (Some(p_fg), Some(_), Some(_), Some(_)) =
        (&corr.pred_fg, &corr.view_w2c, &corr.view_k, &corr.view_res)
    {
        let c_v = p_fg.size()[1];
        if cfg.silhouette_lm_weight > 0.0 && c_v >= 2 {
            let (d_fg, gx_fg, gy_fg) = compute_fg_dist_field(p_fg, 32);
            let v_cnt = rig.vertices.size()[0];
            let step = (v_cnt / 192).max(1);
            let v_sub_m = rig.vertices.slice(0, 0, v_cnt, step).to_kind(kind);
            let si_sub_m = rig.skin_indices.slice(0, 0, v_cnt, step);
            let sw_sub_m = rig.skin_weights.slice(0, 0, v_cnt, step).to_kind(kind);
            // Include all J rest joint centers so short/thin extremities always receive
            // multi-view visual-hull silhouette coverage regardless of mesh vertex density.
            let k_s = si_sub_m.size()[1];
            let j_si = Tensor::arange(j, (Kind::Int64, dev))
                .unsqueeze(1)
                .expand([j, k_s], false)
                .contiguous();
            let j_sw = Tensor::zeros([j, k_s], (kind, dev));
            let _ = j_sw.select(1, 0).fill_(1.0);
            let v_sub = Tensor::cat(&[&v_sub_m, &rig.rest_joints.to_kind(kind)], 0);
            let si_sub = Tensor::cat(&[&si_sub_m, &j_si], 0);
            let sw_sub = Tensor::cat(&[&sw_sub_m, &j_sw], 0);
            let p_s = v_sub.size()[0];
            sil_data = Some((
                d_fg,
                gx_fg,
                gy_fg,
                v_sub.unsqueeze(0).expand([b, p_s, 3], false).contiguous(),
                si_sub.unsqueeze(0).expand([b, p_s, k_s], false).contiguous(),
                sw_sub.unsqueeze(0).expand([b, p_s, k_s], false).contiguous(),
            ));
        } else if cfg.mono_silhouette_weight > 0.0 && c_v == 1 {
            let (d_fg, gx_fg, gy_fg) = compute_fg_dist_field(p_fg, 12);
            let (bnd_ndc, bnd_valid) = extract_fg_boundary_ndc(p_fg, 128);
            let v_cnt = rig.vertices.size()[0];
            let step = (v_cnt / 192).max(1);
            let v_sub = rig.vertices.slice(0, 0, v_cnt, step);
            let si_sub = rig.skin_indices.slice(0, 0, v_cnt, step);
            let sw_sub = rig.skin_weights.slice(0, 0, v_cnt, step);
            let p_s = v_sub.size()[0];
            let k_s = si_sub.size()[1];
            mono_sil_data = Some((
                d_fg,
                gx_fg,
                gy_fg,
                bnd_ndc,
                bnd_valid,
                v_sub.unsqueeze(0).expand([b, p_s, 3], false).contiguous(),
                si_sub.unsqueeze(0).expand([b, p_s, k_s], false).contiguous(),
                sw_sub.unsqueeze(0).expand([b, p_s, k_s], false).contiguous(),
            ));
        }
    }

    let use_ground = cfg.ground_floor_weight > 0.0
        && contact_indices.is_some_and(|ci| ci.numel() > 0)
        && contact_rest_z.is_some();
    let use_plant = cfg.foot_plant_weight > 0.0
        && contact_indices.is_some_and(|ci| ci.numel() > 0)
        && plant_target.is_some()
        && plant_weight.is_some();
    let contact_data = if use_ground || use_plant {
        let ci = contact_indices.unwrap();
        let k_c = ci.size()[0];
        let c_rest = rig
            .rest_joints
            .index_select(0, ci)
            .unsqueeze(0)
            .expand([b, k_c, 3], false)
            .contiguous();
        let c_si = ci.view([1, k_c, 1]).expand([b, k_c, 1], false).contiguous();
        let c_sw = Tensor::ones([b, k_c, 1], (kind, dev));
        let c_h0 = contact_rest_z.map(|cz| cz.to_device(dev).to_kind(kind) - 0.015 * rig.mesh_scale);
        Some((c_rest, c_si, c_sw, c_h0))
    } else {
        None
    };

    let bilat_data = if cfg.bilateral_noncross_weight > 0.0 {
        let (b_pos, b_neg, b_sep, lat_vec) = detect_bilateral_pairs(rig, 0.10, 0.16);
        let k_b = b_pos.size()[0];
        if k_b > 0 {
            let b_idx = Tensor::cat(&[&b_pos, &b_neg], 0);
            let b_rest = rig
                .rest_joints
                .index_select(0, &b_idx)
                .unsqueeze(0)
                .expand([b, 2 * k_b, 3], false)
                .contiguous();
            let b_si = b_idx
                .view([1, 2 * k_b, 1])
                .expand([b, 2 * k_b, 1], false)
                .contiguous();
            let b_sw = Tensor::ones([b, 2 * k_b, 1], (kind, dev));
            let r_fallback = rig.root_joints.first().copied().unwrap_or(0) as i64;
            let bp_cpu: Vec<i64> = Vec::try_from(b_pos.to_device(Device::Cpu)).unwrap_or_default();
            let bn_cpu: Vec<i64> = Vec::try_from(b_neg.to_device(Device::Cpu)).unwrap_or_default();
            let mut lca_list = Vec::with_capacity(k_b as usize);
            for (&pj, &nj) in bp_cpu.iter().zip(bn_cpu.iter()) {
                let mut anc_p = HashSet::new();
                let mut cur = pj;
                while cur >= 0 {
                    anc_p.insert(cur);
                    cur = rig.joint_parents[cur as usize];
                }
                let mut cur2 = nj;
                let mut lca = r_fallback;
                while cur2 >= 0 {
                    if anc_p.contains(&cur2) {
                        lca = cur2;
                        break;
                    }
                    cur2 = rig.joint_parents[cur2 as usize];
                }
                lca_list.push(lca);
            }
            let b_lca = Tensor::from_slice(&lca_list).to_device(dev);
            let b_lca_nodes = rig.joint_nodes.index_select(0, &b_lca);
            let r_rest_lca_raw = rig
                .rest_world
                .index_select(0, &b_lca_nodes)
                .narrow(1, 0, 3)
                .narrow(2, 0, 3);
            let r_rest_lca = &r_rest_lca_raw
                / r_rest_lca_raw
                    .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                    .clamp_min(1e-6);
            let non_anc = -rig
                .joint_ancestors
                .index_select(0, &b_lca)
                .to_kind(kind)
                + 1.0;
            let b_jmask = Tensor::cat(
                &[
                    non_anc.unsqueeze(-1).expand([k_b, j, 3], false).reshape([k_b, 3 * j]),
                    Tensor::zeros([k_b, d - 3 * j], (kind, dev)),
                ],
                -1,
            );
            let r_node = rig.joint_nodes.int64_value(&[r_fallback]);
            let r_rest_root_raw = rig
                .rest_world
                .select(0, r_node)
                .narrow(0, 0, 3)
                .narrow(1, 0, 3);
            let r_rest_root = &r_rest_root_raw
                / r_rest_root_raw
                    .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                    .clamp_min(1e-6);
            let p_rest_root = rig.rest_joints.select(0, r_fallback);
            let x_rest_corr_s = (&corr.rest_points - p_rest_root.view([1, 1, 3]))
                .matmul(&lat_vec.unsqueeze(-1))
                .squeeze_dim(-1)
                * inv_scale;

            let anc_cpu: Vec<f32> = Vec::try_from(
                rig.joint_ancestors
                    .to_device(Device::Cpu)
                    .to_kind(Kind::Float)
                    .contiguous()
                    .reshape([-1]),
            )
            .unwrap_or_default();
            let j_u = j as usize;
            let mut uniq_lcas: Vec<i64> = lca_list
                .iter()
                .copied()
                .filter(|&c| c != r_fallback && anc_cpu[(c as usize) * j_u + (r_fallback as usize)] > 0.5)
                .collect();
            uniq_lcas.sort_unstable();
            uniq_lcas.dedup();
            let trunk_info = if !uniq_lcas.is_empty() {
                let t_lca = Tensor::from_slice(&uniq_lcas).to_device(dev);
                let t_nodes = rig.joint_nodes.index_select(0, &t_lca);
                let r_tl_raw = rig
                    .rest_world
                    .index_select(0, &t_nodes)
                    .narrow(1, 0, 3)
                    .narrow(2, 0, 3);
                let r_rest_tlca = &r_tl_raw
                    / r_tl_raw
                        .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                        .clamp_min(1e-6);
                let t_between: Vec<Vec<i64>> = uniq_lcas
                    .iter()
                    .map(|&c| {
                        (0..j_u)
                            .filter(|&a| {
                                anc_cpu[(c as usize) * j_u + a] > 0.5
                                    && anc_cpu[(r_fallback as usize) * j_u + a] < 0.5
                            })
                            .map(|a| a as i64)
                            .collect()
                    })
                    .collect();
                Some(TrunkInfo {
                    t_lca,
                    r_rest_tlca,
                    t_between,
                })
            } else {
                None
            };
            Some(BilatData {
                k_b,
                b_rest,
                b_si,
                b_sw,
                b_sep,
                lat_vec,
                b_lca,
                r_rest_lca,
                b_jmask,
                trunk_info,
                r_fallback,
                r_rest_root,
                x_rest_corr_s,
            })
        } else {
            None
        }
    } else {
        None
    };

    let ch_gate = bilat_data.as_ref().map(|bd| {
        let (_, init_jw) = fk_from_matrices(rig, &joint_rot, Some(&global_rot), Some(&global_trans));
        bd.chirality_gate(&init_jw, corr, rig.mesh_scale)
    });

    let mut lam = Tensor::full([b], cfg.lm_damping_init, (kind, dev));
    let eye_d = Tensor::eye(d, (kind, dev)).unsqueeze(0);

    struct AnisoMetrics {
        reg: Tensor,           // [B, J, 3, 3]
        temp: Option<Tensor>,  // [B, J, 3, 3]
        prior: Option<Tensor>, // [B, J, 3, 3]
    }
    let embed_blk_diag = |blk: &Tensor| -> Tensor {
        let blk_mat = Tensor::zeros([b, 3 * j, 3 * j], (kind, dev));
        let _ = blk_mat
            .view([b, j, 3, j, 3])
            .diagonal(0, 1, 3)
            .copy_(&blk.permute([0, 2, 3, 1]));
        let out = Tensor::zeros([b, d, d], (kind, dev));
        let _ = out
            .narrow(1, 0, 3 * j)
            .narrow(2, 0, 3 * j)
            .copy_(&blk_mat);
        out
    };
    let build_aniso_from_h2 = |h2_mat: &Tensor| -> AnisoMetrics {
        // Lever-arm-proportional anisotropic null-space metric from per-joint 3x3 H_2d:
        // - Unobserved / out-of-plane axes (lam << tau): s_obs -> 0, full reg/temporal/P3 preserved.
        // - Well-conditioned proximal/trunk joints (c * lam >= reg): min(reg, c * lam) = reg (untouched).
        // - Lever-arm-starved distal limbs (tau < lam << reg/c): capped proportionally to lam so
        //   visible in-plane flexion (e.g. rearing knees) is never crushed by fixed scalar stiffness.
        let h2_blk = h2_mat
            .narrow(1, 0, 3 * j)
            .narrow(2, 0, 3 * j)
            .contiguous()
            .view([b, j, 3, j, 3])
            .diagonal(0, 1, 3)
            .permute([0, 3, 1, 2])
            .contiguous();
        let h2_sym = (&h2_blk + h2_blk.transpose(-1, -2)) * 0.5;
        let (evals, evecs) = h2_sym.linalg_eigh("L");
        let lam_p = evals.clamp_min(0.0);
        let lam2 = lam_p.square();
        let tau2 = cfg.mono_aniso_tau * cfg.mono_aniso_tau;
        let s_obs = &lam2 / (&lam2 + tau2); // [B, J, 3] in [0, 1]
        let nr_j1 = nonroot_f.view([1, j, 1]);
        let ev_t = evecs.transpose(-1, -2);

        let r_hi = reg_j.unsqueeze(-1);
        let r_cap = r_hi.minimum(&(&lam_p * cfg.mono_aniso_reg_inplane).clamp_min(0.15));
        let r_eigs = (&r_hi * (-&s_obs + 1.0) + &r_cap * &s_obs) * &nr_j1;
        let reg = evecs.matmul(&(r_eigs.unsqueeze(-1) * &ev_t));

        let temp = if temporal_prev_rot.is_some() && cfg.temporal_weight > 0.0 {
            let wt = Tensor::full_like(&lam_p, cfg.temporal_weight);
            let t_cap = wt.minimum(&(&lam_p * cfg.mono_aniso_temp_ratio).clamp_min(0.8));
            let s_nr = &s_obs * &nr_j1;
            let t_eigs = &wt * (-&s_nr + 1.0) + &t_cap * &s_nr;
            Some(evecs.matmul(&(t_eigs.unsqueeze(-1) * &ev_t)))
        } else {
            None
        };

        let prior = w_prior_rot.as_ref().map(|wpr| {
            let p_hi = wpr.unsqueeze(-1);
            let p_cap = p_hi.minimum(&(&lam_p * cfg.mono_aniso_p3_damp));
            let p_eigs = &p_hi * (-&s_obs + 1.0) + &p_cap * &s_obs;
            evecs.matmul(&(p_eigs.unsqueeze(-1) * &ev_t))
        });

        AnisoMetrics { reg, temp, prior }
    };

    let mut aniso_opt: Option<AnisoMetrics> = if use_mono_aniso {
        let eye_bj = eye3.view([1, 1, 3, 3]).expand([b, j, 3, 3], false);
        Some(AnisoMetrics {
            reg: reg_j.unsqueeze(-1).unsqueeze(-1) * &eye_bj,
            temp: if temporal_prev_rot.is_some() && cfg.temporal_weight > 0.0 {
                Some(&eye_bj * cfg.temporal_weight)
            } else {
                None
            },
            prior: w_prior_rot
                .as_ref()
                .map(|wpr| wpr.unsqueeze(-1).unsqueeze(-1) * &eye_bj),
        })
    } else {
        None
    };

    type MonoZState = (Tensor, Tensor, Tensor, Tensor);
    let eval_cost = |j_rot: &Tensor,
                     g_rot: &Tensor,
                     g_t: &Tensor,
                     h2_delta: f64,
                     h3_delta: f64,
                     aniso: Option<&AnisoMetrics>|
     -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Option<MonoZState>), String> {
        let (_, jw) = fk_from_matrices(rig, j_rot, Some(g_rot), Some(g_t));
        let y = lbs_deform_points(
            &jw,
            &rig.inverse_bind,
            &corr.rest_points,
            &corr.skin_indices,
            &corr.skin_weights,
        )?;
        let p_cam = corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t;

        let (c3, r3, w3, mono_z_state) = if let (true, Some(zt)) =
            (use_mono_centered, z_target_cam.as_ref())
        {
            let mut w3_base = &corr.weight_3d * cfg.weight_3d;
            if let Some(ref cg) = ch_gate {
                w3_base = w3_base * cg;
            }
            let (c3v, rz_rel, w3_rel, dz_bar, w_glob) = mono_centered_depth_eval(
                &p_cam,
                zt,
                &w3_base,
                inv_scale,
                h3_delta,
                cfg.mono_global_depth_weight,
                tele_w_lm.as_ref(),
            );
            let r3_dummy = (&y - &corr.target_3d) * inv_scale;
            (
                c3v,
                r3_dummy,
                w3_rel.shallow_clone(),
                Some((rz_rel, w3_rel, dz_bar, w_glob)),
            )
        } else {
            let r3v = (&y - &corr.target_3d) * inv_scale;
            let e3 = r3v
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let h3 = Tensor::ones_like(&e3)
                .where_self(&e3.le(h3_delta), &(e3.reciprocal() * h3_delta));
            let mut w3v = &corr.weight_3d * cfg.weight_3d * h3;
            if let Some(ref cg) = ch_gate {
                w3v = w3v * cg;
            }
            let c3v = 0.5
                * (&w3v * r3v.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None);
            (c3v, r3v, w3v, None)
        };

        let z_c = p_cam.select(-1, 2).clamp_min(z_thresh);
        let in_front = p_cam.select(-1, 2).gt(z_thresh).to_kind(kind);
        let r2 = if let Some(ref rss) = ray_sp_s_lm {
            (p_cam.narrow(-1, 0, 2) - p_cam.narrow(-1, 2, 1) * &corr.ray_uv) * rss
        } else {
            let base = p_cam.narrow(-1, 0, 2) / z_c.unsqueeze(-1) - &corr.ray_uv;
            match &corr.ray_scale {
                Some(rs) => base * rs,
                None => base,
            }
        };
        let e2 = r2
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .clamp_min(1e-6);
        let h2 =
            Tensor::ones_like(&e2).where_self(&e2.le(h2_delta), &(e2.reciprocal() * h2_delta));
        let mut w2 = &corr.weight_2d * cfg.weight_2d * h2 * &in_front;
        if let Some(ref cg) = ch_gate {
            w2 = w2 * cg;
        }
        let c2 = 0.5
            * (&w2 * r2.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None)
            + (&corr.weight_2d * cfg.weight_2d * (-&in_front + 1.0))
                .sum_dim_intlist([-1i64].as_slice(), false, None);

        let theta = so3_log(j_rot);
        let mut c_reg = if let Some(am) = aniso {
            0.5 * (&theta * am.reg.matmul(&theta.unsqueeze(-1)).squeeze_dim(-1))
                .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
        } else {
            0.5 * (&reg_j * theta.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None)
        };
        if cfg.joint_limit_weight > 0.0 && cfg.max_joint_angle_rad > 0.0 {
            let ang_j = theta.linalg_norm(2.0, [-1i64].as_slice(), false, None);
            let ex_j = (ang_j - cfg.max_joint_angle_rad).relu() * nonroot_f.unsqueeze(0);
            c_reg = c_reg
                + 0.5
                    * cfg.joint_limit_weight
                    * ex_j.square().sum_dim_intlist([-1i64].as_slice(), false, None);
        }
        if let Some(prev_r) = temporal_prev_rot {
            if cfg.temporal_weight > 0.0 {
                let d_temp = so3_log(&prev_r.transpose(-1, -2).matmul(j_rot));
                c_reg = if let Some(t_mat) = aniso.and_then(|am| am.temp.as_ref()) {
                    c_reg
                        + 0.5
                            * (&d_temp * t_mat.matmul(&d_temp.unsqueeze(-1)).squeeze_dim(-1))
                                .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
                } else {
                    c_reg
                        + 0.5
                            * cfg.temporal_weight
                            * d_temp
                                .square()
                                .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
                };
            }
        }
        if let (Some(pr), Some(wpr)) = (prior_rot_f.as_ref(), w_prior_rot.as_ref()) {
            let d_pr = so3_log(&pr.transpose(-1, -2).matmul(j_rot));
            c_reg = if let Some(p_mat) = aniso.and_then(|am| am.prior.as_ref()) {
                c_reg
                    + 0.5
                        * (&d_pr * p_mat.matmul(&d_pr.unsqueeze(-1)).squeeze_dim(-1))
                            .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
            } else {
                c_reg
                    + 0.5
                        * (wpr * d_pr.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                            .sum_dim_intlist([-1i64].as_slice(), false, None)
            };
        }
        if let (Some(pp), Some((w_pp, _, _, _, r_pidx))) =
            (prior_pos_f.as_ref(), prior_pos_data.as_ref())
        {
            let p_j_all = jw.narrow(-2, 0, 3).select(-1, 3);
            let p_j_rel = &p_j_all - p_j_all.narrow(1, *r_pidx, 1);
            let r_jp = (p_j_rel - pp) * inv_scale;
            c_reg = c_reg
                + 0.5
                    * (w_pp * r_jp.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                        .sum_dim_intlist([-1i64].as_slice(), false, None);
        }

        let mut c_sil = Tensor::zeros_like(&c2);
        if let Some((ref d_fg, _, _, ref v_sub, ref si_sub, ref sw_sub)) = sil_data {
            let vw2c = corr.view_w2c.as_ref().unwrap();
            let vk = corr.view_k.as_ref().unwrap();
            let vres = corr.view_res.as_ref().unwrap();
            let ds = d_fg.size();
            let (c_v, hf, wf) = (ds[1], ds[3], ds[4]);
            let ys_p = lbs_deform_points(&jw, &rig.inverse_bind, v_sub, si_sub, sw_sub)?;
            let p_s = ys_p.size()[1];
            let cv = ys_p
                .unsqueeze(1)
                .matmul(&vw2c.narrow(-2, 0, 3).narrow(-1, 0, 3).transpose(-1, -2))
                + vw2c.narrow(-2, 0, 3).select(-1, 3).unsqueeze(-2);
            let zs = cv.select(-1, 2).clamp_min(z_thresh);
            let px = cv.matmul(&vk.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) / &zs) / vres.narrow(-1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) / &zs) / vres.narrow(-1, 1, 1) - 1.0;
            let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1).reshape([b * c_v, p_s, 1, 2]);
            let d_s = d_fg
                .reshape([b * c_v, 1, hf, wf])
                .grid_sampler(&grid, 0, 1, false)
                .reshape([b, c_v * p_s]);
            c_sil = 0.5
                * cfg.silhouette_lm_weight
                * d_s.square().sum_dim_intlist([-1i64].as_slice(), false, None);
        } else if let Some((
            ref d_fg,
            _,
            _,
            ref bnd_ndc,
            ref bnd_valid,
            ref v_sub,
            ref si_sub,
            ref sw_sub,
        )) = mono_sil_data
        {
            let vw2c = corr.view_w2c.as_ref().unwrap();
            let vk = corr.view_k.as_ref().unwrap();
            let vres = corr.view_res.as_ref().unwrap();
            let ys_p = lbs_deform_points(&jw, &rig.inverse_bind, v_sub, si_sub, sw_sub)?;
            let p_s = ys_p.size()[1];
            let rc_0 = vw2c.select(1, 0).narrow(1, 0, 3).narrow(2, 0, 3);
            let tc_0 = vw2c.select(1, 0).narrow(1, 0, 3).select(2, 3);
            let kc_0 = vk.select(1, 0);
            let res_0 = vres.select(1, 0);
            let cv = ys_p.matmul(&rc_0.transpose(-1, -2)) + tc_0.unsqueeze(1);
            let in_f_s = cv.select(-1, 2).gt(z_thresh);
            let zs = cv.select(-1, 2).clamp_min(z_thresh);
            let px = cv.matmul(&kc_0.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) / &zs) / res_0.narrow(1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) / &zs) / res_0.narrow(1, 1, 1) - 1.0;
            let uv_s = Tensor::stack(&[&u_ndc, &v_ndc], -1); // [B, P_s, 2]
            let d_s_raw = d_fg
                .select(1, 0)
                .grid_sampler(&uv_s.unsqueeze(2), 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let d_s = d_s_raw.where_self(&in_f_s, &Tensor::zeros_like(&d_s_raw));
            let c_fwd = 0.5
                * cfg.mono_silhouette_weight
                * d_s.square().sum_dim_intlist([-1i64].as_slice(), false, None);

            let dist2 = Tensor::cdist(bnd_ndc, &uv_s, 2.0, None)
                .square()
                .masked_fill(&in_f_s.unsqueeze(1).logical_not(), 1e6);
            let nn_idx = dist2.argmin(-1, false); // [B, K_b]
            let uv_nn = uv_s.gather(1, &nn_idx.unsqueeze(-1).expand([-1, -1, 2], false), false);
            let r_rev_raw = uv_nn - bnd_ndc;
            let e_rev_raw = r_rev_raw
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let e_rev = (&e_rev_raw - 0.03).relu();
            let r_rev = &r_rev_raw * (&e_rev / &e_rev_raw).unsqueeze(-1);
            let h_rev_d = 0.15;
            let h_rev = Tensor::ones_like(&e_rev).where_self(
                &e_rev.le(h_rev_d),
                &(e_rev.clamp_min(1e-6).reciprocal() * h_rev_d),
            );
            let n_bnd = bnd_valid
                .to_kind(kind)
                .sum_dim_intlist([-1i64].as_slice(), true, None)
                .clamp_min(1.0);
            let rev_scale = (p_s as f64) / n_bnd;
            let w_rev = bnd_valid.to_kind(kind)
                * e_rev.gt(1e-6).to_kind(kind)
                * cfg.mono_silhouette_weight
                * rev_scale
                * h_rev;
            let c_rev = 0.5
                * (w_rev * r_rev.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None);
            c_sil = c_fwd + c_rev;
        }

        let mut c_con = Tensor::zeros_like(&c2);
        if let Some((ref c_rest, ref c_si, ref c_sw, ref c_h0)) = contact_data {
            let p_c = lbs_deform_points(&jw, &rig.inverse_bind, c_rest, c_si, c_sw)?;
            if let (true, Some(h0)) = (use_ground, c_h0.as_ref()) {
                let pen = (h0.unsqueeze(0) - p_c.select(-1, 2)).relu() * inv_scale;
                c_con = c_con
                    + 0.5
                        * cfg.ground_floor_weight
                        * pen.square().sum_dim_intlist([-1i64].as_slice(), false, None);
            }
            if let (true, Some(pt), Some(pw)) = (use_plant, plant_target, plant_weight) {
                let rp = (&p_c - pt) * inv_scale;
                c_con = c_con
                    + 0.5
                        * cfg.foot_plant_weight
                        * (pw * rp.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                            .sum_dim_intlist([-1i64].as_slice(), false, None);
            }
        }
        if let Some(ref bd) = bilat_data {
            let p_b = lbs_deform_points(&jw, &rig.inverse_bind, &bd.b_rest, &bd.b_si, &bd.b_sw)?;
            let u_lat = bd.pair_lat_axes(&jw);
            let sep_cur = ((p_b.narrow(1, 0, bd.k_b) - p_b.narrow(1, bd.k_b, bd.k_b)) * u_lat)
                .sum_dim_intlist([-1i64].as_slice(), false, None);
            let pen_b = (bd.b_sep.unsqueeze(0) * 0.02 - sep_cur).relu() * inv_scale;
            c_con = c_con
                + 0.5
                    * cfg.bilateral_noncross_weight
                    * pen_b.square().sum_dim_intlist([-1i64].as_slice(), false, None);
            if let Some((u_r, u_t)) = bd.trunk_lat_axes(&jw) {
                let dot_tr = (u_t * u_r.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
                let pen_tr = (-dot_tr + 0.60).relu();
                c_con = c_con
                    + 0.5
                        * cfg.bilateral_noncross_weight
                        * pen_tr.square().sum_dim_intlist([-1i64].as_slice(), false, None);
            }
        }
        let ws = Tensor::stack(&[&w3, &w2], -1);
        Ok((c3 + c2 + c_reg + c_sil + c_con, jw, y, r3, r2, ws, mono_z_state))
    };

    let init_mult = if cfg.coarse_huber_mult > 1.0 && cfg.lm_iters >= 2 {
        cfg.coarse_huber_mult
    } else {
        1.0
    };
    let (mut cur_cost, mut cur_jw, _, mut cur_r3, mut cur_r2, mut cur_ws, mut cur_mono_z) =
        eval_cost(
            &joint_rot,
            &global_rot,
            &global_trans,
            cfg.huber_2d_delta * init_mult,
            cfg.huber_3d_delta * init_mult,
            aniso_opt.as_ref(),
        )?;

    let r0 = corr.cam_r.select(2, 0);
    let r1 = corr.cam_r.select(2, 1);
    let r2_row = corr.cam_r.select(2, 2);

    let reg_diag = reg_j
        .unsqueeze(-1)
        .expand([b, j, 3], false)
        .reshape([b, 3 * j]);
    let extra_zeros = Tensor::zeros([b, d - 3 * j], (kind, dev));
    let mut base_diag_j = reg_diag.shallow_clone();
    if temporal_prev_rot.is_some() && cfg.temporal_weight > 0.0 {
        base_diag_j = base_diag_j + cfg.temporal_weight;
    }
    if let Some(ref wpr) = w_prior_rot {
        base_diag_j = base_diag_j
            + wpr
                .unsqueeze(-1)
                .expand([b, j, 3], false)
                .reshape([b, 3 * j]);
    }
    let h_reg_mat = Tensor::cat(&[&base_diag_j, &extra_zeros], -1).diag_embed(0, -2, -1);

    let half_iters = cfg.lm_iters / 2;
    for it in 0..cfg.lm_iters {
        let mult = if cfg.coarse_huber_mult > 1.0 && it < half_iters {
            cfg.coarse_huber_mult
        } else {
            1.0
        };
        let h2_d = cfg.huber_2d_delta * mult;
        let h3_d = cfg.huber_3d_delta * mult;
        if cfg.coarse_huber_mult > 1.0 && it == half_iters && half_iters > 0 {
            let (cc, cjw, _, cr3, cr2, cws, cmz) = eval_cost(
                &joint_rot,
                &global_rot,
                &global_trans,
                h2_d,
                h3_d,
                aniso_opt.as_ref(),
            )?;
            cur_cost = cc;
            cur_jw = cjw;
            cur_r3 = cr3;
            cur_r2 = cr2;
            cur_ws = cws;
            cur_mono_z = cmz;
        }
        let (y, j_y) = analytical_lbs_jacobian(
            rig,
            &cur_jw,
            &corr.rest_points,
            &corr.skin_indices,
            &corr.skin_weights,
            &global_trans,
            include_grot,
        );
        let w3 = cur_ws.select(-1, 0);
        let w2 = cur_ws.select(-1, 1);

        let (mut h_mat, mut g_vec) = if let (true, Some((rz_rel, w_rel, dz_bar, w_glob))) =
            (use_mono_centered, cur_mono_z.as_ref())
        {
            let jz = r2_row.unsqueeze(2).matmul(&j_y).squeeze_dim(2) * inv_scale; // [B, M, D]
            let w_rel_sum = w_rel
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .clamp_min(1e-6);
            let jz_bar = (w_rel.unsqueeze(-1) * &jz)
                .sum_dim_intlist([1i64].as_slice(), false, None)
                / &w_rel_sum; // [B, D]
            let jz_rel = &jz - jz_bar.unsqueeze(1);
            let wjz = (&jz_rel * w_rel.unsqueeze(-1)).transpose(1, 2);
            let mut hm = wjz.bmm(&jz_rel);
            let mut gv = wjz.bmm(&rz_rel.unsqueeze(-1)).squeeze_dim(-1);
            if cfg.mono_global_depth_weight > 0.0 || tele_w_lm.is_some() {
                hm = hm + w_glob.view([b, 1, 1]) * (jz_bar.unsqueeze(-1) * jz_bar.unsqueeze(-2));
                gv = gv + (w_glob * dz_bar.select(-1, 0)).unsqueeze(-1) * &jz_bar;
            }
            (hm, gv)
        } else {
            let j3 = &j_y * inv_scale;
            let wj3_f = (&j3 * w3.unsqueeze(-1).unsqueeze(-1))
                .reshape([b, m * 3, d])
                .transpose(1, 2);
            let hm = wj3_f.bmm(&j3.reshape([b, m * 3, d]));
            let gv = wj3_f.bmm(&cur_r3.reshape([b, m * 3, 1])).squeeze_dim(-1);
            (hm, gv)
        };

        let p_cam = corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t;
        let p2 = if let Some(ref rss) = ray_sp_s_lm {
            Tensor::stack(
                &[
                    &r0 - corr.ray_uv.narrow(-1, 0, 1) * &r2_row,
                    &r1 - corr.ray_uv.narrow(-1, 1, 1) * &r2_row,
                ],
                2,
            ) * rss.unsqueeze(-1)
        } else {
            let inv_z = p_cam.select(-1, 2).clamp_min(z_thresh).reciprocal();
            let ux = p_cam.select(-1, 0) * &inv_z;
            let uy = p_cam.select(-1, 1) * &inv_z;
            let mut p2 = Tensor::stack(
                &[
                    (&r0 - ux.unsqueeze(-1) * &r2_row) * inv_z.unsqueeze(-1),
                    (&r1 - uy.unsqueeze(-1) * &r2_row) * inv_z.unsqueeze(-1),
                ],
                2,
            );
            if let Some(ref rs) = corr.ray_scale {
                p2 = p2 * rs.unsqueeze(-1);
            }
            p2
        };
        let j2 = p2.matmul(&j_y);
        let wj2_f = (&j2 * w2.unsqueeze(-1).unsqueeze(-1))
            .reshape([b, m * 2, d])
            .transpose(1, 2);
        let h2_mat = wj2_f.bmm(&j2.reshape([b, m * 2, d]));
        if use_mono_aniso && (it == 0 || (it == half_iters && half_iters > 0)) {
            aniso_opt = Some(build_aniso_from_h2(&h2_mat));
            let (cc, cjw, _, cr3, cr2, cws, cmz) = eval_cost(
                &joint_rot,
                &global_rot,
                &global_trans,
                h2_d,
                h3_d,
                aniso_opt.as_ref(),
            )?;
            cur_cost = cc;
            cur_jw = cjw;
            cur_r3 = cr3;
            cur_r2 = cr2;
            cur_ws = cws;
            cur_mono_z = cmz;
        }
        let h_reg_cur = if let Some(ref am) = aniso_opt {
            let mut tot_blk = am.reg.shallow_clone();
            if let Some(ref tm) = am.temp {
                tot_blk = tot_blk + tm;
            }
            if let Some(ref pm) = am.prior {
                tot_blk = tot_blk + pm;
            }
            embed_blk_diag(&tot_blk)
        } else {
            h_reg_mat.shallow_clone()
        };
        h_mat = h_mat + h2_mat + h_reg_cur;
        g_vec = g_vec + wj2_f.bmm(&cur_r2.reshape([b, m * 2, 1])).squeeze_dim(-1);

        if let Some((ref d_fg, ref gx_fg, ref gy_fg, ref v_sub, ref si_sub, ref sw_sub)) = sil_data
        {
            let vw2c = corr.view_w2c.as_ref().unwrap();
            let vk = corr.view_k.as_ref().unwrap();
            let vres = corr.view_res.as_ref().unwrap();
            let c_v = d_fg.size()[1];
            let (ys_p, j_ys) = analytical_lbs_jacobian(
                rig,
                &cur_jw,
                v_sub,
                si_sub,
                sw_sub,
                &global_trans,
                include_grot,
            );
            let p_s = ys_p.size()[1];
            for c_i in 0..c_v {
                let rc_i = vw2c.select(1, c_i).narrow(1, 0, 3).narrow(2, 0, 3);
                let tc_i = vw2c.select(1, c_i).narrow(1, 0, 3).select(2, 3);
                let kc_i = vk.select(1, c_i);
                let res_i = vres.select(1, c_i);
                let cv = ys_p.matmul(&rc_i.transpose(-1, -2)) + tc_i.unsqueeze(1);
                let inv_zs = cv.select(-1, 2).clamp_min(z_thresh).reciprocal();
                let px = cv.matmul(&kc_i.transpose(-1, -2));
                let u_ndc = 2.0 * (px.select(-1, 0) * &inv_zs) / res_i.narrow(1, 0, 1) - 1.0;
                let v_ndc = 2.0 * (px.select(-1, 1) * &inv_zs) / res_i.narrow(1, 1, 1) - 1.0;
                let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1).unsqueeze(2);
                let d_s = d_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let gx_s = gx_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let gy_s = gy_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let active = d_s
                    .gt(1e-5)
                    .logical_and(&cv.select(-1, 2).gt(z_thresh))
                    .to_kind(kind);
                let sx = (kc_i.select(1, 0).select(1, 0) * 2.0) / res_i.select(1, 0);
                let sy = (kc_i.select(1, 1).select(1, 1) * 2.0) / res_i.select(1, 1);
                let uxs = cv.select(-1, 0) * &inv_zs;
                let uys = cv.select(-1, 1) * &inv_zs;
                let r0s = rc_i.select(1, 0).unsqueeze(1);
                let r1s = rc_i.select(1, 1).unsqueeze(1);
                let r2s = rc_i.select(1, 2).unsqueeze(1);
                let du_dy = (&r0s - uxs.unsqueeze(-1) * &r2s)
                    * (&inv_zs * sx.unsqueeze(1)).unsqueeze(-1);
                let dv_dy = (&r1s - uys.unsqueeze(-1) * &r2s)
                    * (&inv_zs * sy.unsqueeze(1)).unsqueeze(-1);
                let dd_dy = gx_s.unsqueeze(-1) * du_dy + gy_s.unsqueeze(-1) * dv_dy;
                let j_sil = dd_dy.unsqueeze(2).matmul(&j_ys).squeeze_dim(2);
                let w_sil = active * cfg.silhouette_lm_weight;
                let wjs = (&j_sil * w_sil.unsqueeze(-1)).transpose(1, 2);
                h_mat = h_mat + wjs.bmm(&j_sil);
                g_vec = g_vec + wjs.bmm(&d_s.reshape([b, p_s, 1])).squeeze_dim(-1);
            }
        } else if let Some((
            ref d_fg,
            ref gx_fg,
            ref gy_fg,
            ref bnd_ndc,
            ref bnd_valid,
            ref v_sub,
            ref si_sub,
            ref sw_sub,
        )) = mono_sil_data
        {
            let vw2c = corr.view_w2c.as_ref().unwrap();
            let vk = corr.view_k.as_ref().unwrap();
            let vres = corr.view_res.as_ref().unwrap();
            let (ys_p, j_ys) = analytical_lbs_jacobian(
                rig,
                &cur_jw,
                v_sub,
                si_sub,
                sw_sub,
                &global_trans,
                include_grot,
            );
            let p_s = ys_p.size()[1];
            let k_bnd = bnd_ndc.size()[1];
            let rc_0 = vw2c.select(1, 0).narrow(1, 0, 3).narrow(2, 0, 3);
            let tc_0 = vw2c.select(1, 0).narrow(1, 0, 3).select(2, 3);
            let kc_0 = vk.select(1, 0);
            let res_0 = vres.select(1, 0);
            let cv = ys_p.matmul(&rc_0.transpose(-1, -2)) + tc_0.unsqueeze(1);
            let in_f_s = cv.select(-1, 2).gt(z_thresh);
            let inv_zs = cv.select(-1, 2).clamp_min(z_thresh).reciprocal();
            let px = cv.matmul(&kc_0.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) * &inv_zs) / res_0.narrow(1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) * &inv_zs) / res_0.narrow(1, 1, 1) - 1.0;
            let uv_s = Tensor::stack(&[&u_ndc, &v_ndc], -1);
            let grid = uv_s.unsqueeze(2);
            let d_s = d_fg
                .select(1, 0)
                .grid_sampler(&grid, 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let gx_s = gx_fg
                .select(1, 0)
                .grid_sampler(&grid, 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let gy_s = gy_fg
                .select(1, 0)
                .grid_sampler(&grid, 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let sx = (kc_0.select(1, 0).select(1, 0) * 2.0) / res_0.select(1, 0);
            let sy = (kc_0.select(1, 1).select(1, 1) * 2.0) / res_0.select(1, 1);
            let uxs = cv.select(-1, 0) * &inv_zs;
            let uys = cv.select(-1, 1) * &inv_zs;
            let r0s = rc_0.select(1, 0).unsqueeze(1);
            let r1s = rc_0.select(1, 1).unsqueeze(1);
            let r2s = rc_0.select(1, 2).unsqueeze(1);
            let du_dy =
                (&r0s - uxs.unsqueeze(-1) * &r2s) * (&inv_zs * sx.unsqueeze(1)).unsqueeze(-1);
            let dv_dy =
                (&r1s - uys.unsqueeze(-1) * &r2s) * (&inv_zs * sy.unsqueeze(1)).unsqueeze(-1);
            let active_f = d_s.gt(1e-5).logical_and(&in_f_s).to_kind(kind);
            let dd_dy = gx_s.unsqueeze(-1) * &du_dy + gy_s.unsqueeze(-1) * &dv_dy;
            let j_fwd = dd_dy.unsqueeze(2).matmul(&j_ys).squeeze_dim(2);
            let w_fwd = active_f * cfg.mono_silhouette_weight;
            let wjf = (&j_fwd * w_fwd.unsqueeze(-1)).transpose(1, 2);
            h_mat = h_mat + wjf.bmm(&j_fwd);
            g_vec = g_vec + wjf.bmm(&d_s.reshape([b, p_s, 1])).squeeze_dim(-1);

            let dist2 = Tensor::cdist(bnd_ndc, &uv_s, 2.0, None)
                .square()
                .masked_fill(&in_f_s.unsqueeze(1).logical_not(), 1e6);
            let nn_idx = dist2.argmin(-1, false);
            let uv_nn = uv_s.gather(1, &nn_idx.unsqueeze(-1).expand([-1, -1, 2], false), false);
            let r_rev_raw = uv_nn - bnd_ndc;
            let e_rev_raw = r_rev_raw
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let e_rev = (&e_rev_raw - 0.03).relu();
            let r_rev = &r_rev_raw * (&e_rev / &e_rev_raw).unsqueeze(-1);
            let h_rev_d = 0.15;
            let h_rev = Tensor::ones_like(&e_rev).where_self(
                &e_rev.le(h_rev_d),
                &(e_rev.clamp_min(1e-6).reciprocal() * h_rev_d),
            );
            let n_bnd = bnd_valid
                .to_kind(kind)
                .sum_dim_intlist([-1i64].as_slice(), true, None)
                .clamp_min(1.0);
            let rev_scale = (p_s as f64) / n_bnd;
            let w_rev = bnd_valid.to_kind(kind)
                * e_rev.gt(1e-6).to_kind(kind)
                * cfg.mono_silhouette_weight
                * rev_scale
                * h_rev;
            let p_uv = Tensor::stack(&[&du_dy, &dv_dy], 2); // [B, P_s, 2, 3]
            let j_uv = p_uv.matmul(&j_ys); // [B, P_s, 2, D]
            let j_rev = j_uv.gather(
                1,
                &nn_idx.unsqueeze(-1).unsqueeze(-1).expand([-1, -1, 2, d], false),
                false,
            );
            let wjr = (&j_rev * w_rev.unsqueeze(-1).unsqueeze(-1))
                .reshape([b, k_bnd * 2, d])
                .transpose(1, 2);
            h_mat = h_mat + wjr.bmm(&j_rev.reshape([b, k_bnd * 2, d]));
            g_vec = g_vec + wjr.bmm(&r_rev.reshape([b, k_bnd * 2, 1])).squeeze_dim(-1);
        }

        if let Some((ref c_rest, ref c_si, ref c_sw, ref c_h0)) = contact_data {
            let (p_c, j_c) = analytical_lbs_jacobian(
                rig,
                &cur_jw,
                c_rest,
                c_si,
                c_sw,
                &global_trans,
                include_grot,
            );
            let k_c = p_c.size()[1];
            if let (true, Some(h0)) = (use_ground, c_h0.as_ref()) {
                let below = p_c.select(-1, 2).lt_tensor(&h0.unsqueeze(0));
                if below.any().int64_value(&[]) != 0 {
                    let below_f = below.to_kind(kind);
                    let r_g = (p_c.select(-1, 2) - h0.unsqueeze(0)) * inv_scale * &below_f;
                    let j_gz = j_c.select(2, 2) * inv_scale;
                    let w_g = &below_f * cfg.ground_floor_weight;
                    let wjg = (&j_gz * w_g.unsqueeze(-1)).transpose(1, 2);
                    h_mat = h_mat + wjg.bmm(&j_gz);
                    g_vec = g_vec + wjg.bmm(&r_g.unsqueeze(-1)).squeeze_dim(-1);
                }
            }
            if let (true, Some(pt), Some(pw)) = (use_plant, plant_target, plant_weight) {
                let rp = (&p_c - pt) * inv_scale;
                let j_p = &j_c * inv_scale;
                let w_p = pw * cfg.foot_plant_weight;
                let wjp = (&j_p * w_p.unsqueeze(-1).unsqueeze(-1))
                    .reshape([b, k_c * 3, d])
                    .transpose(1, 2);
                h_mat = h_mat + wjp.bmm(&j_p.reshape([b, k_c * 3, d]));
                g_vec = g_vec + wjp.bmm(&rp.reshape([b, k_c * 3, 1])).squeeze_dim(-1);
            }
        }

        if let Some(ref bd) = bilat_data {
            let (p_b, j_b) = analytical_lbs_jacobian(
                rig,
                &cur_jw,
                &bd.b_rest,
                &bd.b_si,
                &bd.b_sw,
                &global_trans,
                include_grot,
            );
            let u_lat = bd.pair_lat_axes(&cur_jw);
            let v_diff = p_b.narrow(1, 0, bd.k_b) - p_b.narrow(1, bd.k_b, bd.k_b);
            let sep_cur = (&v_diff * &u_lat).sum_dim_intlist([-1i64].as_slice(), false, None);
            let crossed = sep_cur.lt_tensor(&(bd.b_sep.unsqueeze(0) * 0.02));
            if crossed.any().int64_value(&[]) != 0 {
                let cr_f = crossed.to_kind(kind);
                let r_bc = (&sep_cur - bd.b_sep.unsqueeze(0) * 0.02) * inv_scale * &cr_f;
                let j_diff = j_b.narrow(1, 0, bd.k_b) - j_b.narrow(1, bd.k_b, bd.k_b);
                let j_bc = (u_lat.unsqueeze(2).matmul(&j_diff).squeeze_dim(2) * inv_scale)
                    * bd.b_jmask.unsqueeze(0);
                let w_bc = cr_f * cfg.bilateral_noncross_weight;
                let wjbc = (&j_bc * w_bc.unsqueeze(-1)).transpose(1, 2);
                h_mat = h_mat + wjbc.bmm(&j_bc);
                g_vec = g_vec + wjbc.bmm(&r_bc.unsqueeze(-1)).squeeze_dim(-1);
            }
            if let Some(ref tr) = bd.trunk_info {
                if let Some((u_r, u_t)) = bd.trunk_lat_axes(&cur_jw) {
                    let dot_tr =
                        (&u_t * u_r.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
                    let twisted = dot_tr.lt(0.60);
                    if twisted.any().int64_value(&[]) != 0 {
                        let k_t = dot_tr.size()[1];
                        let tw_f = twisted.to_kind(kind);
                        let r_tr = (&dot_tr - 0.60) * &tw_f;
                        let j_tr = Tensor::zeros([b, k_t, d], (kind, dev));
                        for (ki, anc_list) in tr.t_between.iter().enumerate() {
                            let u_tk = u_t.select(1, ki as i64); // [B, 3]
                            for &a_idx in anc_list {
                                let a_a = cur_jw
                                    .select(1, a_idx)
                                    .narrow(-2, 0, 3)
                                    .narrow(-1, 0, 3)
                                    / rig.rest_scale.select(0, a_idx).view([1, 1, 3]);
                                let u_loc = Tensor::linalg_solve_ex(
                                    &a_a,
                                    &u_tk.unsqueeze(-1),
                                    true,
                                    false,
                                )
                                .0
                                .squeeze_dim(-1);
                                let du_da = -a_a.bmm(&skew_symmetric(&u_loc)); // [B, 3, 3]
                                let row = u_r.unsqueeze(1).bmm(&du_da).squeeze_dim(1); // [B, 3]
                                let _ = j_tr
                                    .select(1, ki as i64)
                                    .narrow(1, 3 * a_idx, 3)
                                    .copy_(&row);
                            }
                        }
                        let w_tr = tw_f * cfg.bilateral_noncross_weight;
                        let wjtr = (&j_tr * w_tr.unsqueeze(-1)).transpose(1, 2);
                        h_mat = h_mat + wjtr.bmm(&j_tr);
                        g_vec = g_vec + wjtr.bmm(&r_tr.unsqueeze(-1)).squeeze_dim(-1);
                    }
                }
            }
        }

        let theta = so3_log(&joint_rot); // [B, J, 3]
        let mut g_j_add = if let Some(ref am) = aniso_opt {
            am.reg
                .matmul(&theta.unsqueeze(-1))
                .squeeze_dim(-1)
                .reshape([b, 3 * j])
        } else {
            &reg_diag * theta.reshape([b, 3 * j])
        };
        if cfg.joint_limit_weight > 0.0 && cfg.max_joint_angle_rad > 0.0 {
            let ang_j = theta
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let over = ang_j
                .gt(cfg.max_joint_angle_rad)
                .logical_and(&nonroot_mask.unsqueeze(0));
            if over.any().int64_value(&[]) != 0 {
                let over_f = over.to_kind(kind);
                let u_dir = &theta / ang_j.unsqueeze(-1);
                let ex = (&ang_j - cfg.max_joint_angle_rad) * &over_f;
                let w_lim = over_f * cfg.joint_limit_weight;
                g_j_add = g_j_add
                    + (&w_lim.unsqueeze(-1) * ex.unsqueeze(-1) * &u_dir).reshape([b, 3 * j]);
                let h_blk = w_lim.unsqueeze(-1).unsqueeze(-1)
                    * (u_dir.unsqueeze(-1) * u_dir.unsqueeze(-2)); // [B, J, 3, 3]
                // Build block-diagonal [B, 3J, 3J] and add to H_mat[:, :3J, :3J]
                let h_lim = Tensor::zeros([b, d, d], (kind, dev));
                for r_i in 0..3i64 {
                    for c_i in 0..3i64 {
                        let diag_rc = h_blk.select(-2, r_i).select(-1, c_i); // [B, J]
                        let j_idx = Tensor::arange(j, (Kind::Int64, dev)) * 3;
                        let r_idx = (&j_idx + r_i).unsqueeze(0).expand([b, j], false);
                        let c_idx = (&j_idx + c_i).unsqueeze(0).expand([b, j], false);
                        let flat_b = Tensor::arange(b, (Kind::Int64, dev))
                            .unsqueeze(1)
                            .expand([b, j], false);
                        let lin = ((flat_b * d + r_idx) * d + c_idx).reshape([-1]);
                        let _ = h_lim.reshape([-1]).index_put_(
                            &[Some(lin)],
                            &diag_rc.reshape([-1]),
                            true,
                        );
                    }
                }
                h_mat = h_mat + h_lim;
            }
        }
        if let Some(prev_r) = temporal_prev_rot {
            if cfg.temporal_weight > 0.0 {
                let d_temp = so3_log(&prev_r.transpose(-1, -2).matmul(&joint_rot));
                if let Some(t_mat) = aniso_opt.as_ref().and_then(|am| am.temp.as_ref()) {
                    g_j_add = g_j_add
                        + t_mat
                            .matmul(&d_temp.unsqueeze(-1))
                            .squeeze_dim(-1)
                            .reshape([b, 3 * j]);
                } else {
                    g_j_add = g_j_add + cfg.temporal_weight * d_temp.reshape([b, 3 * j]);
                }
            }
        }
        if let (Some(pr), Some(wpr)) = (prior_rot_f.as_ref(), w_prior_rot.as_ref()) {
            let d_pr = so3_log(&pr.transpose(-1, -2).matmul(&joint_rot));
            if let Some(p_mat) = aniso_opt.as_ref().and_then(|am| am.prior.as_ref()) {
                g_j_add = g_j_add
                    + p_mat
                        .matmul(&d_pr.unsqueeze(-1))
                        .squeeze_dim(-1)
                        .reshape([b, 3 * j]);
            } else {
                let wpr3 = wpr.unsqueeze(-1).expand([b, j, 3], false).reshape([b, 3 * j]);
                g_j_add = g_j_add + wpr3 * d_pr.reshape([b, 3 * j]);
            }
        }
        g_vec = g_vec + Tensor::cat(&[&g_j_add, &extra_zeros], -1);

        if let (Some(pp), Some((w_pp, j_rest_all, j_si_all, j_sw_all, r_pidx))) =
            (prior_pos_f.as_ref(), prior_pos_data.as_ref())
        {
            let (p_j_all, j_j_all) = analytical_lbs_jacobian(
                rig,
                &cur_jw,
                j_rest_all,
                j_si_all,
                j_sw_all,
                &global_trans,
                include_grot,
            );
            let p_j_rel = &p_j_all - p_j_all.narrow(1, *r_pidx, 1);
            let r_jp = (p_j_rel - pp) * inv_scale;
            let j_jp = (&j_j_all - j_j_all.narrow(1, *r_pidx, 1)) * inv_scale;
            let wjjp = (&j_jp * w_pp.unsqueeze(-1).unsqueeze(-1))
                .reshape([b, j * 3, d])
                .transpose(1, 2);
            h_mat = h_mat + wjjp.bmm(&j_jp.reshape([b, j * 3, d]));
            g_vec = g_vec + wjjp.bmm(&r_jp.reshape([b, j * 3, 1])).squeeze_dim(-1);
        }

        let diag_h = h_mat.diagonal(0, -2, -1).clamp_min(1e-3);
        let h_damped =
            &h_mat + lam.unsqueeze(-1).unsqueeze(-1) * (diag_h.diag_embed(0, -2, -1) + 1e-3 * &eye_d);
        let delta = Tensor::linalg_solve_ex(&h_damped, &(-&g_vec).unsqueeze(-1), true, false)
            .0
            .squeeze_dim(-1)
            .nan_to_num(0.0, 0.0, 0.0);

        let d_j_raw = delta.narrow(1, 0, 3 * j).reshape([b, j, 3]);
        let d_j_norm = d_j_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-8);
        let d_j = &d_j_raw * (d_j_norm.reciprocal() * cfg.max_step_rad).clamp_max(1.0);
        let cand_j_rot = joint_rot.matmul(&rodrigues_exp(&d_j));

        let (cand_g_rot, cand_g_t) = if include_grot {
            let d_g_raw = delta.narrow(1, 3 * j, 3);
            let d_g_norm = d_g_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-8);
            let d_g = &d_g_raw * (d_g_norm.reciprocal() * cfg.max_step_rad).clamp_max(1.0);
            (
                rodrigues_exp(&d_g).matmul(&global_rot),
                &global_trans + delta.narrow(1, 3 * j + 3, 3),
            )
        } else {
            (
                global_rot.shallow_clone(),
                &global_trans + delta.narrow(1, 3 * j, 3),
            )
        };

        let (cand_cost, cand_jw, _, cand_r3, cand_r2, cand_ws, cand_mz) = eval_cost(
            &cand_j_rot,
            &cand_g_rot,
            &cand_g_t,
            h2_d,
            h3_d,
            aniso_opt.as_ref(),
        )?;
        let accept = cand_cost.lt_tensor(&cur_cost);
        let acc1 = accept.unsqueeze(-1);
        let acc2 = acc1.unsqueeze(-1);
        let acc3 = acc2.unsqueeze(-1);

        joint_rot = cand_j_rot.where_self(&acc3, &joint_rot);
        global_rot = cand_g_rot.where_self(&acc2, &global_rot);
        global_trans = cand_g_t.where_self(&acc1, &global_trans);
        cur_cost = cand_cost.where_self(&accept, &cur_cost);
        cur_jw = cand_jw.where_self(&acc3, &cur_jw);
        cur_r3 = cand_r3.where_self(&acc2, &cur_r3);
        cur_r2 = cand_r2.where_self(&acc2, &cur_r2);
        cur_ws = cand_ws.where_self(&acc2, &cur_ws);
        if let (Some((crz, cwr, cdz, cwg)), Some((orz, owr, odz, owg))) =
            (cand_mz, cur_mono_z.as_ref())
        {
            cur_mono_z = Some((
                crz.where_self(&acc1, orz),
                cwr.where_self(&acc1, owr),
                cdz.where_self(&acc1, odz),
                cwg.where_self(&accept, owg),
            ));
        }
        lam = (&lam * 0.5)
            .clamp_min(cfg.lm_damping_min)
            .where_self(&accept, &(&lam * 4.0).clamp_max(cfg.lm_damping_max));
    }

    Ok((joint_rot, global_rot, global_trans))
}

/// Exact `O(T)` constant-velocity Rauch-Tung-Striebel (RTS) Kalman smoother on `[T, D]`.
pub fn rts_smooth_cv(obs: &Tensor, obs_prec: &Tensor, q_acc: f64) -> Tensor {
    let _ng = tch::no_grad_guard();
    let s = obs.size();
    let (t_len, d) = (s[0], s[1]);
    if t_len <= 2 {
        return obs.copy();
    }
    let dev = obs.device();
    let kind = Kind::Double;
    let y = obs.to_kind(kind);
    let prec = obs_prec.to_kind(kind).clamp_min(0.0);

    let mut x0 = y.select(0, 0).copy();
    let mut x1 = Tensor::zeros([d], (kind, dev));
    let mut p00 = Tensor::full([d], 1e4, (kind, dev));
    let mut p01 = Tensor::zeros([d], (kind, dev));
    let mut p11 = Tensor::full([d], 1e4, (kind, dev));
    let (q00, q01, q11) = (0.25 * q_acc, 0.5 * q_acc, q_acc);

    let mut xf0 = Vec::with_capacity(t_len as usize);
    let mut xf1 = Vec::with_capacity(t_len as usize);
    let mut pf00 = Vec::with_capacity(t_len as usize);
    let mut pf01 = Vec::with_capacity(t_len as usize);
    let mut pf11 = Vec::with_capacity(t_len as usize);
    let mut xp0 = Vec::with_capacity(t_len as usize);
    let mut xp1 = Vec::with_capacity(t_len as usize);
    let mut pp00 = Vec::with_capacity(t_len as usize);
    let mut pp01 = Vec::with_capacity(t_len as usize);
    let mut pp11 = Vec::with_capacity(t_len as usize);

    for t in 0..t_len {
        let (x0_p, x1_p, p00_p, p01_p, p11_p) = if t == 0 {
            (
                x0.shallow_clone(),
                x1.shallow_clone(),
                p00.shallow_clone(),
                p01.shallow_clone(),
                p11.shallow_clone(),
            )
        } else {
            (
                &x0 + &x1,
                x1.shallow_clone(),
                &p00 + &p01 * 2.0 + &p11 + q00,
                &p01 + &p11 + q01,
                &p11 + q11,
            )
        };
        xp0.push(x0_p.shallow_clone());
        xp1.push(x1_p.shallow_clone());
        pp00.push(p00_p.shallow_clone());
        pp01.push(p01_p.shallow_clone());
        pp11.push(p11_p.shallow_clone());

        let r_inv = prec.select(0, t);
        let gain = &r_inv / (&p00_p * &r_inv + 1.0);
        let innov = y.select(0, t) - &x0_p;
        let k0 = &p00_p * &gain;
        let k1 = &p01_p * &gain;
        x0 = &x0_p + &k0 * &innov;
        x1 = &x1_p + &k1 * &innov;
        p00 = &p00_p - &k0 * &p00_p;
        p01 = &p01_p - &k0 * &p01_p;
        p11 = &p11_p - &k1 * &p01_p;
        xf0.push(x0.shallow_clone());
        xf1.push(x1.shallow_clone());
        pf00.push(p00.shallow_clone());
        pf01.push(p01.shallow_clone());
        pf11.push(p11.shallow_clone());
    }

    let n = t_len as usize;
    let mut xs0 = xf0[n - 1].copy();
    let mut xs1 = xf1[n - 1].copy();
    let mut out_rows: Vec<Tensor> = (0..n).map(|_| Tensor::new()).collect();
    out_rows[n - 1] = xs0.shallow_clone();
    for t in (0..(n - 1)).rev() {
        let a = &pf00[t] + &pf01[t];
        let b_v = &pf01[t];
        let c = &pf01[t] + &pf11[t];
        let d_v = &pf11[t];
        let (m00, m01, m11) = (&pp00[t + 1], &pp01[t + 1], &pp11[t + 1]);
        let det = (m00 * m11 - m01 * m01).clamp_min(1e-18);
        let inv00 = m11 / &det;
        let inv01 = -m01 / &det;
        let inv11 = m00 / &det;
        let c00 = &a * &inv00 + b_v * &inv01;
        let c01 = &a * &inv01 + b_v * &inv11;
        let c10 = &c * &inv00 + d_v * &inv01;
        let c11 = &c * &inv01 + d_v * &inv11;
        let dx0 = &xs0 - &xp0[t + 1];
        let dx1 = &xs1 - &xp1[t + 1];
        xs0 = &xf0[t] + c00 * &dx0 + c01 * &dx1;
        xs1 = &xf1[t] + c10 * &dx0 + c11 * &dx1;
        out_rows[t] = xs0.shallow_clone();
    }
    Tensor::stack(&out_rows, 0).to_kind(obs.kind())
}

/// Cut-locus-free manifold minimum-acceleration Gauss-Newton / RTS smoother on `SO(3)^T`.
pub fn rts_smooth_so3_manifold(
    r_seq: &Tensor,    // [T, J, 3, 3]
    obs_prec: &Tensor, // [T, J]
    q_acc: f64,
    iters: usize,
) -> Tensor {
    let _ng = tch::no_grad_guard();
    let s = r_seq.size();
    let (t_len, j) = (s[0], s[1]);
    if t_len <= 2 {
        return r_seq.copy();
    }
    let dev = r_seq.device();
    let kind = Kind::Double;
    let mut r_est = r_seq.copy();
    let lam = 1.0 / q_acc.max(1e-8);
    let w = obs_prec.to_kind(kind).clamp_min(0.0);

    let d2 = Tensor::zeros([t_len - 2, t_len], (kind, dev));
    for r in 0..(t_len - 2) {
        let _ = d2.narrow(0, r, 1).narrow(1, r, 1).fill_(1.0);
        let _ = d2.narrow(0, r, 1).narrow(1, r + 1, 1).fill_(-2.0);
        let _ = d2.narrow(0, r, 1).narrow(1, r + 2, 1).fill_(1.0);
    }
    let l_mat = d2.transpose(0, 1).matmul(&d2) * lam;
    let d2_t = d2.transpose(0, 1); // [T, T-2]

    for _ in 0..iters {
        let r_obs = so3_log(&r_est.transpose(-1, -2).matmul(r_seq)).to_kind(kind);
        let omega = so3_log(
            &r_est
                .narrow(0, 0, t_len - 1)
                .transpose(-1, -2)
                .matmul(&r_est.narrow(0, 1, t_len - 1)),
        )
        .to_kind(kind);
        let acc = omega.narrow(0, 1, t_len - 2) - omega.narrow(0, 0, t_len - 2); // [T-2, J, 3]
        let reg_rhs = d2_t
            .matmul(&acc.reshape([t_len - 2, j * 3]))
            .reshape([t_len, j, 3])
            * lam;
        let rhs = w.unsqueeze(-1) * r_obs - reg_rhs; // [T, J, 3]
        let h = l_mat.unsqueeze(0).expand([j, t_len, t_len], false)
            + w.transpose(0, 1).clamp_min(1e-9).diag_embed(0, -2, -1);
        let dtheta = Tensor::linalg_solve_ex(&h, &rhs.permute([1, 0, 2]), true, false)
            .0
            .permute([1, 0, 2]);
        r_est = r_est.matmul(&rodrigues_exp(&dtheta.to_kind(r_est.kind())));
    }
    r_est
}

pub fn video_observation_precision(rig: &PreparedNocsRig, corr: &Correspondences) -> (Tensor, Tensor) {
    let rs = corr.rest_points.size();
    let (t_len, m) = (rs[0], rs[1]);
    let j = rig.joint_nodes.size()[0];
    let k_skin = corr.skin_indices.size()[2];

    let w2 = &corr.weight_2d * corr.valid.to_kind(Kind::Float);
    let frame_mass = w2.sum_dim_intlist([1i64].as_slice(), false, None);
    let ref_mass = frame_mass.median().clamp_min(1e-3);
    let r_f = (&frame_mass / ref_mass).clamp(0.0, 1.5);
    let trans_prec = (&r_f * &r_f).where_self(&r_f.lt(1.0), &r_f);

    let anc_l = rig
        .joint_ancestors
        .index_select(0, &corr.skin_indices.reshape([-1]))
        .reshape([t_len, m, k_skin, j]);
    let eff_w = corr.skin_weights.unsqueeze(-1) * anc_l;
    let j_mass = (eff_w.sum_dim_intlist([2i64].as_slice(), false, None) * w2.unsqueeze(-1))
        .sum_dim_intlist([1i64].as_slice(), false, None);
    let (j_ref_raw, _) = j_mass.median_dim(0, true);
    let j_ref = j_ref_raw.clamp_min(1e-3);
    let r_j = (&j_mass / j_ref).clamp(0.0, 1.5);
    let j_prec = (&r_j * &r_j).where_self(&r_j.lt(1.0), &r_j);
    (trans_prec, j_prec)
}

/// Backwards-compatible 4-arg `solve_video_lm` wrapper.
pub fn solve_video_lm(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
    smooth_passes: usize,
) -> Result<(Tensor, Tensor, Tensor), String> {
    solve_video_lm_full(rig, corr, cfg, smooth_passes, None, None, None, None)
}

#[allow(clippy::too_many_arguments)]
pub fn solve_video_lm_full(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
    smooth_passes: usize,
    prior_joint_rot: Option<&Tensor>,
    prior_rot_conf: Option<&Tensor>,
    prior_joint_pos_rel: Option<&Tensor>,
    prior_pos_conf: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let t_len = corr.rest_points.size()[0];
    if t_len <= 1 {
        return solve_poses_lm_full(
            rig,
            corr,
            cfg,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            prior_joint_rot,
            prior_rot_conf,
            prior_joint_pos_rel,
            prior_pos_conf,
        );
    }

    let sl_opt = |x: Option<&Tensor>, s: i64, l: i64| x.map(|t| t.narrow(0, s, l));

    let w_temp = if cfg.temporal_weight > 0.0 {
        cfg.temporal_weight
    } else {
        12.0
    };
    let seq_cfg = SolverConfig {
        // Light causal warm-start prevents 180° local-minima snaps without introducing
        // first-order lag that attenuates fast distal limb peaks (e.g. rearing knees, walk strides);
        // zero-phase bidirectional midpoint passes + manifold RTS below handle smoothing.
        temporal_weight: w_temp * 0.25,
        ground_floor_weight: 0.0,
        foot_plant_weight: 0.0,
        ..cfg
    };

    let (j0, g0, t0) = solve_poses_lm_full(
        rig,
        &corr.narrow_batch(0, 1),
        cfg,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        sl_opt(prior_joint_rot, 0, 1).as_ref(),
        sl_opt(prior_rot_conf, 0, 1).as_ref(),
        sl_opt(prior_joint_pos_rel, 0, 1).as_ref(),
        sl_opt(prior_pos_conf, 0, 1).as_ref(),
    )?;
    let mut j_list = vec![j0];
    let mut g_list = vec![g0];
    let mut t_list = vec![t0];

    for frame in 1..t_len {
        let cf = corr.narrow_batch(frame, 1);
        let (jf, gf, tf) = solve_poses_lm_full(
            rig,
            &cf,
            seq_cfg,
            Some(j_list.last().unwrap()),
            Some(g_list.last().unwrap()),
            Some(t_list.last().unwrap()),
            Some(j_list.last().unwrap()),
            None,
            None,
            None,
            None,
            sl_opt(prior_joint_rot, frame, 1).as_ref(),
            sl_opt(prior_rot_conf, frame, 1).as_ref(),
            sl_opt(prior_joint_pos_rel, frame, 1).as_ref(),
            sl_opt(prior_pos_conf, frame, 1).as_ref(),
        )?;
        j_list.push(jf);
        g_list.push(gf);
        t_list.push(tf);
    }

    let mut j_all = Tensor::cat(&j_list, 0);
    let mut g_all = Tensor::cat(&g_list, 0);
    let mut t_all = Tensor::cat(&t_list, 0);

    let bidir_cfg = SolverConfig {
        lm_iters: cfg.lm_iters.min(8),
        coarse_huber_mult: 1.0,
        temporal_weight: w_temp,
        foot_plant_weight: 0.0,
        ..cfg
    };
    let (c_idx, c_h0) = if cfg.ground_floor_weight > 0.0 || cfg.foot_plant_weight > 0.0 {
        let (ci, ch) = detect_ground_contacts(rig, 0.12);
        (Some(ci), Some(ch))
    } else {
        (None, None)
    };
    let bidir_chunk = 64i64;
    for _ in 0..smooth_passes {
        let prev_r = Tensor::cat(&[j_all.narrow(0, 0, 1), j_all.narrow(0, 0, t_len - 1)], 0);
        let next_r = Tensor::cat(
            &[j_all.narrow(0, 1, t_len - 1), j_all.narrow(0, t_len - 1, 1)],
            0,
        );
        let mid_r = prev_r
            .matmul(&rodrigues_exp(&(0.5 * so3_log(&prev_r.transpose(-1, -2).matmul(&next_r)))));
        let mut j_chunks = Vec::new();
        let mut g_chunks = Vec::new();
        let mut t_chunks = Vec::new();
        let mut cs = 0i64;
        while cs < t_len {
            let len = (t_len - cs).min(bidir_chunk);
            let (jc, gc, tc) = solve_poses_lm_full(
                rig,
                &corr.narrow_batch(cs, len),
                bidir_cfg,
                Some(&j_all.narrow(0, cs, len)),
                Some(&g_all.narrow(0, cs, len)),
                Some(&t_all.narrow(0, cs, len)),
                Some(&mid_r.narrow(0, cs, len)),
                c_idx.as_ref(),
                c_h0.as_ref(),
                None,
                None,
                sl_opt(prior_joint_rot, cs, len).as_ref(),
                sl_opt(prior_rot_conf, cs, len).as_ref(),
                sl_opt(prior_joint_pos_rel, cs, len).as_ref(),
                sl_opt(prior_pos_conf, cs, len).as_ref(),
            )?;
            j_chunks.push(jc);
            g_chunks.push(gc);
            t_chunks.push(tc);
            cs += len;
        }
        j_all = Tensor::cat(&j_chunks, 0);
        g_all = Tensor::cat(&g_chunks, 0);
        t_all = Tensor::cat(&t_chunks, 0);
    }

    if let (true, Some(ci), Some(ch)) = (
        cfg.foot_plant_weight > 0.0 && t_len >= 4,
        c_idx.as_ref().filter(|c| c.numel() > 0),
        c_h0.as_ref(),
    ) {
        let (_, jw_pre) = fk_from_matrices(rig, &j_all, Some(&g_all), Some(&t_all));
        let (p_tgt, p_w, _, _) =
            find_planted_contacts(&jw_pre.narrow(-2, 0, 3).select(-1, 3), ci, ch, cfg.fps);
        if p_w.gt(0.0).any().int64_value(&[]) != 0 {
            let plant_cfg = SolverConfig {
                lm_iters: cfg.lm_iters.min(6),
                coarse_huber_mult: 1.0,
                temporal_weight: w_temp,
                ..cfg
            };
            let prev_r = Tensor::cat(&[j_all.narrow(0, 0, 1), j_all.narrow(0, 0, t_len - 1)], 0);
            let next_r = Tensor::cat(
                &[j_all.narrow(0, 1, t_len - 1), j_all.narrow(0, t_len - 1, 1)],
                0,
            );
            let mid_r = prev_r.matmul(&rodrigues_exp(
                &(0.5 * so3_log(&prev_r.transpose(-1, -2).matmul(&next_r))),
            ));
            let mut j_chunks = Vec::new();
            let mut g_chunks = Vec::new();
            let mut t_chunks = Vec::new();
            let mut cs = 0i64;
            while cs < t_len {
                let len = (t_len - cs).min(bidir_chunk);
                let (jc, gc, tc) = solve_poses_lm_full(
                    rig,
                    &corr.narrow_batch(cs, len),
                    plant_cfg,
                    Some(&j_all.narrow(0, cs, len)),
                    Some(&g_all.narrow(0, cs, len)),
                    Some(&t_all.narrow(0, cs, len)),
                    Some(&mid_r.narrow(0, cs, len)),
                    Some(ci),
                    Some(ch),
                    Some(&p_tgt.narrow(0, cs, len)),
                    Some(&p_w.narrow(0, cs, len)),
                    sl_opt(prior_joint_rot, cs, len).as_ref(),
                    sl_opt(prior_rot_conf, cs, len).as_ref(),
                    sl_opt(prior_joint_pos_rel, cs, len).as_ref(),
                    sl_opt(prior_pos_conf, cs, len).as_ref(),
                )?;
                j_chunks.push(jc);
                g_chunks.push(gc);
                t_chunks.push(tc);
                cs += len;
            }
            j_all = Tensor::cat(&j_chunks, 0);
            g_all = Tensor::cat(&g_chunks, 0);
            t_all = Tensor::cat(&t_chunks, 0);
        }
    }

    if cfg.rts_smooth && t_len > 2 {
        let (trans_prec, joint_prec) = video_observation_precision(rig, corr);
        let is_mono = corr
            .pred_fg
            .as_ref()
            .map_or(cfg.weight_3d > 0.05, |fg| fg.size()[1] == 1);
        let q_t = cfg.rts_q_trans.unwrap_or(if is_mono { 0.20 } else { 1.0 });
        let q_r = cfg.rts_q_rot.unwrap_or(if is_mono { 0.30 } else { 1.0 });
        let scale = rig.mesh_scale.max(1e-4);
        t_all = rts_smooth_cv(
            &(&t_all / scale),
            &trans_prec.unsqueeze(-1).expand([t_len, 3], false),
            q_t,
        ) * scale;
        j_all = rts_smooth_so3_manifold(&j_all, &joint_prec, q_r, 4);
    }

    Ok((j_all, g_all, t_all))
}
