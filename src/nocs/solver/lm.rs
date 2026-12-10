//! Batched analytical Lie-algebra `so(3)` Levenberg-Marquardt articulated pose solver.

use super::super::geometry::{PreparedNocsRig, rodrigues_exp, skew_symmetric, so3_log};
use super::{
    aniso::{AnisoMetrics, build_aniso_from_h2, embed_blk_diag, init_aniso_metrics},
    config::{Correspondences, SolverConfig},
    constraints::analytical_lbs_jacobian,
    lm_terms::{LmContext, MonoZState},
    rigid::{fold_global_into_single_root, solve_kabsch_root},
};
use tch::{Kind, Tensor};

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

impl<'a> LmContext<'a> {
    fn accumulate_silhouette_eqs(
        &self,
        cur_jw: &Tensor,
        global_trans: &Tensor,
        h_mat: &mut Tensor,
        g_vec: &mut Tensor,
    ) {
        let kind = Kind::Float;
        if let Some(ref sil) = self.stereo_sil {
            let vw2c = self.corr.view_w2c.as_ref().unwrap();
            let vk = self.corr.view_k.as_ref().unwrap();
            let vres = self.corr.view_res.as_ref().unwrap();
            let c_v = sil.d_fg.size()[1];
            let (ys_p, j_ys) = analytical_lbs_jacobian(
                self.rig,
                cur_jw,
                &sil.v_sub,
                &sil.si_sub,
                &sil.sw_sub,
                global_trans,
                self.include_grot,
            );
            let p_s = ys_p.size()[1];
            for c_i in 0..c_v {
                let rc_i = vw2c.select(1, c_i).narrow(1, 0, 3).narrow(2, 0, 3);
                let tc_i = vw2c.select(1, c_i).narrow(1, 0, 3).select(2, 3);
                let kc_i = vk.select(1, c_i);
                let res_i = vres.select(1, c_i);
                let cv = ys_p.matmul(&rc_i.transpose(-1, -2)) + tc_i.unsqueeze(1);
                let inv_zs = cv.select(-1, 2).clamp_min(self.z_thresh).reciprocal();
                let px = cv.matmul(&kc_i.transpose(-1, -2));
                let u_ndc = 2.0 * (px.select(-1, 0) * &inv_zs) / res_i.narrow(1, 0, 1) - 1.0;
                let v_ndc = 2.0 * (px.select(-1, 1) * &inv_zs) / res_i.narrow(1, 1, 1) - 1.0;
                let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1).unsqueeze(2);
                let d_s = sil
                    .d_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let gx_s = sil
                    .gx_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let gy_s = sil
                    .gy_fg
                    .select(1, c_i)
                    .grid_sampler(&grid, 0, 1, false)
                    .select(1, 0)
                    .select(2, 0);
                let active = d_s
                    .gt(1e-5)
                    .logical_and(&cv.select(-1, 2).gt(self.z_thresh))
                    .to_kind(kind);
                let sx = (kc_i.select(1, 0).select(1, 0) * 2.0) / res_i.select(1, 0);
                let sy = (kc_i.select(1, 1).select(1, 1) * 2.0) / res_i.select(1, 1);
                let uxs = cv.select(-1, 0) * &inv_zs;
                let uys = cv.select(-1, 1) * &inv_zs;
                let r0s = rc_i.select(1, 0).unsqueeze(1);
                let r1s = rc_i.select(1, 1).unsqueeze(1);
                let r2s = rc_i.select(1, 2).unsqueeze(1);
                let du_dy =
                    (&r0s - uxs.unsqueeze(-1) * &r2s) * (&inv_zs * sx.unsqueeze(1)).unsqueeze(-1);
                let dv_dy =
                    (&r1s - uys.unsqueeze(-1) * &r2s) * (&inv_zs * sy.unsqueeze(1)).unsqueeze(-1);
                let dd_dy = gx_s.unsqueeze(-1) * du_dy + gy_s.unsqueeze(-1) * dv_dy;
                let j_sil = dd_dy.unsqueeze(2).matmul(&j_ys).squeeze_dim(2);
                let w_sil = active * self.cfg.silhouette_lm_weight;
                let wjs = (&j_sil * w_sil.unsqueeze(-1)).transpose(1, 2);
                *h_mat = &*h_mat + wjs.bmm(&j_sil);
                *g_vec = &*g_vec + wjs.bmm(&d_s.reshape([self.b, p_s, 1])).squeeze_dim(-1);
            }
        } else if let Some(ref ms) = self.mono_sil {
            let vw2c = self.corr.view_w2c.as_ref().unwrap();
            let vk = self.corr.view_k.as_ref().unwrap();
            let vres = self.corr.view_res.as_ref().unwrap();
            let (ys_p, j_ys) = analytical_lbs_jacobian(
                self.rig,
                cur_jw,
                &ms.v_sub,
                &ms.si_sub,
                &ms.sw_sub,
                global_trans,
                self.include_grot,
            );
            let p_s = ys_p.size()[1];
            let k_bnd = ms.bnd_ndc.size()[1];
            let rc_0 = vw2c.select(1, 0).narrow(1, 0, 3).narrow(2, 0, 3);
            let tc_0 = vw2c.select(1, 0).narrow(1, 0, 3).select(2, 3);
            let kc_0 = vk.select(1, 0);
            let res_0 = vres.select(1, 0);
            let cv = ys_p.matmul(&rc_0.transpose(-1, -2)) + tc_0.unsqueeze(1);
            let in_f_s = cv.select(-1, 2).gt(self.z_thresh);
            let inv_zs = cv.select(-1, 2).clamp_min(self.z_thresh).reciprocal();
            let px = cv.matmul(&kc_0.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) * &inv_zs) / res_0.narrow(1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) * &inv_zs) / res_0.narrow(1, 1, 1) - 1.0;
            let uv_s = Tensor::stack(&[&u_ndc, &v_ndc], -1);
            let grid = uv_s.unsqueeze(2);
            let d_s = ms
                .d_fg
                .select(1, 0)
                .grid_sampler(&grid, 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let gx_s = ms
                .gx_fg
                .select(1, 0)
                .grid_sampler(&grid, 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let gy_s = ms
                .gy_fg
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
            let w_fwd = active_f * self.cfg.mono_silhouette_weight;
            let wjf = (&j_fwd * w_fwd.unsqueeze(-1)).transpose(1, 2);
            *h_mat = &*h_mat + wjf.bmm(&j_fwd);
            *g_vec = &*g_vec + wjf.bmm(&d_s.reshape([self.b, p_s, 1])).squeeze_dim(-1);

            let dist2 = Tensor::cdist(&ms.bnd_ndc, &uv_s, 2.0, None)
                .square()
                .masked_fill(&in_f_s.unsqueeze(1).logical_not(), 1e6);
            let nn_idx = dist2.argmin(-1, false);
            let uv_nn = uv_s.gather(1, &nn_idx.unsqueeze(-1).expand([-1, -1, 2], false), false);
            let r_rev_raw = uv_nn - &ms.bnd_ndc;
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
            let n_bnd = ms
                .bnd_valid
                .to_kind(kind)
                .sum_dim_intlist([-1i64].as_slice(), true, None)
                .clamp_min(1.0);
            let rev_scale = (p_s as f64) / n_bnd;
            let w_rev = ms.bnd_valid.to_kind(kind)
                * e_rev.gt(1e-6).to_kind(kind)
                * self.cfg.mono_silhouette_weight
                * rev_scale
                * h_rev;
            let p_uv = Tensor::stack(&[&du_dy, &dv_dy], 2);
            let j_uv = p_uv.matmul(&j_ys);
            let j_rev = j_uv.gather(
                1,
                &nn_idx
                    .unsqueeze(-1)
                    .unsqueeze(-1)
                    .expand([-1, -1, 2, self.d], false),
                false,
            );
            let wjr = (&j_rev * w_rev.unsqueeze(-1).unsqueeze(-1))
                .reshape([self.b, k_bnd * 2, self.d])
                .transpose(1, 2);
            *h_mat = &*h_mat + wjr.bmm(&j_rev.reshape([self.b, k_bnd * 2, self.d]));
            *g_vec = &*g_vec
                + wjr
                    .bmm(&r_rev.reshape([self.b, k_bnd * 2, 1]))
                    .squeeze_dim(-1);
        }
    }

    fn accumulate_contact_and_bilat_eqs(
        &self,
        cur_jw: &Tensor,
        global_trans: &Tensor,
        h_mat: &mut Tensor,
        g_vec: &mut Tensor,
    ) {
        let kind = Kind::Float;
        if let Some(ref cc) = self.contact {
            let (p_c, j_c) = analytical_lbs_jacobian(
                self.rig,
                cur_jw,
                &cc.c_rest,
                &cc.c_si,
                &cc.c_sw,
                global_trans,
                self.include_grot,
            );
            let k_c = p_c.size()[1];
            if let (true, Some(h0)) = (self.use_ground, cc.c_h0.as_ref()) {
                let below = p_c.select(-1, 2).lt_tensor(&h0.unsqueeze(0));
                if below.any().int64_value(&[]) != 0 {
                    let below_f = below.to_kind(kind);
                    let r_g = (p_c.select(-1, 2) - h0.unsqueeze(0)) * self.inv_scale * &below_f;
                    let j_gz = j_c.select(2, 2) * self.inv_scale;
                    let w_g = &below_f * self.cfg.ground_floor_weight;
                    let wjg = (&j_gz * w_g.unsqueeze(-1)).transpose(1, 2);
                    *h_mat = &*h_mat + wjg.bmm(&j_gz);
                    *g_vec = &*g_vec + wjg.bmm(&r_g.unsqueeze(-1)).squeeze_dim(-1);
                }
            }
            if let (true, Some(pt), Some(pw)) =
                (self.use_plant, self.plant_target, self.plant_weight)
            {
                let rp = (&p_c - pt) * self.inv_scale;
                let j_p = &j_c * self.inv_scale;
                let w_p = pw * self.cfg.foot_plant_weight;
                let wjp = (&j_p * w_p.unsqueeze(-1).unsqueeze(-1))
                    .reshape([self.b, k_c * 3, self.d])
                    .transpose(1, 2);
                *h_mat = &*h_mat + wjp.bmm(&j_p.reshape([self.b, k_c * 3, self.d]));
                *g_vec = &*g_vec + wjp.bmm(&rp.reshape([self.b, k_c * 3, 1])).squeeze_dim(-1);
            }
        }

        if let Some(ref bd) = self.bilat {
            let (p_b, j_b) = analytical_lbs_jacobian(
                self.rig,
                cur_jw,
                &bd.b_rest,
                &bd.b_si,
                &bd.b_sw,
                global_trans,
                self.include_grot,
            );
            let u_lat = bd.pair_lat_axes(cur_jw);
            let v_diff = p_b.narrow(1, 0, bd.k_b) - p_b.narrow(1, bd.k_b, bd.k_b);
            let sep_cur = (&v_diff * &u_lat).sum_dim_intlist([-1i64].as_slice(), false, None);
            let crossed = sep_cur.lt_tensor(&(bd.b_sep.unsqueeze(0) * 0.02));
            if crossed.any().int64_value(&[]) != 0 {
                let cr_f = crossed.to_kind(kind);
                let r_bc = (&sep_cur - bd.b_sep.unsqueeze(0) * 0.02) * self.inv_scale * &cr_f;
                let j_diff = j_b.narrow(1, 0, bd.k_b) - j_b.narrow(1, bd.k_b, bd.k_b);
                let j_bc = (u_lat.unsqueeze(2).matmul(&j_diff).squeeze_dim(2) * self.inv_scale)
                    * bd.b_jmask.unsqueeze(0);
                let w_bc = cr_f * self.cfg.bilateral_noncross_weight;
                let wjbc = (&j_bc * w_bc.unsqueeze(-1)).transpose(1, 2);
                *h_mat = &*h_mat + wjbc.bmm(&j_bc);
                *g_vec = &*g_vec + wjbc.bmm(&r_bc.unsqueeze(-1)).squeeze_dim(-1);
            }
            if let Some(ref tr) = bd.trunk_info {
                if let Some((u_r, u_t)) = bd.trunk_lat_axes(cur_jw) {
                    let dot_tr =
                        (&u_t * u_r.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
                    let twisted = dot_tr.lt(0.60);
                    if twisted.any().int64_value(&[]) != 0 {
                        let k_t = dot_tr.size()[1];
                        let tw_f = twisted.to_kind(kind);
                        let r_tr = (&dot_tr - 0.60) * &tw_f;
                        let j_tr = Tensor::zeros([self.b, k_t, self.d], (kind, self.dev));
                        for (ki, anc_list) in tr.t_between.iter().enumerate() {
                            let u_tk = u_t.select(1, ki as i64);
                            for &a_idx in anc_list {
                                let a_a = cur_jw.select(1, a_idx).narrow(-2, 0, 3).narrow(-1, 0, 3)
                                    / self.rig.rest_scale.select(0, a_idx).view([1, 1, 3]);
                                let u_loc =
                                    Tensor::linalg_solve_ex(&a_a, &u_tk.unsqueeze(-1), true, false)
                                        .0
                                        .squeeze_dim(-1);
                                let du_da = -a_a.bmm(&skew_symmetric(&u_loc));
                                let row = u_r.unsqueeze(1).bmm(&du_da).squeeze_dim(1);
                                let _ = j_tr
                                    .select(1, ki as i64)
                                    .narrow(1, 3 * a_idx, 3)
                                    .copy_(&row);
                            }
                        }
                        let w_tr = tw_f * self.cfg.bilateral_noncross_weight;
                        let wjtr = (&j_tr * w_tr.unsqueeze(-1)).transpose(1, 2);
                        *h_mat = &*h_mat + wjtr.bmm(&j_tr);
                        *g_vec = &*g_vec + wjtr.bmm(&r_tr.unsqueeze(-1)).squeeze_dim(-1);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_reg_priors_and_limits(
        &self,
        joint_rot: &Tensor,
        cur_jw: &Tensor,
        global_trans: &Tensor,
        reg_diag: &Tensor,
        extra_zeros: &Tensor,
        aniso_opt: Option<&AnisoMetrics>,
        h_mat: &mut Tensor,
        g_vec: &mut Tensor,
    ) {
        let kind = Kind::Float;
        let theta = so3_log(joint_rot);
        let mut g_j_add = if let Some(am) = aniso_opt {
            am.reg
                .matmul(&theta.unsqueeze(-1))
                .squeeze_dim(-1)
                .reshape([self.b, 3 * self.j])
        } else {
            reg_diag * theta.reshape([self.b, 3 * self.j])
        };
        if self.cfg.joint_limit_weight > 0.0 && self.cfg.max_joint_angle_rad > 0.0 {
            let ang_j = theta
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let over = ang_j
                .gt(self.cfg.max_joint_angle_rad)
                .logical_and(&self.nonroot_mask.unsqueeze(0));
            if over.any().int64_value(&[]) != 0 {
                let over_f = over.to_kind(kind);
                let u_dir = &theta / ang_j.unsqueeze(-1);
                let ex = (&ang_j - self.cfg.max_joint_angle_rad) * &over_f;
                let w_lim = over_f * self.cfg.joint_limit_weight;
                g_j_add = g_j_add
                    + (&w_lim.unsqueeze(-1) * ex.unsqueeze(-1) * &u_dir)
                        .reshape([self.b, 3 * self.j]);
                let h_blk =
                    w_lim.unsqueeze(-1).unsqueeze(-1) * (u_dir.unsqueeze(-1) * u_dir.unsqueeze(-2));
                let h_lim = Tensor::zeros([self.b, self.d, self.d], (kind, self.dev));
                for r_i in 0..3i64 {
                    for c_i in 0..3i64 {
                        let diag_rc = h_blk.select(-2, r_i).select(-1, c_i);
                        let j_idx = Tensor::arange(self.j, (Kind::Int64, self.dev)) * 3;
                        let r_idx = (&j_idx + r_i).unsqueeze(0).expand([self.b, self.j], false);
                        let c_idx = (&j_idx + c_i).unsqueeze(0).expand([self.b, self.j], false);
                        let flat_b = Tensor::arange(self.b, (Kind::Int64, self.dev))
                            .unsqueeze(1)
                            .expand([self.b, self.j], false);
                        let lin = ((flat_b * self.d + r_idx) * self.d + c_idx).reshape([-1]);
                        let _ = h_lim.reshape([-1]).index_put_(
                            &[Some(lin)],
                            &diag_rc.reshape([-1]),
                            true,
                        );
                    }
                }
                *h_mat = &*h_mat + h_lim;
            }
        }
        if let Some(prev_r) = self.temporal_prev_rot {
            if self.cfg.temporal_weight > 0.0 {
                let d_temp = so3_log(&prev_r.transpose(-1, -2).matmul(joint_rot));
                if let Some(t_mat) = aniso_opt.and_then(|am| am.temp.as_ref()) {
                    g_j_add = g_j_add
                        + t_mat
                            .matmul(&d_temp.unsqueeze(-1))
                            .squeeze_dim(-1)
                            .reshape([self.b, 3 * self.j]);
                } else {
                    g_j_add =
                        g_j_add + self.cfg.temporal_weight * d_temp.reshape([self.b, 3 * self.j]);
                }
            }
        }
        if let (Some(pr), Some(wpr)) = (self.prior_rot_f.as_ref(), self.w_prior_rot.as_ref()) {
            let d_pr = so3_log(&pr.transpose(-1, -2).matmul(joint_rot));
            if let Some(p_mat) = aniso_opt.and_then(|am| am.prior.as_ref()) {
                g_j_add = g_j_add
                    + p_mat
                        .matmul(&d_pr.unsqueeze(-1))
                        .squeeze_dim(-1)
                        .reshape([self.b, 3 * self.j]);
            } else {
                let wpr3 = wpr
                    .unsqueeze(-1)
                    .expand([self.b, self.j, 3], false)
                    .reshape([self.b, 3 * self.j]);
                g_j_add = g_j_add + wpr3 * d_pr.reshape([self.b, 3 * self.j]);
            }
        }
        *g_vec = &*g_vec + Tensor::cat(&[&g_j_add, extra_zeros], -1);

        if let (Some(pp), Some(ppc)) = (self.prior_pos_f.as_ref(), self.prior_pos.as_ref()) {
            let (p_j_all, j_j_all) = analytical_lbs_jacobian(
                self.rig,
                cur_jw,
                &ppc.j_rest_all,
                &ppc.j_si_all,
                &ppc.j_sw_all,
                global_trans,
                self.include_grot,
            );
            let p_j_rel = &p_j_all - p_j_all.narrow(1, ppc.r_pidx, 1);
            let r_jp = (p_j_rel - pp) * self.inv_scale;
            let j_jp = (&j_j_all - j_j_all.narrow(1, ppc.r_pidx, 1)) * self.inv_scale;
            let wjjp = (&j_jp * ppc.w_pp.unsqueeze(-1).unsqueeze(-1))
                .reshape([self.b, self.j * 3, self.d])
                .transpose(1, 2);
            *h_mat = &*h_mat + wjjp.bmm(&j_jp.reshape([self.b, self.j * 3, self.d]));
            *g_vec = &*g_vec
                + wjjp
                    .bmm(&r_jp.reshape([self.b, self.j * 3, 1]))
                    .squeeze_dim(-1);
        }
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
    let b = corr.rest_points.size()[0];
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

    let ctx = LmContext::build(
        rig,
        corr,
        cfg,
        &joint_rot,
        &global_rot,
        &global_trans,
        include_grot,
        temporal_prev_rot,
        contact_indices,
        contact_rest_z,
        plant_target,
        plant_weight,
        prior_joint_rot,
        prior_rot_conf,
        prior_joint_pos_rel,
        prior_pos_conf,
    );

    let mut lam = Tensor::full([ctx.b], cfg.lm_damping_init, (kind, dev));
    let eye_d = Tensor::eye(ctx.d, (kind, dev)).unsqueeze(0);
    let mut aniso_opt = if ctx.use_mono_aniso {
        Some(init_aniso_metrics(
            &eye3,
            ctx.b,
            ctx.j,
            &ctx.reg_j,
            temporal_prev_rot.is_some(),
            ctx.w_prior_rot.as_ref(),
            cfg,
        ))
    } else {
        None
    };

    let init_mult = if cfg.coarse_huber_mult > 1.0 && cfg.lm_iters >= 2 {
        cfg.coarse_huber_mult
    } else {
        1.0
    };
    let mut cur = ctx.eval_cost(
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

    let reg_diag = ctx
        .reg_j
        .unsqueeze(-1)
        .expand([ctx.b, ctx.j, 3], false)
        .reshape([ctx.b, 3 * ctx.j]);
    let extra_zeros = Tensor::zeros([ctx.b, ctx.d - 3 * ctx.j], (kind, dev));
    let mut base_diag_j = reg_diag.shallow_clone();
    if temporal_prev_rot.is_some() && cfg.temporal_weight > 0.0 {
        base_diag_j = base_diag_j + cfg.temporal_weight;
    }
    if let Some(ref wpr) = ctx.w_prior_rot {
        base_diag_j = base_diag_j
            + wpr
                .unsqueeze(-1)
                .expand([ctx.b, ctx.j, 3], false)
                .reshape([ctx.b, 3 * ctx.j]);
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
            cur = ctx.eval_cost(
                &joint_rot,
                &global_rot,
                &global_trans,
                h2_d,
                h3_d,
                aniso_opt.as_ref(),
            )?;
        }

        let (y, j_y) = analytical_lbs_jacobian(
            rig,
            &cur.jw,
            &corr.rest_points,
            &corr.skin_indices,
            &corr.skin_weights,
            &global_trans,
            include_grot,
        );
        let w3 = cur.ws.select(-1, 0);
        let w2 = cur.ws.select(-1, 1);

        let (mut h_mat, mut g_vec) = if let (true, Some(mz)) =
            (ctx.use_mono_centered, cur.mono_z.as_ref())
        {
            let jz = r2_row.unsqueeze(2).matmul(&j_y).squeeze_dim(2) * ctx.inv_scale;
            let w_rel_sum = mz
                .w_rel
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .clamp_min(1e-6);
            let jz_bar =
                (mz.w_rel.unsqueeze(-1) * &jz).sum_dim_intlist([1i64].as_slice(), false, None)
                    / &w_rel_sum;
            let jz_rel = &jz - jz_bar.unsqueeze(1);
            let wjz = (&jz_rel * mz.w_rel.unsqueeze(-1)).transpose(1, 2);
            let mut hm = wjz.bmm(&jz_rel);
            let mut gv = wjz.bmm(&mz.rz_rel.unsqueeze(-1)).squeeze_dim(-1);
            if cfg.mono_global_depth_weight > 0.0 || ctx.tele_w_lm.is_some() {
                hm = hm
                    + mz.w_glob.view([ctx.b, 1, 1]) * (jz_bar.unsqueeze(-1) * jz_bar.unsqueeze(-2));
                gv = gv + (&mz.w_glob * mz.dz_bar.select(-1, 0)).unsqueeze(-1) * &jz_bar;
            }
            (hm, gv)
        } else {
            let j3 = &j_y * ctx.inv_scale;
            let wj3_f = (&j3 * w3.unsqueeze(-1).unsqueeze(-1))
                .reshape([ctx.b, ctx.m * 3, ctx.d])
                .transpose(1, 2);
            let hm = wj3_f.bmm(&j3.reshape([ctx.b, ctx.m * 3, ctx.d]));
            let gv = wj3_f
                .bmm(&cur.r3.reshape([ctx.b, ctx.m * 3, 1]))
                .squeeze_dim(-1);
            (hm, gv)
        };

        let p_cam = corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &corr.cam_t;
        let p2 = if let Some(ref rss) = ctx.ray_sp_s_lm {
            Tensor::stack(
                &[
                    &r0 - corr.ray_uv.narrow(-1, 0, 1) * &r2_row,
                    &r1 - corr.ray_uv.narrow(-1, 1, 1) * &r2_row,
                ],
                2,
            ) * rss.unsqueeze(-1)
        } else {
            let inv_z = p_cam.select(-1, 2).clamp_min(ctx.z_thresh).reciprocal();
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
            .reshape([ctx.b, ctx.m * 2, ctx.d])
            .transpose(1, 2);
        let h2_mat = wj2_f.bmm(&j2.reshape([ctx.b, ctx.m * 2, ctx.d]));
        if ctx.use_mono_aniso && (it == 0 || (it == half_iters && half_iters > 0)) {
            aniso_opt = Some(build_aniso_from_h2(
                &h2_mat,
                ctx.b,
                ctx.j,
                &ctx.nonroot_f,
                &ctx.reg_j,
                temporal_prev_rot.is_some(),
                ctx.w_prior_rot.as_ref(),
                cfg,
            ));
            cur = ctx.eval_cost(
                &joint_rot,
                &global_rot,
                &global_trans,
                h2_d,
                h3_d,
                aniso_opt.as_ref(),
            )?;
        }
        let h_reg_cur = if let Some(ref am) = aniso_opt {
            let mut tot_blk = am.reg.shallow_clone();
            if let Some(ref tm) = am.temp {
                tot_blk = tot_blk + tm;
            }
            if let Some(ref pm) = am.prior {
                tot_blk = tot_blk + pm;
            }
            embed_blk_diag(&tot_blk, ctx.b, ctx.j, ctx.d, dev)
        } else {
            h_reg_mat.shallow_clone()
        };
        h_mat = h_mat + h2_mat + h_reg_cur;
        g_vec = g_vec
            + wj2_f
                .bmm(&cur.r2.reshape([ctx.b, ctx.m * 2, 1]))
                .squeeze_dim(-1);

        ctx.accumulate_silhouette_eqs(&cur.jw, &global_trans, &mut h_mat, &mut g_vec);
        ctx.accumulate_contact_and_bilat_eqs(&cur.jw, &global_trans, &mut h_mat, &mut g_vec);
        ctx.accumulate_reg_priors_and_limits(
            &joint_rot,
            &cur.jw,
            &global_trans,
            &reg_diag,
            &extra_zeros,
            aniso_opt.as_ref(),
            &mut h_mat,
            &mut g_vec,
        );

        let diag_h = h_mat.diagonal(0, -2, -1).clamp_min(1e-3);
        let h_damped = &h_mat
            + lam.unsqueeze(-1).unsqueeze(-1) * (diag_h.diag_embed(0, -2, -1) + 1e-3 * &eye_d);
        let delta = Tensor::linalg_solve_ex(&h_damped, &(-&g_vec).unsqueeze(-1), true, false)
            .0
            .squeeze_dim(-1)
            .nan_to_num(0.0, 0.0, 0.0);

        let d_j_raw = delta.narrow(1, 0, 3 * ctx.j).reshape([ctx.b, ctx.j, 3]);
        let d_j_norm = d_j_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-8);
        let d_j = &d_j_raw * (d_j_norm.reciprocal() * cfg.max_step_rad).clamp_max(1.0);
        let cand_j_rot = joint_rot.matmul(&rodrigues_exp(&d_j));

        let (cand_g_rot, cand_g_t) = if include_grot {
            let d_g_raw = delta.narrow(1, 3 * ctx.j, 3);
            let d_g_norm = d_g_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-8);
            let d_g = &d_g_raw * (d_g_norm.reciprocal() * cfg.max_step_rad).clamp_max(1.0);
            (
                rodrigues_exp(&d_g).matmul(&global_rot),
                &global_trans + delta.narrow(1, 3 * ctx.j + 3, 3),
            )
        } else {
            (
                global_rot.shallow_clone(),
                &global_trans + delta.narrow(1, 3 * ctx.j, 3),
            )
        };

        let cand = ctx.eval_cost(
            &cand_j_rot,
            &cand_g_rot,
            &cand_g_t,
            h2_d,
            h3_d,
            aniso_opt.as_ref(),
        )?;
        let accept = cand.cost.lt_tensor(&cur.cost);
        let acc1 = accept.unsqueeze(-1);
        let acc2 = acc1.unsqueeze(-1);
        let acc3 = acc2.unsqueeze(-1);

        joint_rot = cand_j_rot.where_self(&acc3, &joint_rot);
        global_rot = cand_g_rot.where_self(&acc2, &global_rot);
        global_trans = cand_g_t.where_self(&acc1, &global_trans);
        cur.cost = cand.cost.where_self(&accept, &cur.cost);
        cur.jw = cand.jw.where_self(&acc3, &cur.jw);
        cur.r3 = cand.r3.where_self(&acc2, &cur.r3);
        cur.r2 = cand.r2.where_self(&acc2, &cur.r2);
        cur.ws = cand.ws.where_self(&acc2, &cur.ws);
        if let (Some(cmz), Some(omz)) = (cand.mono_z, cur.mono_z.as_ref()) {
            cur.mono_z = Some(MonoZState {
                rz_rel: cmz.rz_rel.where_self(&acc1, &omz.rz_rel),
                w_rel: cmz.w_rel.where_self(&acc1, &omz.w_rel),
                dz_bar: cmz.dz_bar.where_self(&acc1, &omz.dz_bar),
                w_glob: cmz.w_glob.where_self(&accept, &omz.w_glob),
            });
        }
        lam = (&lam * 0.5)
            .clamp_min(cfg.lm_damping_min)
            .where_self(&accept, &(&lam * 4.0).clamp_max(cfg.lm_damping_max));
    }

    Ok((joint_rot, global_rot, global_trans))
}
