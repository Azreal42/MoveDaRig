//! Precomputed caches and cost-evaluation terms for the batched GPU `so(3)` LM solver.

use super::super::geometry::{PreparedNocsRig, fk_from_matrices, lbs_deform_points, so3_log};
use super::{
    aniso::AnisoMetrics,
    config::{Correspondences, SolverConfig},
    constraints::{BilatData, compute_fg_dist_field, extract_fg_boundary_ndc},
    correspondences::{
        is_mono_centered, is_mono_ray_space, is_mono_view, mono_centered_depth_eval,
        mono_telephoto_depth_weight, ray_space_scale,
    },
};
use tch::{Device, Kind, Tensor};

pub(super) struct MonoZState {
    pub(super) rz_rel: Tensor,
    pub(super) w_rel: Tensor,
    pub(super) dz_bar: Tensor,
    pub(super) w_glob: Tensor,
}

pub(super) struct PriorPosCache {
    pub(super) w_pp: Tensor,
    pub(super) j_rest_all: Tensor,
    pub(super) j_si_all: Tensor,
    pub(super) j_sw_all: Tensor,
    pub(super) r_pidx: i64,
}

pub(super) struct StereoSilhouetteCache {
    pub(super) d_fg: Tensor,
    pub(super) gx_fg: Tensor,
    pub(super) gy_fg: Tensor,
    pub(super) v_sub: Tensor,
    pub(super) si_sub: Tensor,
    pub(super) sw_sub: Tensor,
}

pub(super) struct MonoSilhouetteCache {
    pub(super) d_fg: Tensor,
    pub(super) gx_fg: Tensor,
    pub(super) gy_fg: Tensor,
    pub(super) bnd_ndc: Tensor,
    pub(super) bnd_valid: Tensor,
    pub(super) v_sub: Tensor,
    pub(super) si_sub: Tensor,
    pub(super) sw_sub: Tensor,
}

pub(super) struct ContactCache {
    pub(super) c_rest: Tensor,
    pub(super) c_si: Tensor,
    pub(super) c_sw: Tensor,
    pub(super) c_h0: Option<Tensor>,
}

pub(super) struct LmEval {
    pub(super) cost: Tensor,
    pub(super) jw: Tensor,
    pub(super) r3: Tensor,
    pub(super) r2: Tensor,
    pub(super) ws: Tensor,
    pub(super) mono_z: Option<MonoZState>,
}

pub(super) struct LmContext<'a> {
    pub(super) rig: &'a PreparedNocsRig,
    pub(super) corr: &'a Correspondences,
    pub(super) cfg: SolverConfig,
    pub(super) temporal_prev_rot: Option<&'a Tensor>,
    pub(super) plant_target: Option<&'a Tensor>,
    pub(super) plant_weight: Option<&'a Tensor>,
    pub(super) b: i64,
    pub(super) m: i64,
    pub(super) j: i64,
    pub(super) d: i64,
    pub(super) dev: Device,
    pub(super) include_grot: bool,
    pub(super) inv_scale: f64,
    pub(super) z_thresh: f64,
    pub(super) nonroot_mask: Tensor,
    pub(super) nonroot_f: Tensor,
    pub(super) reg_j: Tensor,
    pub(super) prior_rot_f: Option<Tensor>,
    pub(super) w_prior_rot: Option<Tensor>,
    pub(super) prior_pos_f: Option<Tensor>,
    pub(super) prior_pos: Option<PriorPosCache>,
    pub(super) use_mono_aniso: bool,
    pub(super) use_mono_centered: bool,
    pub(super) tele_w_lm: Option<Tensor>,
    pub(super) ray_sp_s_lm: Option<Tensor>,
    pub(super) z_target_cam: Option<Tensor>,
    pub(super) stereo_sil: Option<StereoSilhouetteCache>,
    pub(super) mono_sil: Option<MonoSilhouetteCache>,
    pub(super) use_ground: bool,
    pub(super) use_plant: bool,
    pub(super) contact: Option<ContactCache>,
    pub(super) bilat: Option<BilatData>,
    pub(super) ch_gate: Option<Tensor>,
}

impl<'a> LmContext<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        rig: &'a PreparedNocsRig,
        corr: &'a Correspondences,
        cfg: SolverConfig,
        joint_rot: &Tensor,
        global_rot: &Tensor,
        global_trans: &Tensor,
        include_grot: bool,
        temporal_prev_rot: Option<&'a Tensor>,
        contact_indices: Option<&'a Tensor>,
        contact_rest_z: Option<&'a Tensor>,
        plant_target: Option<&'a Tensor>,
        plant_weight: Option<&'a Tensor>,
        prior_joint_rot: Option<&'a Tensor>,
        prior_rot_conf: Option<&'a Tensor>,
        prior_joint_pos_rel: Option<&'a Tensor>,
        prior_pos_conf: Option<&'a Tensor>,
    ) -> Self {
        let rs = corr.rest_points.size();
        let (b, m) = (rs[0], rs[1]);
        let j = rig.joint_nodes.size()[0];
        let dev = corr.rest_points.device();
        let kind = Kind::Float;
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
        let mut reg_j =
            reg_val.where_self(&nonroot_mask.unsqueeze(0), &Tensor::zeros_like(&reg_val));

        let prior_rot_f = prior_joint_rot.map(|t| t.to_device(dev).to_kind(kind));
        let w_prior_rot =
            if let (Some(_), true) = (prior_rot_f.as_ref(), cfg.joint_prior_rot_weight > 0.0) {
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
        let prior_pos =
            if let (Some(_), true) = (prior_pos_f.as_ref(), cfg.joint_prior_pos_weight > 0.0) {
                let conf_p = match prior_pos_conf {
                    Some(c) => c.to_device(dev).to_kind(kind).clamp(0.0, 1.0),
                    None => Tensor::ones([b, j], (kind, dev)),
                };
                let occ_boost_p = -&obs_ratio * 0.75 + 1.0;
                let w_pp = (&conf_p * &occ_boost_p * cfg.joint_prior_pos_weight)
                    .where_self(&nonroot_mask.unsqueeze(0), &Tensor::zeros_like(&conf_p));
                let j_rest_all = rig
                    .rest_joints
                    .unsqueeze(0)
                    .expand([b, j, 3], false)
                    .contiguous();
                let j_si_all = Tensor::arange(j, (Kind::Int64, dev))
                    .view([1, j, 1])
                    .expand([b, j, 1], false)
                    .contiguous();
                let j_sw_all = Tensor::ones([b, j, 1], (kind, dev));
                let r_pidx = rig.root_joints.first().copied().unwrap_or(0) as i64;
                Some(PriorPosCache {
                    w_pp,
                    j_rest_all,
                    j_si_all,
                    j_sw_all,
                    r_pidx,
                })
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
                (corr
                    .cam_r
                    .matmul(&corr.target_3d.unsqueeze(-1))
                    .squeeze_dim(-1)
                    + &corr.cam_t)
                    .select(-1, 2),
            )
        } else {
            None
        };

        let (stereo_sil, mono_sil) = build_silhouette_caches(rig, corr, cfg, b, j, dev);

        let use_ground = cfg.ground_floor_weight > 0.0
            && contact_indices.is_some_and(|ci| ci.numel() > 0)
            && contact_rest_z.is_some();
        let use_plant = cfg.foot_plant_weight > 0.0
            && contact_indices.is_some_and(|ci| ci.numel() > 0)
            && plant_target.is_some()
            && plant_weight.is_some();
        let contact = if use_ground || use_plant {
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
            let c_h0 =
                contact_rest_z.map(|cz| cz.to_device(dev).to_kind(kind) - 0.015 * rig.mesh_scale);
            Some(ContactCache {
                c_rest,
                c_si,
                c_sw,
                c_h0,
            })
        } else {
            None
        };

        let bilat = if cfg.bilateral_noncross_weight > 0.0 {
            BilatData::build(rig, corr, b, j, d, inv_scale, dev)
        } else {
            None
        };
        let ch_gate = bilat.as_ref().map(|bd| {
            let (_, init_jw) =
                fk_from_matrices(rig, joint_rot, Some(global_rot), Some(global_trans));
            bd.chirality_gate(&init_jw, corr, rig.mesh_scale)
        });

        Self {
            rig,
            corr,
            cfg,
            temporal_prev_rot,
            plant_target,
            plant_weight,
            b,
            m,
            j,
            d,
            dev,
            include_grot,
            inv_scale,
            z_thresh,
            nonroot_mask,
            nonroot_f,
            reg_j,
            prior_rot_f,
            w_prior_rot,
            prior_pos_f,
            prior_pos,
            use_mono_aniso,
            use_mono_centered,
            tele_w_lm,
            ray_sp_s_lm,
            z_target_cam,
            stereo_sil,
            mono_sil,
            use_ground,
            use_plant,
            contact,
            bilat,
            ch_gate,
        }
    }

    pub(super) fn eval_cost(
        &self,
        j_rot: &Tensor,
        g_rot: &Tensor,
        g_t: &Tensor,
        h2_delta: f64,
        h3_delta: f64,
        aniso: Option<&AnisoMetrics>,
    ) -> Result<LmEval, String> {
        let (_, jw) = fk_from_matrices(self.rig, j_rot, Some(g_rot), Some(g_t));
        let y = lbs_deform_points(
            &jw,
            &self.rig.inverse_bind,
            &self.corr.rest_points,
            &self.corr.skin_indices,
            &self.corr.skin_weights,
        )?;
        let p_cam = self.corr.cam_r.matmul(&y.unsqueeze(-1)).squeeze_dim(-1) + &self.corr.cam_t;

        let (c3, r3, w3, mono_z) = self.eval_depth_cost(&y, &p_cam, h3_delta);
        let (c2, r2, w2) = self.eval_reproj_cost(&p_cam, h2_delta);
        let c_reg = self.eval_reg_and_prior_cost(j_rot, &jw, aniso);
        let c_sil = self.eval_silhouette_cost(&jw, &c2)?;
        let c_con = self.eval_contact_and_bilat_cost(&jw, &c2)?;

        let ws = Tensor::stack(&[&w3, &w2], -1);
        Ok(LmEval {
            cost: c3 + c2 + c_reg + c_sil + c_con,
            jw,
            r3,
            r2,
            ws,
            mono_z,
        })
    }

    fn eval_depth_cost(
        &self,
        y: &Tensor,
        p_cam: &Tensor,
        h3_delta: f64,
    ) -> (Tensor, Tensor, Tensor, Option<MonoZState>) {
        if let (true, Some(zt)) = (self.use_mono_centered, self.z_target_cam.as_ref()) {
            let mut w3_base = &self.corr.weight_3d * self.cfg.weight_3d;
            if let Some(ref cg) = self.ch_gate {
                w3_base = w3_base * cg;
            }
            let (c3v, rz_rel, w3_rel, dz_bar, w_glob) = mono_centered_depth_eval(
                p_cam,
                zt,
                &w3_base,
                self.inv_scale,
                h3_delta,
                self.cfg.mono_global_depth_weight,
                self.tele_w_lm.as_ref(),
            );
            let r3_dummy = (y - &self.corr.target_3d) * self.inv_scale;
            (
                c3v,
                r3_dummy,
                w3_rel.shallow_clone(),
                Some(MonoZState {
                    rz_rel,
                    w_rel: w3_rel,
                    dz_bar,
                    w_glob,
                }),
            )
        } else {
            let r3v = (y - &self.corr.target_3d) * self.inv_scale;
            let e3 = r3v
                .linalg_norm(2.0, [-1i64].as_slice(), false, None)
                .clamp_min(1e-6);
            let h3 =
                Tensor::ones_like(&e3).where_self(&e3.le(h3_delta), &(e3.reciprocal() * h3_delta));
            let mut w3v = &self.corr.weight_3d * self.cfg.weight_3d * h3;
            if let Some(ref cg) = self.ch_gate {
                w3v = w3v * cg;
            }
            let c3v = 0.5
                * (&w3v
                    * r3v
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None);
            (c3v, r3v, w3v, None)
        }
    }

    fn eval_reproj_cost(&self, p_cam: &Tensor, h2_delta: f64) -> (Tensor, Tensor, Tensor) {
        let kind = Kind::Float;
        let z_c = p_cam.select(-1, 2).clamp_min(self.z_thresh);
        let in_front = p_cam.select(-1, 2).gt(self.z_thresh).to_kind(kind);
        let r2 = if let Some(ref rss) = self.ray_sp_s_lm {
            (p_cam.narrow(-1, 0, 2) - p_cam.narrow(-1, 2, 1) * &self.corr.ray_uv) * rss
        } else {
            let base = p_cam.narrow(-1, 0, 2) / z_c.unsqueeze(-1) - &self.corr.ray_uv;
            match &self.corr.ray_scale {
                Some(rs) => base * rs,
                None => base,
            }
        };
        let e2 = r2
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .clamp_min(1e-6);
        let h2 = Tensor::ones_like(&e2).where_self(&e2.le(h2_delta), &(e2.reciprocal() * h2_delta));
        let mut w2 = &self.corr.weight_2d * self.cfg.weight_2d * h2 * &in_front;
        if let Some(ref cg) = self.ch_gate {
            w2 = w2 * cg;
        }
        let c2 =
            0.5 * (&w2 * r2.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None)
                + (&self.corr.weight_2d * self.cfg.weight_2d * (-&in_front + 1.0)).sum_dim_intlist(
                    [-1i64].as_slice(),
                    false,
                    None,
                );
        (c2, r2, w2)
    }

    fn eval_reg_and_prior_cost(
        &self,
        j_rot: &Tensor,
        jw: &Tensor,
        aniso: Option<&AnisoMetrics>,
    ) -> Tensor {
        let theta = so3_log(j_rot);
        let mut c_reg =
            if let Some(am) = aniso {
                0.5 * (&theta * am.reg.matmul(&theta.unsqueeze(-1)).squeeze_dim(-1))
                    .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
            } else {
                0.5 * (&self.reg_j
                    * theta
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None)
            };
        if self.cfg.joint_limit_weight > 0.0 && self.cfg.max_joint_angle_rad > 0.0 {
            let ang_j = theta.linalg_norm(2.0, [-1i64].as_slice(), false, None);
            let ex_j = (ang_j - self.cfg.max_joint_angle_rad).relu() * self.nonroot_f.unsqueeze(0);
            c_reg = c_reg
                + 0.5
                    * self.cfg.joint_limit_weight
                    * ex_j
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None);
        }
        if let Some(prev_r) = self.temporal_prev_rot {
            if self.cfg.temporal_weight > 0.0 {
                let d_temp = so3_log(&prev_r.transpose(-1, -2).matmul(j_rot));
                c_reg = if let Some(t_mat) = aniso.and_then(|am| am.temp.as_ref()) {
                    c_reg
                        + 0.5
                            * (&d_temp * t_mat.matmul(&d_temp.unsqueeze(-1)).squeeze_dim(-1))
                                .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
                } else {
                    c_reg
                        + 0.5
                            * self.cfg.temporal_weight
                            * d_temp
                                .square()
                                .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
                };
            }
        }
        if let (Some(pr), Some(wpr)) = (self.prior_rot_f.as_ref(), self.w_prior_rot.as_ref()) {
            let d_pr = so3_log(&pr.transpose(-1, -2).matmul(j_rot));
            c_reg = if let Some(p_mat) = aniso.and_then(|am| am.prior.as_ref()) {
                c_reg
                    + 0.5
                        * (&d_pr * p_mat.matmul(&d_pr.unsqueeze(-1)).squeeze_dim(-1))
                            .sum_dim_intlist([-1i64, -2].as_slice(), false, None)
            } else {
                c_reg
                    + 0.5
                        * (wpr
                            * d_pr
                                .square()
                                .sum_dim_intlist([-1i64].as_slice(), false, None))
                        .sum_dim_intlist([-1i64].as_slice(), false, None)
            };
        }
        if let (Some(pp), Some(ppc)) = (self.prior_pos_f.as_ref(), self.prior_pos.as_ref()) {
            let p_j_all = jw.narrow(-2, 0, 3).select(-1, 3);
            let p_j_rel = &p_j_all - p_j_all.narrow(1, ppc.r_pidx, 1);
            let r_jp = (p_j_rel - pp) * self.inv_scale;
            c_reg = c_reg
                + 0.5
                    * (&ppc.w_pp
                        * r_jp
                            .square()
                            .sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None);
        }
        c_reg
    }

    fn eval_silhouette_cost(&self, jw: &Tensor, template: &Tensor) -> Result<Tensor, String> {
        let kind = Kind::Float;
        if let Some(ref sil) = self.stereo_sil {
            let vw2c = self.corr.view_w2c.as_ref().unwrap();
            let vk = self.corr.view_k.as_ref().unwrap();
            let vres = self.corr.view_res.as_ref().unwrap();
            let ds = sil.d_fg.size();
            let (c_v, hf, wf) = (ds[1], ds[3], ds[4]);
            let ys_p = lbs_deform_points(
                jw,
                &self.rig.inverse_bind,
                &sil.v_sub,
                &sil.si_sub,
                &sil.sw_sub,
            )?;
            let p_s = ys_p.size()[1];
            let cv = ys_p
                .unsqueeze(1)
                .matmul(&vw2c.narrow(-2, 0, 3).narrow(-1, 0, 3).transpose(-1, -2))
                + vw2c.narrow(-2, 0, 3).select(-1, 3).unsqueeze(-2);
            let zs = cv.select(-1, 2).clamp_min(self.z_thresh);
            let px = cv.matmul(&vk.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) / &zs) / vres.narrow(-1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) / &zs) / vres.narrow(-1, 1, 1) - 1.0;
            let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1).reshape([self.b * c_v, p_s, 1, 2]);
            let d_s = sil
                .d_fg
                .reshape([self.b * c_v, 1, hf, wf])
                .grid_sampler(&grid, 0, 1, false)
                .reshape([self.b, c_v * p_s]);
            return Ok(0.5
                * self.cfg.silhouette_lm_weight
                * d_s
                    .square()
                    .sum_dim_intlist([-1i64].as_slice(), false, None));
        }
        if let Some(ref ms) = self.mono_sil {
            let vw2c = self.corr.view_w2c.as_ref().unwrap();
            let vk = self.corr.view_k.as_ref().unwrap();
            let vres = self.corr.view_res.as_ref().unwrap();
            let ys_p = lbs_deform_points(
                jw,
                &self.rig.inverse_bind,
                &ms.v_sub,
                &ms.si_sub,
                &ms.sw_sub,
            )?;
            let p_s = ys_p.size()[1];
            let rc_0 = vw2c.select(1, 0).narrow(1, 0, 3).narrow(2, 0, 3);
            let tc_0 = vw2c.select(1, 0).narrow(1, 0, 3).select(2, 3);
            let kc_0 = vk.select(1, 0);
            let res_0 = vres.select(1, 0);
            let cv = ys_p.matmul(&rc_0.transpose(-1, -2)) + tc_0.unsqueeze(1);
            let in_f_s = cv.select(-1, 2).gt(self.z_thresh);
            let zs = cv.select(-1, 2).clamp_min(self.z_thresh);
            let px = cv.matmul(&kc_0.transpose(-1, -2));
            let u_ndc = 2.0 * (px.select(-1, 0) / &zs) / res_0.narrow(1, 0, 1) - 1.0;
            let v_ndc = 2.0 * (px.select(-1, 1) / &zs) / res_0.narrow(1, 1, 1) - 1.0;
            let uv_s = Tensor::stack(&[&u_ndc, &v_ndc], -1);
            let d_s_raw = ms
                .d_fg
                .select(1, 0)
                .grid_sampler(&uv_s.unsqueeze(2), 0, 1, false)
                .select(1, 0)
                .select(2, 0);
            let d_s = d_s_raw.where_self(&in_f_s, &Tensor::zeros_like(&d_s_raw));
            let c_fwd = 0.5
                * self.cfg.mono_silhouette_weight
                * d_s
                    .square()
                    .sum_dim_intlist([-1i64].as_slice(), false, None);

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
            let c_rev = 0.5
                * (w_rev
                    * r_rev
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None))
                .sum_dim_intlist([-1i64].as_slice(), false, None);
            return Ok(c_fwd + c_rev);
        }
        Ok(Tensor::zeros_like(template))
    }

    fn eval_contact_and_bilat_cost(
        &self,
        jw: &Tensor,
        template: &Tensor,
    ) -> Result<Tensor, String> {
        let mut c_con = Tensor::zeros_like(template);
        if let Some(ref cc) = self.contact {
            let p_c =
                lbs_deform_points(jw, &self.rig.inverse_bind, &cc.c_rest, &cc.c_si, &cc.c_sw)?;
            if let (true, Some(h0)) = (self.use_ground, cc.c_h0.as_ref()) {
                let pen = (h0.unsqueeze(0) - p_c.select(-1, 2)).relu() * self.inv_scale;
                c_con = c_con
                    + 0.5
                        * self.cfg.ground_floor_weight
                        * pen
                            .square()
                            .sum_dim_intlist([-1i64].as_slice(), false, None);
            }
            if let (true, Some(pt), Some(pw)) =
                (self.use_plant, self.plant_target, self.plant_weight)
            {
                let rp = (&p_c - pt) * self.inv_scale;
                c_con = c_con
                    + 0.5
                        * self.cfg.foot_plant_weight
                        * (pw * rp.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                            .sum_dim_intlist([-1i64].as_slice(), false, None);
            }
        }
        if let Some(ref bd) = self.bilat {
            let p_b =
                lbs_deform_points(jw, &self.rig.inverse_bind, &bd.b_rest, &bd.b_si, &bd.b_sw)?;
            let u_lat = bd.pair_lat_axes(jw);
            let sep_cur = ((p_b.narrow(1, 0, bd.k_b) - p_b.narrow(1, bd.k_b, bd.k_b)) * u_lat)
                .sum_dim_intlist([-1i64].as_slice(), false, None);
            let pen_b = (bd.b_sep.unsqueeze(0) * 0.02 - sep_cur).relu() * self.inv_scale;
            c_con = c_con
                + 0.5
                    * self.cfg.bilateral_noncross_weight
                    * pen_b
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None);
            if let Some((u_r, u_t)) = bd.trunk_lat_axes(jw) {
                let dot_tr =
                    (u_t * u_r.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
                let pen_tr = (-dot_tr + 0.60).relu();
                c_con = c_con
                    + 0.5
                        * self.cfg.bilateral_noncross_weight
                        * pen_tr
                            .square()
                            .sum_dim_intlist([-1i64].as_slice(), false, None);
            }
        }
        Ok(c_con)
    }
}

fn build_silhouette_caches(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
    b: i64,
    j: i64,
    dev: Device,
) -> (Option<StereoSilhouetteCache>, Option<MonoSilhouetteCache>) {
    let kind = Kind::Float;
    let (Some(p_fg), Some(_), Some(_), Some(_)) =
        (&corr.pred_fg, &corr.view_w2c, &corr.view_k, &corr.view_res)
    else {
        return (None, None);
    };
    let c_v = p_fg.size()[1];
    if cfg.silhouette_lm_weight > 0.0 && c_v >= 2 {
        let (d_fg, gx_fg, gy_fg) = compute_fg_dist_field(p_fg, 32);
        let v_cnt = rig.vertices.size()[0];
        let step = (v_cnt / 192).max(1);
        let v_sub_m = rig.vertices.slice(0, 0, v_cnt, step).to_kind(kind);
        let si_sub_m = rig.skin_indices.slice(0, 0, v_cnt, step);
        let sw_sub_m = rig.skin_weights.slice(0, 0, v_cnt, step).to_kind(kind);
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
        return (
            Some(StereoSilhouetteCache {
                d_fg,
                gx_fg,
                gy_fg,
                v_sub: v_sub.unsqueeze(0).expand([b, p_s, 3], false).contiguous(),
                si_sub: si_sub
                    .unsqueeze(0)
                    .expand([b, p_s, k_s], false)
                    .contiguous(),
                sw_sub: sw_sub
                    .unsqueeze(0)
                    .expand([b, p_s, k_s], false)
                    .contiguous(),
            }),
            None,
        );
    }
    if cfg.mono_silhouette_weight > 0.0 && c_v == 1 {
        let (d_fg, gx_fg, gy_fg) = compute_fg_dist_field(p_fg, 12);
        let (bnd_ndc, bnd_valid) = extract_fg_boundary_ndc(p_fg, 128);
        let v_cnt = rig.vertices.size()[0];
        let step = (v_cnt / 192).max(1);
        let v_sub = rig.vertices.slice(0, 0, v_cnt, step);
        let si_sub = rig.skin_indices.slice(0, 0, v_cnt, step);
        let sw_sub = rig.skin_weights.slice(0, 0, v_cnt, step);
        let p_s = v_sub.size()[0];
        let k_s = si_sub.size()[1];
        return (
            None,
            Some(MonoSilhouetteCache {
                d_fg,
                gx_fg,
                gy_fg,
                bnd_ndc,
                bnd_valid,
                v_sub: v_sub.unsqueeze(0).expand([b, p_s, 3], false).contiguous(),
                si_sub: si_sub
                    .unsqueeze(0)
                    .expand([b, p_s, k_s], false)
                    .contiguous(),
                sw_sub: sw_sub
                    .unsqueeze(0)
                    .expand([b, p_s, k_s], false)
                    .contiguous(),
            }),
        );
    }
    (None, None)
}
