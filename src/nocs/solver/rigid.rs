//! Rigid root initialization: IRLS Kabsch SVD, ray triangulation, multi-hypothesis yaw check, and 6-DOF PnP/LM.

use super::super::geometry::{PreparedNocsRig, rodrigues_exp, skew_symmetric};
use super::{
    config::{Correspondences, SolverConfig},
    correspondences::{
        is_mono_centered, is_mono_ray_space, is_mono_view, mono_centered_depth_eval,
        mono_telephoto_depth_weight, ray_space_scale,
    },
};
use tch::{Kind, Tensor};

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
        let z_tgt = (corr
            .cam_r
            .matmul(&corr.target_3d.unsqueeze(-1))
            .squeeze_dim(-1)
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
    let c2 = (&corr.weight_2d * cfg.weight_2d * (h2 + behind)).sum_dim_intlist(
        [-1i64].as_slice(),
        false,
        None,
    );

    let mut score = c2 + c3;
    if let Some(rg) = rig {
        if cfg.silhouette_hyp_weight > 0.0 {
            score = score + cfg.silhouette_hyp_weight * silhouette_miss_penalty(rg, corr, r, t);
        }
    }
    score
}

struct RigidEval {
    cost: Tensor,
    y: Tensor,
    p_cam: Tensor,
    r3: Tensor,
    r2: Tensor,
    ws: Tensor,
    dz_bar: Option<Tensor>,
    w_glob: Option<Tensor>,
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

    let eval_rigid = |rc: &Tensor, tc: &Tensor| -> RigidEval {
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
            let h3 = Tensor::ones_like(&e3).where_self(
                &e3.le(cfg.huber_3d_delta),
                &(e3.reciprocal() * cfg.huber_3d_delta),
            );
            let w3v = &corr.weight_3d * cfg.weight_3d * h3;
            let c3v = 0.5
                * (&w3v
                    * r3v
                        .square()
                        .sum_dim_intlist([-1i64].as_slice(), false, None))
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
        let h2 = Tensor::ones_like(&e2).where_self(
            &e2.le(cfg.huber_2d_delta),
            &(e2.reciprocal() * cfg.huber_2d_delta),
        );
        let w2 = &corr.weight_2d * cfg.weight_2d * h2 * &in_front;
        let cost: Tensor = c3
            + 0.5
                * (&w2 * r2.square().sum_dim_intlist([-1i64].as_slice(), false, None))
                    .sum_dim_intlist([-1i64].as_slice(), false, None)
            + (&corr.weight_2d * cfg.weight_2d * (-&in_front + 1.0)).sum_dim_intlist(
                [-1i64].as_slice(),
                false,
                None,
            );
        RigidEval {
            cost,
            y,
            p_cam,
            r3,
            r2,
            ws: Tensor::stack(&[&w3, &w2], -1),
            dz_bar,
            w_glob,
        }
    };

    let mut cur = eval_rigid(&r, &t);
    let r0 = corr.cam_r.select(2, 0);
    let r1 = corr.cam_r.select(2, 1);
    let r2_row = corr.cam_r.select(2, 2);
    let n_iters = if mono_centered && cfg.rigid_lm_iters > 0 {
        cfg.rigid_lm_iters.max(12)
    } else {
        cfg.rigid_lm_iters
    };

    for _ in 0..n_iters {
        let j_y = Tensor::cat(
            &[
                -skew_symmetric(&(&cur.y - t.unsqueeze(1))),
                eye3.shallow_clone(),
            ],
            -1,
        );
        let w3 = cur.ws.select(-1, 0);
        let w2 = cur.ws.select(-1, 1);

        let (mut h_mat, mut g_vec) = if mono_centered && z_tgt_cam.is_some() && cfg.weight_3d > 0.0
        {
            let jz = r2_row.unsqueeze(2).matmul(&j_y).squeeze_dim(2) * inv_scale;
            let w3_s = w3
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .clamp_min(1e-6);
            let jz_bar = (w3.unsqueeze(-1) * &jz).sum_dim_intlist([1i64].as_slice(), true, None)
                / w3_s.unsqueeze(-1);
            let jz_rel = &jz - &jz_bar;
            let wjz = (&jz_rel * w3.unsqueeze(-1)).transpose(1, 2);
            let mut hm = wjz.bmm(&jz_rel);
            let mut gv = wjz.bmm(&cur.r3.select(-1, 0).unsqueeze(-1)).squeeze_dim(-1);
            if let (Some(wg), Some(dzb), true) = (
                cur.w_glob.as_ref(),
                cur.dz_bar.as_ref(),
                cfg.mono_global_depth_weight > 0.0 || tele_w.is_some(),
            ) {
                let jb = jz_bar.select(1, 0);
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
            let gv = wj3.bmm(&cur.r3.reshape([b, m * 3, 1])).squeeze_dim(-1);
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
            let inv_z = cur.p_cam.select(-1, 2).clamp_min(z_thresh).reciprocal();
            let ux = cur.p_cam.select(-1, 0) * &inv_z;
            let uy = cur.p_cam.select(-1, 1) * &inv_z;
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
        g_vec = g_vec + wj2.bmm(&cur.r2.reshape([b, m * 2, 1])).squeeze_dim(-1);

        let diag_h = h_mat.diagonal(0, -2, -1).clamp_min(1e-3);
        let h_damped = &h_mat
            + lam.unsqueeze(-1).unsqueeze(-1) * (diag_h.diag_embed(0, -2, -1) + 1e-3 * &eye6);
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

        let cand = eval_rigid(&cand_r, &cand_t);
        let accept = cand.cost.lt_tensor(&cur.cost);
        let acc1 = accept.unsqueeze(-1);
        let acc2 = acc1.unsqueeze(-1);
        r = cand_r.where_self(&acc2, &r);
        t = cand_t.where_self(&acc1, &t);
        cur.cost = cand.cost.where_self(&accept, &cur.cost);
        cur.y = cand.y.where_self(&acc2, &cur.y);
        cur.p_cam = cand.p_cam.where_self(&acc2, &cur.p_cam);
        cur.r3 = cand.r3.where_self(&acc2, &cur.r3);
        cur.r2 = cand.r2.where_self(&acc2, &cur.r2);
        cur.ws = cand.ws.where_self(&acc2, &cur.ws);
        if let (Some(cd), Some(od)) = (cand.dz_bar, cur.dz_bar.as_ref()) {
            cur.dz_bar = Some(cd.where_self(&acc1, od));
        }
        if let (Some(cw), Some(ow)) = (cand.w_glob, cur.w_glob.as_ref()) {
            cur.w_glob = Some(cw.where_self(&accept, ow));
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
    if is_mono_view(corr) {
        let d_bar_raw = (w.unsqueeze(-1) * &d_w).sum_dim_intlist([1i64].as_slice(), false, None);
        let d_bar = &d_bar_raw
            / d_bar_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-6);
        let cos_d = (&d_w * d_bar.unsqueeze(1)).sum_dim_intlist([-1i64].as_slice(), false, None);
        let sin2_mean = (w * (-(cos_d.square()) + 1.0).clamp_min(0.0)).sum_dim_intlist(
            [-1i64].as_slice(),
            false,
            None,
        ) / w_sum.select(-1, 0);
        let axial_scale =
            ((sin2_mean.clamp_min(1e-7).reciprocal() * 0.004 - 1.0).relu()).clamp_max(50.0) * 0.5;
        if axial_scale.max().double_value(&[]) > 0.0 {
            let d_outer = d_bar.unsqueeze(-1) * d_bar.unsqueeze(-2);
            let axial_reg = (&w_sum * axial_scale.unsqueeze(-1)).unsqueeze(-1) * &d_outer;
            rhs_prior = rhs_prior + axial_reg.matmul(&t_fallback.unsqueeze(-1)).squeeze_dim(-1);
            reg = reg + axial_reg;
        }
    }
    let a =
        (w.unsqueeze(-1).unsqueeze(-1) * &p_mat).sum_dim_intlist([1i64].as_slice(), false, None)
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
        let huber = Tensor::ones_like(&err).where_self(&err.le(delta), &(err.reciprocal() * delta));
        let (rn, tn) = weighted_kabsch(
            &corr.rest_points,
            &corr.target_3d,
            &(&corr.weight_3d * huber),
        );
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
        let src_c = (&corr.rest_points * corr.weight_2d.unsqueeze(-1)).sum_dim_intlist(
            [1i64].as_slice(),
            false,
            None,
        ) / corr
            .weight_2d
            .sum_dim_intlist([1i64].as_slice(), true, None)
            .clamp_min(1e-6);
        let dst_c = r.matmul(&src_c.unsqueeze(-1)).squeeze_dim(-1) + &t;
        let mut best_r = r.shallow_clone();
        let mut best_t = t.shallow_clone();
        let mut best_score = score_rigid_2d_3d(corr, &r, &t, mesh_scale, cfg, rig);

        const FLIPS_DATA: [[f32; 9]; 9] = [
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
        for f_arr in &FLIPS_DATA {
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

pub(super) fn fold_global_into_single_root(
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
        return (
            joint_rot,
            r_global.shallow_clone(),
            t_global.shallow_clone(),
        );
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
        return (
            joint_rot,
            r_global.shallow_clone(),
            t_global.shallow_clone(),
        );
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
