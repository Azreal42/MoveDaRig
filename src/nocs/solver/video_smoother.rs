//! Temporal video tracking, bidirectional midpoint LM passes, and FP64 RTS / SO(3) manifold smoothing.

use super::super::geometry::{PreparedNocsRig, fk_from_matrices, rodrigues_exp, so3_log};
use super::{
    config::{Correspondences, SolverConfig},
    constraints::{detect_ground_contacts, find_planted_contacts},
    lm::solve_poses_lm_full,
};
use tch::{Kind, Tensor};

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

    let n = t_len as usize;
    let mut xf0 = Vec::with_capacity(n);
    let mut xf1 = Vec::with_capacity(n);
    let mut pf00 = Vec::with_capacity(n);
    let mut pf01 = Vec::with_capacity(n);
    let mut pf11 = Vec::with_capacity(n);
    let mut xp0 = Vec::with_capacity(n);
    let mut xp1 = Vec::with_capacity(n);
    let mut pp00 = Vec::with_capacity(n);
    let mut pp01 = Vec::with_capacity(n);
    let mut pp11 = Vec::with_capacity(n);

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
    let d2_t = d2.transpose(0, 1);

    for _ in 0..iters {
        let r_obs = so3_log(&r_est.transpose(-1, -2).matmul(r_seq)).to_kind(kind);
        let omega = so3_log(
            &r_est
                .narrow(0, 0, t_len - 1)
                .transpose(-1, -2)
                .matmul(&r_est.narrow(0, 1, t_len - 1)),
        )
        .to_kind(kind);
        let acc = omega.narrow(0, 1, t_len - 2) - omega.narrow(0, 0, t_len - 2);
        let reg_rhs = d2_t
            .matmul(&acc.reshape([t_len - 2, j * 3]))
            .reshape([t_len, j, 3])
            * lam;
        let rhs = w.unsqueeze(-1) * r_obs - reg_rhs;
        let h = l_mat.unsqueeze(0).expand([j, t_len, t_len], false)
            + w.transpose(0, 1).clamp_min(1e-9).diag_embed(0, -2, -1);
        let dtheta = Tensor::linalg_solve_ex(&h, &rhs.permute([1, 0, 2]), true, false)
            .0
            .permute([1, 0, 2]);
        r_est = r_est.matmul(&rodrigues_exp(&dtheta.to_kind(r_est.kind())));
    }
    r_est
}

pub fn video_observation_precision(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
) -> (Tensor, Tensor) {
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
    let (j_ref_med_raw, _) = j_mass.median_dim(0, true);
    let j_ref_med = j_ref_med_raw.clamp_min(1e-3);
    let (j_sorted, _) = j_mass.sort(0, false);
    let q_pos = 0.90 * ((t_len - 1).max(0) as f64);
    let q_lo = q_pos.floor() as i64;
    let q_hi = q_pos.ceil() as i64;
    let q_alpha = q_pos - (q_lo as f64);
    let j_ref_q90 = (j_sorted.narrow(0, q_lo, 1) * (1.0 - q_alpha)
        + j_sorted.narrow(0, q_hi, 1) * q_alpha)
        .clamp_min(1e-3);

    let r_med = (&j_mass / &j_ref_med).clamp(0.0, 1.5);
    let p_med = (&r_med * &r_med).where_self(&r_med.lt(1.0), &r_med);
    let r_q90 = (&j_mass / &j_ref_q90).clamp(0.0, 1.5);
    let p_q90 = (&r_q90 * &r_q90).where_self(&r_q90.lt(1.0), &r_q90);

    // Use q90 reference on interior occlusion gaps (bounded by visible frames before & after)
    // so far-side limbs occluded >50% of the clip bridge crossovers without extrapolating clip ends.
    let vis_i = j_mass.ge_tensor(&(&j_ref_q90 * 0.30)).to_kind(Kind::Int64);
    let has_before = vis_i.cumsum(0, Kind::Int64).gt(0);
    let has_after = vis_i.flip([0]).cumsum(0, Kind::Int64).flip([0]).gt(0);
    let interior = has_before.logical_and(&has_after);
    let j_prec = p_q90.where_self(&interior, &p_med);
    (trans_prec, j_prec)
}

#[allow(clippy::too_many_arguments)]
fn run_chunked_bidir_pass(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    pass_cfg: SolverConfig,
    j_all: &Tensor,
    g_all: &Tensor,
    t_all: &Tensor,
    c_idx: Option<&Tensor>,
    c_h0: Option<&Tensor>,
    plant_tgt: Option<&Tensor>,
    plant_w: Option<&Tensor>,
    prior_joint_rot: Option<&Tensor>,
    prior_rot_conf: Option<&Tensor>,
    prior_joint_pos_rel: Option<&Tensor>,
    prior_pos_conf: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let t_len = j_all.size()[0];
    let prev_r = Tensor::cat(&[j_all.narrow(0, 0, 1), j_all.narrow(0, 0, t_len - 1)], 0);
    let next_r = Tensor::cat(
        &[j_all.narrow(0, 1, t_len - 1), j_all.narrow(0, t_len - 1, 1)],
        0,
    );
    let mid_r = prev_r.matmul(&rodrigues_exp(
        &(0.5 * so3_log(&prev_r.transpose(-1, -2).matmul(&next_r))),
    ));
    let sl_opt = |x: Option<&Tensor>, s: i64, l: i64| x.map(|t| t.narrow(0, s, l));

    let bidir_chunk = 64i64;
    let mut j_chunks = Vec::new();
    let mut g_chunks = Vec::new();
    let mut t_chunks = Vec::new();
    let mut cs = 0i64;
    while cs < t_len {
        let len = (t_len - cs).min(bidir_chunk);
        let (jc, gc, tc) = solve_poses_lm_full(
            rig,
            &corr.narrow_batch(cs, len),
            pass_cfg,
            Some(&j_all.narrow(0, cs, len)),
            Some(&g_all.narrow(0, cs, len)),
            Some(&t_all.narrow(0, cs, len)),
            Some(&mid_r.narrow(0, cs, len)),
            c_idx,
            c_h0,
            sl_opt(plant_tgt, cs, len).as_ref(),
            sl_opt(plant_w, cs, len).as_ref(),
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
    Ok((
        Tensor::cat(&j_chunks, 0),
        Tensor::cat(&g_chunks, 0),
        Tensor::cat(&t_chunks, 0),
    ))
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
    for _ in 0..smooth_passes {
        let (jn, gn, tn) = run_chunked_bidir_pass(
            rig,
            corr,
            bidir_cfg,
            &j_all,
            &g_all,
            &t_all,
            c_idx.as_ref(),
            c_h0.as_ref(),
            None,
            None,
            prior_joint_rot,
            prior_rot_conf,
            prior_joint_pos_rel,
            prior_pos_conf,
        )?;
        j_all = jn;
        g_all = gn;
        t_all = tn;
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
            let (jn, gn, tn) = run_chunked_bidir_pass(
                rig,
                corr,
                plant_cfg,
                &j_all,
                &g_all,
                &t_all,
                Some(ci),
                Some(ch),
                Some(&p_tgt),
                Some(&p_w),
                prior_joint_rot,
                prior_rot_conf,
                prior_joint_pos_rel,
                prior_pos_conf,
            )?;
            j_all = jn;
            g_all = gn;
            t_all = tn;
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
