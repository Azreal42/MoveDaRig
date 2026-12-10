//! Morphology-agnostic post-processing for recovered 3D motions: seamless loops and root-motion extraction.

use super::geometry::{rodrigues_exp, so3_log};
use serde::{Deserialize, Serialize};
use tch::{Kind, Tensor};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoopWindow {
    pub start: usize,
    pub period: usize,
    pub seam_ratio: f64,
    pub typical_step: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RootMotionStats {
    pub mean_speed_m_s: f64,
    pub travel_xy_m: [f64; 2],
    pub planted_frames: usize,
}

/// Finite-difference `np.gradient` along axis 0 (first-order endpoints, second-order centered interior).
fn gradient_axis0(data: &[f64], t_len: usize, stride: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; t_len * stride];
    if t_len < 2 || stride == 0 {
        return out;
    }
    for k in 0..stride {
        out[k] = data[stride + k] - data[k];
        out[(t_len - 1) * stride + k] =
            data[(t_len - 1) * stride + k] - data[(t_len - 2) * stride + k];
    }
    for t in 1..(t_len - 1) {
        let prev = (t - 1) * stride;
        let next = (t + 1) * stride;
        let cur = t * stride;
        for k in 0..stride {
            out[cur + k] = 0.5 * (data[next + k] - data[prev + k]);
        }
    }
    out
}

/// Find the cleanest loop window `[start, start + period)` minimizing pose + velocity wrap discontinuity.
pub fn find_seamless_loop(
    joints_3d: &Tensor,    // [T, J, 3]
    global_trans: &Tensor, // [T, 3]
    skip: usize,
    min_cycle: usize,
    max_cycle: usize,
) -> LoopWindow {
    let _ng = tch::no_grad_guard();
    let j_sz = joints_3d.size();
    let t_len = j_sz[0] as usize;
    let j_len = j_sz[1] as usize;
    if t_len < min_cycle + 2 {
        return LoopWindow {
            start: 0,
            period: t_len.saturating_sub(1).max(1),
            seam_ratio: 0.0,
            typical_step: 0.0,
        };
    }

    let j_cpu = joints_3d
        .detach()
        .to_device(tch::Device::Cpu)
        .to_kind(Kind::Double)
        .contiguous();
    let t_cpu = global_trans
        .detach()
        .to_device(tch::Device::Cpu)
        .to_kind(Kind::Double)
        .contiguous();

    let j_vals: Vec<f64> = Vec::try_from(j_cpu.reshape([-1])).unwrap_or_default();
    let t_vals: Vec<f64> = Vec::try_from(t_cpu.reshape([-1])).unwrap_or_default();

    let feat_dim = j_len * 3 + 1;
    let mut feat = vec![0.0f64; t_len * feat_dim];
    for t in 0..t_len {
        let r0 = j_vals[t * j_len * 3];
        let r1 = j_vals[t * j_len * 3 + 1];
        let r2 = j_vals[t * j_len * 3 + 2];
        let row = &mut feat[t * feat_dim..(t + 1) * feat_dim];
        for j in 0..j_len {
            let src = (t * j_len + j) * 3;
            row[j * 3] = j_vals[src] - r0;
            row[j * 3 + 1] = j_vals[src + 1] - r1;
            row[j * 3 + 2] = j_vals[src + 2] - r2;
        }
        row[j_len * 3] = t_vals[t * 3 + 2] * 3.0;
    }

    let vel = gradient_axis0(&feat, t_len, feat_dim);
    let scale = (vel.iter().map(|v| v.abs()).sum::<f64>() / (vel.len().max(1) as f64)) + 1e-9;

    let s0 = skip.min(t_len.saturating_sub(min_cycle + 1));
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for s in s0..t_len.saturating_sub(min_cycle) {
        let p_hi = max_cycle.min(t_len - 1 - s);
        for p in min_cycle..=p_hi {
            let mut sum_p = 0.0f64;
            let mut sum_v = 0.0f64;
            let off_a = s * feat_dim;
            let off_b = (s + p) * feat_dim;
            for k in 0..feat_dim {
                sum_p += (feat[off_a + k] - feat[off_b + k]).abs();
                sum_v += (vel[off_a + k] - vel[off_b + k]).abs();
            }
            let err_p = (sum_p / (feat_dim as f64)) / scale;
            let err_v = (sum_v / (feat_dim as f64)) / scale;
            cands.push((err_p + 0.5 * err_v, s, p));
        }
    }
    if cands.is_empty() {
        return LoopWindow {
            start: 0,
            period: t_len - 1,
            seam_ratio: 0.0,
            typical_step: scale,
        };
    }

    let best_e = cands.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
    let thresh = best_e * 1.15 + 0.05;
    let mut chosen = cands[0];
    let mut has_chosen = false;
    for &c in &cands {
        if c.0 <= thresh {
            if !has_chosen || c.2 > chosen.2 || (c.2 == chosen.2 && c.0 < chosen.0) {
                chosen = c;
                has_chosen = true;
            }
        }
    }

    LoopWindow {
        start: chosen.1,
        period: chosen.2,
        seam_ratio: chosen.0,
        typical_step: scale,
    }
}

/// Slice `[start : start + period]` and distribute the wrap delta smoothly on `SO(3)` and `R^3`.
pub fn make_seamless_loop(
    joint_rot: &Tensor,    // [T, J, 3, 3]
    global_rot: &Tensor,   // [T, 3, 3]
    global_trans: &Tensor, // [T, 3]
    start: usize,
    period: usize,
) -> (Tensor, Tensor, Tensor) {
    let _ng = tch::no_grad_guard();
    let t_len = joint_rot.size()[0] as usize;
    let start_i = start as i64;
    let period_i = period as i64;
    let end_idx = (start + period).min(t_len.saturating_sub(1)) as i64;

    let j_sub = joint_rot.narrow(0, start_i, period_i).copy();
    let g_sub = global_rot.narrow(0, start_i, period_i).copy();
    let t_sub = global_trans.narrow(0, start_i, period_i).copy();

    let j_end = joint_rot.select(0, end_idx);
    let g_end = global_rot.select(0, end_idx);
    let t_end = global_trans.select(0, end_idx);

    let alpha = Tensor::linspace(
        0.0,
        1.0,
        period_i + 1,
        (joint_rot.kind(), joint_rot.device()),
    )
    .narrow(0, 0, period_i); // [P]

    let dj = so3_log(
        &j_end
            .transpose(-1, -2)
            .matmul(&joint_rot.select(0, start_i)),
    ); // [J, 3]
    let j_out = j_sub.matmul(&rodrigues_exp(
        &(alpha.unsqueeze(-1).unsqueeze(-1) * dj.unsqueeze(0)),
    ));

    let dg = so3_log(
        &g_end
            .transpose(-1, -2)
            .matmul(&global_rot.select(0, start_i)),
    ); // [3]
    let g_out = g_sub.matmul(&rodrigues_exp(&(alpha.unsqueeze(-1) * dg.unsqueeze(0))));

    let dt = global_trans.select(0, start_i) - t_end; // [3]
    let t_out = t_sub + alpha.unsqueeze(-1) * dt.unsqueeze(0);
    (j_out, g_out, t_out)
}

/// Convert on-the-spot (treadmill) locomotion into traveling world-space root motion from planted contacts.
pub fn extract_root_motion(
    joints_3d: &Tensor,       // [T, J, 3]
    global_trans: &Tensor,    // [T, 3]
    contact_indices: &Tensor, // [K_c] int64
    rest_heights: &Tensor,    // [K_c] f32/f64
    fps: f64,
) -> (Tensor, RootMotionStats) {
    let _ng = tch::no_grad_guard();
    let j_sz = joints_3d.size();
    let t_len = j_sz[0] as usize;
    let j_len = j_sz[1] as usize;
    let k_c = contact_indices.numel();
    if t_len < 3 || k_c == 0 {
        return (
            global_trans.copy(),
            RootMotionStats {
                mean_speed_m_s: 0.0,
                travel_xy_m: [0.0, 0.0],
                planted_frames: 0,
            },
        );
    }

    let j_vals: Vec<f64> = Vec::try_from(
        joints_3d
            .detach()
            .to_device(tch::Device::Cpu)
            .to_kind(Kind::Double)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let cidx: Vec<i64> = Vec::try_from(
        contact_indices
            .detach()
            .to_device(tch::Device::Cpu)
            .to_kind(Kind::Int64)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let h0: Vec<f64> = Vec::try_from(
        rest_heights
            .detach()
            .to_device(tch::Device::Cpu)
            .to_kind(Kind::Double)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();

    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for idx in (2..j_vals.len()).step_by(3) {
        let z = j_vals[idx];
        if z < z_min {
            z_min = z;
        }
        if z > z_max {
            z_max = z;
        }
    }
    let tall = (z_max - z_min).max(0.2);
    let tol_z = (0.02 * tall).max(0.02);
    let tol_v = (0.008 * tall).max(0.015) * (24.0 / fps.max(1.0));

    // Extract P [T, K_c, 3] and xy [T, K_c * 2]
    let mut p_xy = vec![0.0f64; t_len * k_c * 2];
    let mut p_z = vec![0.0f64; t_len * k_c];
    for t in 0..t_len {
        for (k, &ji) in cidx.iter().enumerate() {
            let src = (t * j_len + ji as usize) * 3;
            p_xy[(t * k_c + k) * 2] = j_vals[src];
            p_xy[(t * k_c + k) * 2 + 1] = j_vals[src + 1];
            p_z[t * k_c + k] = j_vals[src + 2];
        }
    }
    let vel = gradient_axis0(&p_xy, t_len, k_c * 2);

    let mut near = vec![false; t_len * k_c];
    let mut near_vx = Vec::new();
    let mut near_vy = Vec::new();
    for t in 0..t_len {
        for k in 0..k_c {
            if (p_z[t * k_c + k] - h0[k]) < tol_z {
                near[t * k_c + k] = true;
                near_vx.push(vel[(t * k_c + k) * 2]);
                near_vy.push(vel[(t * k_c + k) * 2 + 1]);
            }
        }
    }

    let median = |vals: &mut [f64]| -> f64 {
        if vals.is_empty() {
            return 0.0;
        }
        vals.sort_by(|a, b| a.total_cmp(b));
        let m = vals.len();
        if m % 2 == 1 {
            vals[m / 2]
        } else {
            0.5 * (vals[m / 2 - 1] + vals[m / 2])
        }
    };
    let g0 = if near_vx.len() >= 8 {
        [median(&mut near_vx), median(&mut near_vy)]
    } else {
        [0.0, 0.0]
    };

    let mut ground_vel = vec![[f64::NAN, f64::NAN]; t_len];
    let mut ok_indices = Vec::new();
    for t in 0..t_len {
        let mut best_rel = f64::INFINITY;
        let mut best_k: Option<usize> = None;
        for k in 0..k_c {
            if !near[t * k_c + k] {
                continue;
            }
            let vx = vel[(t * k_c + k) * 2];
            let vy = vel[(t * k_c + k) * 2 + 1];
            let r = ((vx - g0[0]).powi(2) + (vy - g0[1]).powi(2)).sqrt();
            if r < 2.5 * tol_v && r < best_rel {
                best_rel = r;
                best_k = Some(k);
            }
        }
        if let Some(k) = best_k {
            ground_vel[t] = [vel[(t * k_c + k) * 2], vel[(t * k_c + k) * 2 + 1]];
            ok_indices.push(t);
        }
    }

    let planted_frames = ok_indices.len();
    if planted_frames < 2 {
        return (
            global_trans.copy(),
            RootMotionStats {
                mean_speed_m_s: 0.0,
                travel_xy_m: [0.0, 0.0],
                planted_frames,
            },
        );
    }

    // Linear interpolation (with flat clamping at endpoints, matching np.interp)
    let mut gv_interp = vec![[0.0f64; 2]; t_len];
    for t in 0..t_len {
        if t <= ok_indices[0] {
            gv_interp[t] = ground_vel[ok_indices[0]];
        } else if t >= *ok_indices.last().unwrap() {
            gv_interp[t] = ground_vel[*ok_indices.last().unwrap()];
        } else {
            let pos = ok_indices.partition_point(|&idx| idx < t);
            let t0 = ok_indices[pos - 1];
            let t1 = ok_indices[pos];
            let frac = (t - t0) as f64 / (t1 - t0) as f64;
            gv_interp[t][0] = ground_vel[t0][0] * (1.0 - frac) + ground_vel[t1][0] * frac;
            gv_interp[t][1] = ground_vel[t0][1] * (1.0 - frac) + ground_vel[t1][1] * frac;
        }
    }

    let mut travel_xy = vec![0.0f64; t_len * 2];
    for t in 1..t_len {
        travel_xy[t * 2] = travel_xy[(t - 1) * 2] - 0.5 * (gv_interp[t - 1][0] + gv_interp[t][0]);
        travel_xy[t * 2 + 1] =
            travel_xy[(t - 1) * 2 + 1] - 0.5 * (gv_interp[t - 1][1] + gv_interp[t][1]);
    }

    let travel_t = Tensor::from_slice(&travel_xy)
        .reshape([t_len as i64, 2])
        .to_device(global_trans.device())
        .to_kind(global_trans.kind());
    let out_trans = global_trans.copy();
    let updated_xy = out_trans.narrow(1, 0, 2) + travel_t;
    let _ = out_trans.narrow(1, 0, 2).copy_(&updated_xy);

    let last_x = travel_xy[(t_len - 1) * 2];
    let last_y = travel_xy[(t_len - 1) * 2 + 1];
    let speed = (last_x * last_x + last_y * last_y).sqrt()
        / (((t_len - 1) as f64) / fps.max(1.0)).max(1e-6);
    (
        out_trans,
        RootMotionStats {
            mean_speed_m_s: speed,
            travel_xy_m: [last_x, last_y],
            planted_frames,
        },
    )
}
