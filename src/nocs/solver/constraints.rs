//! Analytical LBS Lie-algebra Jacobian, silhouette distance fields, ground contacts, and bilateral constraints.

use super::super::geometry::{PreparedNocsRig, skew_symmetric};
use super::config::Correspondences;
use std::collections::HashSet;
use tch::{Device, Kind, Tensor};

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

    let a_a =
        joint_world.narrow(-2, 0, 3).narrow(-1, 0, 3) / rig.rest_scale.unsqueeze(0).unsqueeze(2);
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

pub(super) fn extract_fg_boundary_ndc(pred_fg: &Tensor, max_pts: i64) -> (Tensor, Tensor) {
    let ps = pred_fg.size();
    let (b, h, w) = (ps[0], ps[3], ps[4]);
    let dev = pred_fg.device();
    let fg = pred_fg
        .select(1, 0)
        .select(1, 0)
        .gt(0.5)
        .to_kind(Kind::Float);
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

pub(super) fn compute_fg_dist_field(pred_fg: &Tensor, iters: usize) -> (Tensor, Tensor, Tensor) {
    let ps = pred_fg.size();
    let (b, c, h, w) = (ps[0], ps[1], ps[3], ps[4]);
    let fg_bin = pred_fg
        .reshape([b * c, 1, h, w])
        .gt(0.5)
        .to_kind(Kind::Float);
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
                let mid_err =
                    (((rj[i * 3 + ax] - center[ax]) + (rj[j * 3 + ax] - center[ax])) as f64).abs();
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
    let cidx: Vec<i64> = Vec::try_from(contact_indices.to_device(Device::Cpu)).unwrap_or_default();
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
            vel[t * k_c + k] = [
                (p_next[0] - p_prev[0]) / denom,
                (p_next[1] - p_prev[1]) / denom,
            ];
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

pub(super) struct TrunkInfo {
    pub(super) t_lca: Tensor,
    pub(super) r_rest_tlca: Tensor,
    pub(super) t_between: Vec<Vec<i64>>,
}

pub(super) struct BilatData {
    pub(super) k_b: i64,
    pub(super) b_rest: Tensor,
    pub(super) b_si: Tensor,
    pub(super) b_sw: Tensor,
    pub(super) b_sep: Tensor,
    pub(super) lat_vec: Tensor,
    pub(super) b_lca: Tensor,
    pub(super) r_rest_lca: Tensor,
    pub(super) b_jmask: Tensor,
    pub(super) trunk_info: Option<TrunkInfo>,
    pub(super) r_fallback: i64,
    pub(super) r_rest_root: Tensor,
    pub(super) x_rest_corr_s: Tensor,
}

impl BilatData {
    pub(super) fn build(
        rig: &PreparedNocsRig,
        corr: &Correspondences,
        b: i64,
        j: i64,
        d: i64,
        inv_scale: f64,
        dev: Device,
    ) -> Option<Self> {
        let kind = Kind::Float;
        let (b_pos, b_neg, b_sep, lat_vec) = detect_bilateral_pairs(rig, 0.10, 0.16);
        let k_b = b_pos.size()[0];
        if k_b == 0 {
            return None;
        }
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
        let non_anc = -rig.joint_ancestors.index_select(0, &b_lca).to_kind(kind) + 1.0;
        let b_jmask = Tensor::cat(
            &[
                non_anc
                    .unsqueeze(-1)
                    .expand([k_b, j, 3], false)
                    .reshape([k_b, 3 * j]),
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
            .filter(|&c| {
                c != r_fallback && anc_cpu[(c as usize) * j_u + (r_fallback as usize)] > 0.5
            })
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
        Some(Self {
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
    }

    pub(super) fn pair_lat_axes(&self, jw: &Tensor) -> Tensor {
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

    pub(super) fn root_lat_axis(&self, jw: &Tensor) -> Tensor {
        let r_raw = jw
            .select(1, self.r_fallback)
            .narrow(-2, 0, 3)
            .narrow(-1, 0, 3);
        let r_r = &r_raw
            / r_raw
                .linalg_norm(2.0, [-2i64].as_slice(), true, None)
                .clamp_min(1e-6);
        r_r.matmul(&self.r_rest_root.transpose(0, 1).unsqueeze(0))
            .matmul(&self.lat_vec.unsqueeze(-1))
            .squeeze_dim(-1)
    }

    pub(super) fn chirality_gate(
        &self,
        jw: &Tensor,
        corr: &Correspondences,
        mesh_scale: f64,
    ) -> Tensor {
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
        let x_obs_s = ((p_ray_w - p_root.unsqueeze(1)) * u_r.unsqueeze(1)).sum_dim_intlist(
            [-1i64].as_slice(),
            false,
            None,
        ) * inv_scale;
        let flipped = lat_vis
            .gt(0.5)
            .logical_and(&(&self.x_rest_corr_s * x_obs_s).lt(-0.05));
        Tensor::full_like(&self.x_rest_corr_s, 0.02)
            .where_self(&flipped, &Tensor::ones_like(&self.x_rest_corr_s))
    }

    pub(super) fn trunk_lat_axes(&self, jw: &Tensor) -> Option<(Tensor, Tensor)> {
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
