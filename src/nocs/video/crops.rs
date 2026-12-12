//! RGB image loading, foreground crop-zoom bounding boxes, and local/distal ROI selectors.

use super::super::{
    geometry::{PreparedNocsRig, project_points},
    solver::detect_bilateral_pairs,
};
use super::io::PairedFrame;
use image::imageops::FilterType;
use std::path::Path;
use tch::{Device, Kind, Tensor};

pub(super) fn load_rgb_tensor(
    path: &Path,
    img_size: i64,
    device: Device,
) -> Result<Tensor, String> {
    let im = image::open(path)
        .map_err(|e| format!("open image {}: {e}", path.display()))?
        .to_rgb8();
    let sz = img_size as u32;
    let resized = if im.width() != sz || im.height() != sz {
        image::imageops::resize(&im, sz, sz, FilterType::Triangle)
    } else {
        im
    };
    let raw = resized.as_raw();
    Ok(Tensor::from_slice(raw)
        .reshape([img_size, img_size, 3])
        .to_device(device)
        .permute([2, 0, 1])
        .to_kind(Kind::Float)
        / 255.0)
}

pub(super) fn load_rgb_full_hwc(path: &Path, device: Device) -> Result<Tensor, String> {
    let im = image::open(path)
        .map_err(|e| format!("open image {}: {e}", path.display()))?
        .to_rgb8();
    let (w, h) = (im.width() as i64, im.height() as i64);
    Ok(Tensor::from_slice(im.as_raw())
        .reshape([h, w, 3])
        .to_device(device)
        .to_kind(Kind::Float)
        / 255.0)
}

pub(super) fn load_cropped_rgb_clip(
    frames: &[PairedFrame],
    views_use: &[&str],
    norm_boxes: &[[f32; 4]], // [T * V]
    img_size: i64,
    device: Device,
) -> Result<(Tensor, Vec<[f32; 4]>), String> {
    let t_len = frames.len();
    let v_len = views_use.len();
    let sz = img_size as u32;
    let mut actual_boxes = vec![[0.0f32; 4]; t_len * v_len];
    let mut rows = Vec::with_capacity(t_len);
    for (t, fr) in frames.iter().enumerate() {
        let mut v_ts = Vec::with_capacity(v_len);
        for (vi, &v_name) in views_use.iter().enumerate() {
            let view = fr
                .views
                .get(v_name)
                .ok_or_else(|| format!("frame '{}' missing view '{v_name}'", fr.id))?;
            let im = image::open(&view.image)
                .map_err(|e| format!("open image {}: {e}", view.image.display()))?
                .to_rgb8();
            let (w_im, h_im) = (im.width(), im.height());
            let [u0, v0, u1, v1] = norm_boxes[t * v_len + vi];
            let ix0 = ((u0 as f64 * w_im as f64).round() as i64).clamp(0, (w_im as i64 - 2).max(0))
                as u32;
            let iy0 = ((v0 as f64 * h_im as f64).round() as i64).clamp(0, (h_im as i64 - 2).max(0))
                as u32;
            let ix1 = ((u1 as f64 * w_im as f64).round() as i64)
                .clamp((ix0 + 2) as i64, w_im as i64) as u32;
            let iy1 = ((v1 as f64 * h_im as f64).round() as i64)
                .clamp((iy0 + 2) as i64, h_im as i64) as u32;
            actual_boxes[t * v_len + vi] = [
                ix0 as f32 / w_im as f32,
                iy0 as f32 / h_im as f32,
                ix1 as f32 / w_im as f32,
                iy1 as f32 / h_im as f32,
            ];
            let cropped = if ix0 == 0 && iy0 == 0 && ix1 == w_im && iy1 == h_im {
                im
            } else {
                image::imageops::crop_imm(&im, ix0, iy0, ix1 - ix0, iy1 - iy0).to_image()
            };
            let resized = if cropped.width() != sz || cropped.height() != sz {
                image::imageops::resize(&cropped, sz, sz, FilterType::Triangle)
            } else {
                cropped
            };
            let t_img = Tensor::from_slice(resized.as_raw())
                .reshape([img_size, img_size, 3])
                .to_device(device)
                .permute([2, 0, 1])
                .to_kind(Kind::Float)
                / 255.0;
            v_ts.push(t_img);
        }
        rows.push(Tensor::stack(&v_ts, 0));
    }
    Ok((Tensor::stack(&rows, 0), actual_boxes))
}

fn quantile_sorted(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = (pos - lo as f64) as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub(super) fn tensor_quantile_f64(t: &Tensor, q: f64) -> f64 {
    let qt = Tensor::from_slice(&[q as f32]).to_device(t.device());
    t.to_kind(Kind::Float)
        .quantile(&qt, None, false, "linear")
        .double_value(&[0])
}

fn smooth_norm_boxes(
    boxes_raw: &[[f32; 4]],
    valid_mask: &[bool],
    t_len: usize,
    v_len: usize,
    margin: f32,
    temporal_window: usize,
    min_frac: f32,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let mut filled = boxes_raw.to_vec();
    for v in 0..v_len {
        let mut last: Option<[f32; 4]> = None;
        for t in 0..t_len {
            if valid_mask[t * v_len + v] {
                last = Some(filled[t * v_len + v]);
            } else if let Some(b) = last {
                filled[t * v_len + v] = b;
            }
        }
        let mut nxt: Option<[f32; 4]> = None;
        for t in (0..t_len).rev() {
            if valid_mask[t * v_len + v] {
                nxt = Some(filled[t * v_len + v]);
            } else if let Some(b) = nxt {
                if !valid_mask[t * v_len + v] {
                    filled[t * v_len + v] = b;
                }
            }
        }
    }

    let half = temporal_window / 2;
    let mut out_boxes = vec![[0.0f32, 0.0, 1.0, 1.0]; t_len * v_len];
    let mut zooms = vec![1.0f32; t_len * v_len];
    for t in 0..t_len {
        let s = t.saturating_sub(half);
        let e = (t + half + 1).min(t_len);
        for v in 0..v_len {
            let any_v = (s..e).any(|ti| valid_mask[ti * v_len + v]);
            if !any_v {
                continue;
            }
            let mut u0 = f32::INFINITY;
            let mut v0 = f32::INFINITY;
            let mut u1 = f32::NEG_INFINITY;
            let mut v1 = f32::NEG_INFINITY;
            for ti in s..e {
                let b = filled[ti * v_len + v];
                u0 = u0.min(b[0]);
                v0 = v0.min(b[1]);
                u1 = u1.max(b[2]);
                v1 = v1.max(b[3]);
            }
            let bw = (u1 - u0).max(1e-3);
            let bh = (v1 - v0).max(1e-3);
            let side = (bw.max(bh) * (1.0 + 2.0 * margin)).clamp(min_frac, 1.0);
            let cx = 0.5 * (u0 + u1);
            let cy = 0.5 * (v0 + v1);
            let x0 = (cx - 0.5 * side).clamp(0.0, 1.0 - side);
            let y0 = (cy - 0.5 * side).clamp(0.0, 1.0 - side);
            out_boxes[t * v_len + v] = [x0, y0, x0 + side, y0 + side];
            zooms[t * v_len + v] = 1.0 / side.max(1e-4);
        }
    }
    (out_boxes, zooms)
}

pub fn compute_fg_crop_boxes(
    pred_fg: &Tensor, // [T, V, 1, H, W]
    fg_thresh: f32,
    margin: f32,
    temporal_window: usize,
    min_zoom_apply: f32,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let s = pred_fg.size();
    let (t_len, v_len, h, w) = (s[0] as usize, s[1] as usize, s[3] as usize, s[4] as usize);
    let vals: Vec<f32> = Vec::try_from(
        pred_fg
            .select(2, 0)
            .detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();

    let mut raw = vec![[0.0f32, 0.0, 1.0, 1.0]; t_len * v_len];
    let mut valid = vec![false; t_len * v_len];
    for t in 0..t_len {
        for v in 0..v_len {
            let base = (t * v_len + v) * h * w;
            let mut min_x = w;
            let mut max_x = 0usize;
            let mut min_y = h;
            let mut max_y = 0usize;
            let mut cnt = 0usize;
            for y in 0..h {
                for x in 0..w {
                    if vals[base + y * w + x] > fg_thresh {
                        cnt += 1;
                        if x < min_x {
                            min_x = x;
                        }
                        if x > max_x {
                            max_x = x;
                        }
                        if y < min_y {
                            min_y = y;
                        }
                        if y > max_y {
                            max_y = y;
                        }
                    }
                }
            }
            if cnt >= 4 {
                raw[t * v_len + v] = [
                    min_x as f32 / w as f32,
                    min_y as f32 / h as f32,
                    (max_x + 1) as f32 / w as f32,
                    (max_y + 1) as f32 / h as f32,
                ];
                valid[t * v_len + v] = true;
            }
        }
    }
    let (mut boxes, mut zooms) =
        smooth_norm_boxes(&raw, &valid, t_len, v_len, margin, temporal_window, 0.20);
    for v in 0..v_len {
        let mut zv: Vec<f32> = (0..t_len).map(|t| zooms[t * v_len + v]).collect();
        zv.sort_by(|a, b| a.total_cmp(b));
        let med = quantile_sorted(&zv, 0.5);
        if med < min_zoom_apply {
            for t in 0..t_len {
                boxes[t * v_len + v] = [0.0, 0.0, 1.0, 1.0];
                zooms[t * v_len + v] = 1.0;
            }
        }
    }
    (boxes, zooms)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_local_roi_boxes(
    pred_fg_pass2: &Tensor,
    pass2_norm_boxes: &[[f32; 4]],
    fg_thresh: f32,
    min_aspect: f32,
    max_fill_ratio: f32,
    roi_min_gain: f32,
    margin: f32,
    temporal_window: usize,
) -> (Vec<[f32; 4]>, Vec<bool>) {
    let s = pred_fg_pass2.size();
    let (t_len, v_len, h, w) = (s[0] as usize, s[1] as usize, s[3] as usize, s[4] as usize);
    let vals: Vec<f32> = Vec::try_from(
        pred_fg_pass2
            .select(2, 0)
            .detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();

    let mut raw_sub = vec![[0.0f32, 0.0, 1.0, 1.0]; t_len * v_len];
    let mut cand = vec![false; t_len * v_len];
    for t in 0..t_len {
        for v in 0..v_len {
            let base = (t * v_len + v) * h * w;
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    if vals[base + y * w + x] > fg_thresh {
                        xs.push((x as f32 + 0.5) / w as f32);
                        ys.push((y as f32 + 0.5) / h as f32);
                    }
                }
            }
            if xs.len() < 32 {
                continue;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            ys.sort_by(|a, b| a.total_cmp(b));
            let bw = (xs[xs.len() - 1] - xs[0]) + 1.0 / w as f32;
            let bh = (ys[ys.len() - 1] - ys[0]) + 1.0 / h as f32;
            let fill = xs.len() as f32 / (h * w) as f32;
            let aspect = bw.max(bh) / bw.min(bh).max(1e-3);
            if aspect < min_aspect && fill > max_fill_ratio {
                continue;
            }
            let (u0, u1, v0, v1) = if bw >= bh {
                (
                    quantile_sorted(&xs, 0.18),
                    quantile_sorted(&xs, 0.82),
                    quantile_sorted(&ys, 0.02),
                    quantile_sorted(&ys, 0.98),
                )
            } else {
                (
                    quantile_sorted(&xs, 0.02),
                    quantile_sorted(&xs, 0.98),
                    quantile_sorted(&ys, 0.18),
                    quantile_sorted(&ys, 0.82),
                )
            };
            raw_sub[t * v_len + v] = [u0, v0, u1, v1];
            cand[t * v_len + v] = true;
        }
    }

    let (sub_boxes, sub_zooms) =
        smooth_norm_boxes(&raw_sub, &cand, t_len, v_len, margin, temporal_window, 0.32);
    let mut roi_orig = pass2_norm_boxes.to_vec();
    let mut roi_active = vec![false; t_len * v_len];
    for idx in 0..(t_len * v_len) {
        if cand[idx] && sub_zooms[idx] >= roi_min_gain {
            roi_active[idx] = true;
            let [pu0, pv0, pu1, pv1] = pass2_norm_boxes[idx];
            let pw = pu1 - pu0;
            let ph = pv1 - pv0;
            let [su0, sv0, su1, sv1] = sub_boxes[idx];
            roi_orig[idx] = [
                pu0 + su0 * pw,
                pv0 + sv0 * ph,
                pu0 + su1 * pw,
                pv0 + sv1 * ph,
            ];
        }
    }
    (roi_orig, roi_active)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compute_distal_cascade_roi_boxes(
    rig: &PreparedNocsRig,
    posed_verts: &Tensor, // [T, V, 3]
    w2c: &Tensor,         // [T, V_u, 4, 4]
    k: &Tensor,           // [T, V_u, 3, 3]
    res: &Tensor,         // [T, V_u, 2]
    zoom_lo: f32,
    zoom_hi: f32,
    margin: f32,
    temporal_window: usize,
) -> Vec<[f32; 4]> {
    let t_len = posed_verts.size()[0] as usize;
    let v_u = w2c.size()[1] as usize;
    let dev = posed_verts.device();
    let n_v = rig.vertices.size()[0];

    let (b_pos, b_neg, _, _) = detect_bilateral_pairs(rig, 0.10, 0.16);
    let top_slot = rig.skin_weights.argmax(-1, false);
    let v_arange = Tensor::arange(n_v, (Kind::Int64, dev));
    let dom_j = rig.skin_indices.index(&[Some(v_arange), Some(top_slot)]);
    let mut v_mask = Tensor::zeros([n_v], (Kind::Bool, dev));
    if b_pos.numel() > 0 {
        let b_all = Tensor::cat(&[&b_pos, &b_neg], 0);
        let z_b = rig.rest_joints.index_select(0, &b_all).select(1, 2);
        let z_med = z_b.median().double_value(&[]);
        let sel_mask = z_b.ge(z_med - 1e-4);
        let sel = if sel_mask.any().int64_value(&[]) > 0 {
            b_all.masked_select(&sel_mask)
        } else {
            b_all
        };
        let sel_vec: Vec<i64> = Vec::try_from(sel.to_device(Device::Cpu)).unwrap_or_default();
        for ji in sel_vec {
            v_mask = v_mask.logical_or(&dom_j.eq(ji));
        }
    }
    if v_mask.sum(Kind::Int64).int64_value(&[]) < 8 {
        let _ = v_mask.fill_(1);
    }

    let v_idx = v_mask.nonzero().squeeze_dim(-1);
    let (xy, _) = project_points(posed_verts, w2c, k);
    let xy_sel = xy.index_select(2, &v_idx);

    let min_side = 1.0 / zoom_hi;
    let max_side = 1.0 / zoom_lo;
    let mut raw = vec![[0.0f32; 4]; t_len * v_u];
    for t in 0..t_len {
        for vi in 0..v_u {
            let w_v = res.double_value(&[t as i64, vi as i64, 0]).max(1.0);
            let h_v = res.double_value(&[t as i64, vi as i64, 1]).max(1.0);
            let xs = (xy_sel.select(0, t as i64).select(0, vi as i64).select(1, 0) / w_v)
                .clamp(0.0, 1.0);
            let ys = (xy_sel.select(0, t as i64).select(0, vi as i64).select(1, 1) / h_v)
                .clamp(0.0, 1.0);
            let u0 = xs.min().double_value(&[]) as f32;
            let u1 = xs.max().double_value(&[]) as f32;
            let v0 = ys.min().double_value(&[]) as f32;
            let v1 = ys.max().double_value(&[]) as f32;
            let side =
                ((u1 - u0).max(v1 - v0).max(0.05) * (1.0 + 2.0 * margin)).clamp(min_side, max_side);
            let cx = 0.5 * (u0 + u1);
            let cy = 0.5 * (v0 + v1);
            let x0 = (cx - 0.5 * side).clamp(0.0, 1.0 - side);
            let y0 = (cy - 0.5 * side).clamp(0.0, 1.0 - side);
            raw[t * v_u + vi] = [x0, y0, x0 + side, y0 + side];
        }
    }

    if temporal_window > 1 && t_len > 1 {
        let half = temporal_window / 2;
        let mut sm = vec![[0.0f32; 4]; t_len * v_u];
        for t in 0..t_len {
            let s0 = t.saturating_sub(half);
            let s1 = (t + half + 1).min(t_len);
            for vi in 0..v_u {
                for c in 0..4 {
                    let mut col: Vec<f32> = (s0..s1).map(|ti| raw[ti * v_u + vi][c]).collect();
                    col.sort_by(|a, b| a.total_cmp(b));
                    sm[t * v_u + vi][c] = quantile_sorted(&col, 0.5);
                }
            }
        }
        return sm;
    }
    raw
}

/// Partition non-root joints into up to `K = 2` spatially separated distal clusters using pure
/// rest-pose geometry & topology (zero bone names): bilateral L/R pairs stay grouped together,
/// projected orthogonally to the symmetry axis, split by deterministic 1D 2-means along the
/// principal variance axis, and propagated to all topological descendants.
pub(super) fn compute_rig_agnostic_distal_clusters(rig: &PreparedNocsRig) -> Vec<Vec<bool>> {
    let j_cnt = rig.joint_nodes.size()[0] as usize;
    if j_cnt <= 2 {
        return vec![vec![true; j_cnt]];
    }
    let rj_flat: Vec<f32> = Vec::try_from(
        rig.rest_joints
            .detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let rj = |j: usize| -> [f64; 3] {
        [
            rj_flat[j * 3] as f64,
            rj_flat[j * 3 + 1] as f64,
            rj_flat[j * 3 + 2] as f64,
        ]
    };

    let mut is_root = vec![false; j_cnt];
    for &r in &rig.root_joints {
        if r < j_cnt {
            is_root[r] = true;
        }
    }
    let mut depth = vec![0usize; j_cnt];
    for j in 0..j_cnt {
        let mut d = 0usize;
        let mut cur = j;
        let mut steps = 0usize;
        while steps < j_cnt {
            let p = rig.joint_parents[cur];
            if p < 0 || (p as usize) >= j_cnt {
                break;
            }
            cur = p as usize;
            d += 1;
            steps += 1;
        }
        depth[j] = d;
    }

    let (b_pos, b_neg, _, _) = detect_bilateral_pairs(rig, 0.10, 0.16);
    let bp: Vec<i64> = if b_pos.numel() > 0 {
        Vec::try_from(b_pos.to_device(Device::Cpu)).unwrap_or_default()
    } else {
        Vec::new()
    };
    let bn: Vec<i64> = if b_neg.numel() > 0 {
        Vec::try_from(b_neg.to_device(Device::Cpu)).unwrap_or_default()
    } else {
        Vec::new()
    };

    let mut paired = vec![false; j_cnt];
    let mut units: Vec<(Vec<usize>, [f64; 3])> = Vec::new();
    let mut lr_sum = [0.0f64; 3];
    for (&lp_i, &rn_i) in bp.iter().zip(bn.iter()) {
        let (lp, rn) = (lp_i as usize, rn_i as usize);
        if lp < j_cnt && rn < j_cnt {
            paired[lp] = true;
            paired[rn] = true;
            let pl = rj(lp);
            let pr = rj(rn);
            units.push((
                vec![lp, rn],
                [0.5 * (pl[0] + pr[0]), 0.5 * (pl[1] + pr[1]), 0.5 * (pl[2] + pr[2])],
            ));
            for c in 0..3 {
                lr_sum[c] += pl[c] - pr[c];
            }
        }
    }
    for j in 0..j_cnt {
        if !is_root[j] && !paired[j] && depth[j] >= 2 {
            units.push((vec![j], rj(j)));
        }
    }

    let all_nonroot = || -> Vec<bool> { (0..j_cnt).map(|j| !is_root[j]).collect() };
    if units.len() < 2 {
        return vec![all_nonroot()];
    }

    let u_n = units.len() as f64;
    let mut mean = [0.0f64; 3];
    for (_, p) in &units {
        for c in 0..3 {
            mean[c] += p[c] / u_n;
        }
    }
    let mut pts_proj: Vec<[f64; 3]> = units
        .iter()
        .map(|(_, p)| [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]])
        .collect();

    // Project out bilateral symmetry direction (rotation-invariant) so split separates upper/lower or front/back
    let lr_norm = (lr_sum[0] * lr_sum[0] + lr_sum[1] * lr_sum[1] + lr_sum[2] * lr_sum[2]).sqrt();
    if !bp.is_empty() && lr_norm > 1e-5 {
        let u_sym = [lr_sum[0] / lr_norm, lr_sum[1] / lr_norm, lr_sum[2] / lr_norm];
        for p in &mut pts_proj {
            let dot = p[0] * u_sym[0] + p[1] * u_sym[1] + p[2] * u_sym[2];
            for c in 0..3 {
                p[c] -= dot * u_sym[c];
            }
        }
    }

    // Principal variance axis via 3x3 covariance power iteration (deterministic, zero BLAS overhead)
    let mut cov = [[0.0f64; 3]; 3];
    for p in &pts_proj {
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += p[r] * p[c];
            }
        }
    }
    // Initialize from axis of largest diagonal variance (deterministic sign)
    let mut axis = [0.0f64; 3];
    let best_d = (0..3)
        .max_by(|&a, &b| cov[a][a].total_cmp(&cov[b][b]))
        .unwrap_or(2);
    axis[best_d] = 1.0;
    for _ in 0..24 {
        let nxt = [
            cov[0][0] * axis[0] + cov[0][1] * axis[1] + cov[0][2] * axis[2],
            cov[1][0] * axis[0] + cov[1][1] * axis[1] + cov[1][2] * axis[2],
            cov[2][0] * axis[0] + cov[2][1] * axis[1] + cov[2][2] * axis[2],
        ];
        let nrm = (nxt[0] * nxt[0] + nxt[1] * nxt[1] + nxt[2] * nxt[2]).sqrt();
        if nrm < 1e-12 {
            break;
        }
        axis = [nxt[0] / nrm, nxt[1] / nrm, nxt[2] / nrm];
    }

    let coords: Vec<f64> = pts_proj
        .iter()
        .map(|p| p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2])
        .collect();
    let c_min = coords.iter().copied().fold(f64::INFINITY, f64::min);
    let c_max = coords.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (c_max - c_min) < 0.25 * rig.mesh_scale {
        return vec![all_nonroot()];
    }

    // Deterministic 1D 2-means initialized at (min, max)
    let (mut c0, mut c1) = (c_min, c_max);
    let mut assign = vec![false; coords.len()];
    for _ in 0..12 {
        let mut n0 = 0usize;
        let mut n1 = 0usize;
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        for (i, &v) in coords.iter().enumerate() {
            let is_c1 = (v - c1).abs() < (v - c0).abs();
            assign[i] = is_c1;
            if is_c1 {
                s1 += v;
                n1 += 1;
            } else {
                s0 += v;
                n0 += 1;
            }
        }
        if n0 == 0 || n1 == 0 {
            let mut sorted: Vec<f32> = coords.iter().map(|&v| v as f32).collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let med = quantile_sorted(&sorted, 0.5) as f64;
            for (i, &v) in coords.iter().enumerate() {
                assign[i] = v >= med;
            }
            break;
        }
        c0 = s0 / n0 as f64;
        c1 = s1 / n1 as f64;
    }

    let mut m0 = vec![false; j_cnt];
    let mut m1 = vec![false; j_cnt];
    for ((jlist, _), &is_c1) in units.iter().zip(assign.iter()) {
        for &j in jlist {
            if is_c1 {
                m1[j] = true;
            } else {
                m0[j] = true;
            }
        }
    }

    // Propagate cluster assignment down to unassigned child/descendant joints (tiny fingers/toes)
    for _ in 0..j_cnt {
        let mut changed = false;
        for j in 0..j_cnt {
            if m0[j] || m1[j] || is_root[j] {
                continue;
            }
            let p = rig.joint_parents[j];
            if p >= 0 && (p as usize) < j_cnt {
                let pu = p as usize;
                if m0[pu] {
                    m0[j] = true;
                    changed = true;
                } else if m1[pu] {
                    m1[j] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let clusters: Vec<Vec<bool>> = [m0, m1]
        .into_iter()
        .filter(|m| m.iter().filter(|&&x| x).count() >= 2)
        .collect();
    if clusters.is_empty() {
        vec![all_nonroot()]
    } else {
        clusters
    }
}

/// Compute temporally smoothed square normalized ROI boxes `[T * V]` centered on a joint cluster
/// with proximal root/body anchor context: expands scale to include `root_joints` (within
/// `[1/zoom_hi, 1/zoom_lo]`) and biases any excess square slack toward the full-skeleton bbox center
/// so distal crops retain torso orientation cues instead of padding into empty background.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_cluster_roi_boxes(
    pred_j3d: &Tensor, // [T, J, 3]
    cluster_mask: &[bool],
    root_joints: &[usize],
    w2c: &Tensor, // [T, V_u, 4, 4]
    k: &Tensor,   // [T, V_u, 3, 3]
    res: &Tensor, // [T, V_u, 2]
    zoom_lo: f32,
    zoom_hi: f32,
    margin: f32,
    temporal_window: usize,
) -> Vec<[f32; 4]> {
    let t_len = pred_j3d.size()[0] as usize;
    let j_cnt = pred_j3d.size()[1] as usize;
    let v_u = w2c.size()[1] as usize;
    let j_ids: Vec<usize> = cluster_mask
        .iter()
        .enumerate()
        .filter_map(|(j, &ok)| (ok && j < j_cnt).then_some(j))
        .collect();
    let mut anc_mask = vec![false; j_cnt];
    if j_ids.is_empty() {
        anc_mask.fill(true);
    } else {
        for &j in &j_ids {
            anc_mask[j] = true;
        }
    }
    for &r in root_joints {
        if r < j_cnt {
            anc_mask[r] = true;
        }
    }
    let (xy_all, _) = project_points(pred_j3d, w2c, k);
    let xy_flat: Vec<f32> = Vec::try_from(
        xy_all
            .detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();
    let res_flat: Vec<f32> = Vec::try_from(
        res.detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default();

    let min_side = 1.0 / zoom_hi;
    let max_side = 1.0 / zoom_lo;
    let min_pad = 0.04f32;
    let place_1d = |r0: f32, r1: f32, anchor: f32, s: f32| -> f32 {
        let lo = (r1 - s).max(0.0);
        let hi = r0.min(1.0 - s);
        if lo <= hi {
            (anchor - 0.5 * s).clamp(lo, hi)
        } else {
            (0.5 * (r0 + r1) - 0.5 * s).clamp(0.0, 1.0 - s)
        }
    };

    let mut raw = vec![[0.0f32; 4]; t_len * v_u];
    for t in 0..t_len {
        for vi in 0..v_u {
            let rv = (t * v_u + vi) * 2;
            let w_v = res_flat[rv].max(1.0);
            let h_v = res_flat[rv + 1].max(1.0);
            let base = (t * v_u + vi) * j_cnt * 2;

            let (mut all_u0, mut all_u1, mut all_v0, mut all_v1) =
                (1.0f32, 0.0f32, 1.0f32, 0.0f32);
            let (mut cu0, mut cu1, mut cv0, mut cv1) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
            let (mut au0, mut au1, mut av0, mut av1) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
            let mut has_c = false;
            for j in 0..j_cnt {
                let u = (xy_flat[base + j * 2] / w_v).clamp(0.0, 1.0);
                let v = (xy_flat[base + j * 2 + 1] / h_v).clamp(0.0, 1.0);
                all_u0 = all_u0.min(u);
                all_u1 = all_u1.max(u);
                all_v0 = all_v0.min(v);
                all_v1 = all_v1.max(v);
                if j_ids.is_empty() || cluster_mask[j] {
                    cu0 = cu0.min(u);
                    cu1 = cu1.max(u);
                    cv0 = cv0.min(v);
                    cv1 = cv1.max(v);
                    has_c = true;
                }
                if anc_mask[j] {
                    au0 = au0.min(u);
                    au1 = au1.max(u);
                    av0 = av0.min(v);
                    av1 = av1.max(v);
                }
            }
            if !has_c {
                cu0 = all_u0;
                cu1 = all_u1;
                cv0 = all_v0;
                cv1 = all_v1;
                au0 = all_u0;
                au1 = all_u1;
                av0 = all_v0;
                av1 = all_v1;
            }
            let ax = 0.5 * (all_u0 + all_u1);
            let ay = 0.5 * (all_v0 + all_v1);
            let c_span = (cu1 - cu0).max(cv1 - cv0).max(0.05);
            let a_span = (au1 - au0).max(av1 - av0).max(0.05);
            let side = (a_span * (1.0 + 2.0 * margin)).clamp(min_side, max_side);
            let pad_c = (margin * c_span).max(min_pad);
            let req_u0 = (cu0 - pad_c).max(0.0);
            let req_u1 = (cu1 + pad_c).min(1.0);
            let req_v0 = (cv0 - pad_c).max(0.0);
            let req_v1 = (cv1 + pad_c).min(1.0);
            let x0 = place_1d(req_u0, req_u1, ax, side);
            let y0 = place_1d(req_v0, req_v1, ay, side);
            raw[t * v_u + vi] = [x0, y0, x0 + side, y0 + side];
        }
    }
    if temporal_window > 1 && t_len > 1 {
        let half = temporal_window / 2;
        let mut sm = vec![[0.0f32; 4]; t_len * v_u];
        for t in 0..t_len {
            let s0 = t.saturating_sub(half);
            let s1 = (t + half + 1).min(t_len);
            for vi in 0..v_u {
                for c in 0..4 {
                    let mut col: Vec<f32> = (s0..s1).map(|ti| raw[ti * v_u + vi][c]).collect();
                    col.sort_by(|a, b| a.total_cmp(b));
                    sm[t * v_u + vi][c] = quantile_sorted(&col, 0.5);
                }
            }
        }
        return sm;
    }
    raw
}

/// Mean box IoU between two `[T * V]` normalized box lists (skips redundant 2nd ROI on compact rigs).
pub(super) fn boxes_mean_iou(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (ba, bb) in a.iter().zip(b.iter()) {
        let ix0 = ba[0].max(bb[0]);
        let iy0 = ba[1].max(bb[1]);
        let ix1 = ba[2].min(bb[2]);
        let iy1 = ba[3].min(bb[3]);
        let inter = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
        let aa = (ba[2] - ba[0]).max(0.0) * (ba[3] - ba[1]).max(0.0);
        let ab = (bb[2] - bb[0]).max(0.0) * (bb[3] - bb[1]).max(0.0);
        let union = (aa + ab - inter).max(1e-6);
        sum += inter / union;
    }
    sum / (a.len() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchor_cluster_roi_boxes_preserve_body_context_upright_and_inverted() {
        let w2c = Tensor::from_slice(&[
            1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.9, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0,
        ])
        .reshape([1, 1, 4, 4]);
        let k = Tensor::from_slice(&[800.0f32, 0.0, 360.0, 0.0, 800.0, 360.0, 0.0, 0.0, 1.0])
            .reshape([1, 1, 3, 3]);
        let res = Tensor::from_slice(&[720.0f32, 720.0]).reshape([1, 1, 2]);
        let j3d_up = Tensor::from_slice(&[
            0.0f32, 0.0, 0.9, // 0: root
            0.0, 0.0, 1.8, // 1: top
            -0.15, 0.0, 0.4, // 2: L calf
            0.15, 0.0, 0.4, // 3: R calf
            -0.15, 0.0, 0.0, // 4: L foot
            0.15, 0.0, 0.0, // 5: R foot
        ])
        .reshape([1, 6, 3]);
        let cm = [false, false, true, true, true, true];
        let b_up = compute_cluster_roi_boxes(&j3d_up, &cm, &[0], &w2c, &k, &res, 1.8, 2.2, 0.16, 5);
        assert!(
            b_up[0][1] < 0.35 && b_up[0][3] > 0.70 && b_up[0][3] < 0.80,
            "unexpected upright anchor box: {:?}",
            b_up[0]
        );

        let j3d_inv = Tensor::from_slice(&[
            0.0f32, 0.0, 0.9, // 0: root
            0.0, 0.0, 0.0, // 1: top inverted
            -0.15, 0.0, 1.4, // 2: L calf
            0.15, 0.0, 1.4, // 3: R calf
            -0.15, 0.0, 1.8, // 4: L foot
            0.15, 0.0, 1.8, // 5: R foot
        ])
        .reshape([1, 6, 3]);
        let b_inv =
            compute_cluster_roi_boxes(&j3d_inv, &cm, &[0], &w2c, &k, &res, 1.8, 2.2, 0.16, 5);
        assert!(
            b_inv[0][1] > 0.20 && b_inv[0][1] < 0.30 && b_inv[0][3] > 0.65,
            "unexpected inverted anchor box: {:?}",
            b_inv[0]
        );
    }
}
