//! Pure Rust + CUDA video/clip inference: Pass-2 tight crop-zoom, Stage-2 co-cropped
//! render-and-compare cascade, windowed `RigAgnosticJointPrior` (P3/P4), FP64 RTS smoothing,
//! and seamless-loop / root-motion post-processing.

use super::{
    io::{normalize_imagenet, open_zip_mem, read_npz_array},
    geometry::{
        CanonicalCpuData, PreparedNocsRig, RigMeta, compute_plucker_rays,
        fill_canonical_patch_geometry, fk_from_matrices, geodesic_degrees, lbs_deform_points,
        project_points, rasterize_front_nocs_depth, rasterize_mesh_rgb, rodrigues_exp, so3_log,
    },
    joint_prior::{
        compute_joint_obs_ratio, extract_rig_graph_descriptors, jw_to_root_rel_pose,
        mirror_rig_graph_descriptors_x, mirror_x_mat, mirror_x_vec, phys_rot_to_local_rot,
    },
    model::NocsPoseNet,
    postprocess::{
        LoopWindow, RootMotionStats, extract_root_motion, find_seamless_loop, make_seamless_loop,
    },
    solver::{
        SolverConfig, detect_bilateral_pairs, detect_ground_contacts, extract_correspondences,
        merge_correspondences_roi, rts_smooth_cv, rts_smooth_so3_manifold, solve_poses_lm_full,
        solve_video_lm_full, video_observation_precision,
    },
    wsp::{apply_wsp_script, load_wsp_script},
};
use crate::kernels;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::Instant,
};
use tch::{Device, Kind, Tensor};

pub const VIEWS: [&str; 2] = ["front", "side"];
pub const DEFAULT_GOLDEN_IMG_SIZE: i64 = 512;
pub const DEFAULT_GOLDEN_OUT_SIZE: i64 = 128;
pub const DEFAULT_CASCADE_MIN_SOURCE_PX: i64 = 384;

fn resolve_relative(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

// ---------------------------------------------------------------------------
// Camera, Plücker, stereo -X mirror equivariance, and crop helpers
// ---------------------------------------------------------------------------

pub fn camera_near_far(w2c: &Tensor, mesh_center: &Tensor, mesh_scale: f64) -> (Tensor, Tensor) {
    let r = w2c.narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t = w2c.narrow(-2, 0, 3).select(-1, 3);
    let cam_c = -r.transpose(-1, -2).matmul(&t.unsqueeze(-1)).squeeze_dim(-1);
    let d_cam = (cam_c - mesh_center)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .clamp_min(0.2);
    let near = (&d_cam * 0.34)
        .maximum(&(&d_cam - 2.8 * mesh_scale))
        .clamp_min(0.05);
    let far = (&d_cam * 1.35)
        .minimum(&(&d_cam + 2.8 * mesh_scale))
        .maximum(&(&d_cam + 1.5 * mesh_scale));
    (near, far)
}

pub fn needs_stereo_x_mirror(w2c: &Tensor) -> bool {
    let s = w2c.size();
    if s.len() < 3 || s[s.len() - 3] != 2 {
        return false;
    }
    let r0 = w2c.select(-3, 0).narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t0 = w2c.select(-3, 0).narrow(-2, 0, 3).select(-1, 3);
    let r1 = w2c.select(-3, 1).narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t1 = w2c.select(-3, 1).narrow(-2, 0, 3).select(-1, 3);
    let c1_w = -r1.transpose(-1, -2).matmul(&t1.unsqueeze(-1)).squeeze_dim(-1);
    let c1_cam0 = r0.matmul(&c1_w.unsqueeze(-1)).squeeze_dim(-1) + t0;
    let norm = c1_cam0
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .clamp_min(1e-4);
    (c1_cam0.select(-1, 0) / norm)
        .mean(Kind::Float)
        .double_value(&[])
        < -0.25
}

pub fn mirror_world_x_camera(w2c: &Tensor, k: &Tensor, res: &Tensor) -> (Tensor, Tensor) {
    let dev = w2c.device();
    let kind = w2c.kind();
    let s = Tensor::from_slice(&[-1.0f32, 1.0, 1.0])
        .to_device(dev)
        .to_kind(kind);
    let f_u = s.diag(0);
    let w2c_m = w2c.copy();
    let r_m = f_u
        .matmul(&w2c.narrow(-2, 0, 3).narrow(-1, 0, 3))
        .matmul(&f_u);
    let _ = w2c_m.narrow(-2, 0, 3).narrow(-1, 0, 3).copy_(&r_m);
    let t_m = w2c.narrow(-2, 0, 3).select(-1, 3) * &s;
    let _ = w2c_m.narrow(-2, 0, 3).select(-1, 3).copy_(&t_m);
    let k_m = k.copy();
    let cx_m = res.select(-1, 0) - k.select(-2, 0).select(-1, 2);
    let _ = k_m.select(-2, 0).select(-1, 2).copy_(&cx_m);
    (w2c_m, k_m)
}

pub fn clamp_plucker_k(
    k: &Tensor,
    res: &Tensor,
    trigger_f_ratio: f64,
    target_f_ratio: f64,
) -> Tensor {
    let fx_r = k.select(-2, 0).select(-1, 0) / res.select(-1, 0).clamp_min(1.0);
    let fy_r = k.select(-2, 1).select(-1, 1) / res.select(-1, 1).clamp_min(1.0);
    let max_r = fx_r.maximum(&fy_r).clamp_min(1e-4);
    let ones = Tensor::ones_like(&max_r);
    let scale = (max_r.reciprocal() * target_f_ratio).where_self(&max_r.gt(trigger_f_ratio), &ones);
    let k_p = k.copy();
    let fx_new = k.select(-2, 0).select(-1, 0) * &scale;
    let fy_new = k.select(-2, 1).select(-1, 1) * &scale;
    let _ = k_p.select(-2, 0).select(-1, 0).copy_(&fx_new);
    let _ = k_p.select(-2, 1).select(-1, 1).copy_(&fy_new);
    k_p
}

pub fn crop_pinhole_camera(
    k: &Tensor,        // [..., 3, 3]
    res: &Tensor,      // [..., 2]
    norm_box: &Tensor, // [..., 4] (u0, v0, u1, v1)
) -> (Tensor, Tensor, Tensor) {
    let u0 = norm_box.select(-1, 0);
    let v0 = norm_box.select(-1, 1);
    let u1 = norm_box.select(-1, 2);
    let v1 = norm_box.select(-1, 3);
    let w = res.select(-1, 0);
    let h = res.select(-1, 1);
    let k_c = k.copy();
    let cx_new = k.select(-2, 0).select(-1, 2) - &u0 * &w;
    let cy_new = k.select(-2, 1).select(-1, 2) - &v0 * &h;
    let _ = k_c.select(-2, 0).select(-1, 2).copy_(&cx_new);
    let _ = k_c.select(-2, 1).select(-1, 2).copy_(&cy_new);
    let res_c = Tensor::stack(&[(u1 - u0) * &w, (v1 - v0) * &h], -1);
    let fx = k_c.select(-2, 0).select(-1, 0).clamp_min(1e-6);
    let fy = k_c.select(-2, 1).select(-1, 1).clamp_min(1e-6);
    let cx = k_c.select(-2, 0).select(-1, 2);
    let cy = k_c.select(-2, 1).select(-1, 2);
    let ray_bounds = Tensor::stack(
        &[
            -&cx / &fx,
            (res_c.select(-1, 0) - &cx) / &fx,
            -&cy / &fy,
            (res_c.select(-1, 1) - &cy) / &fy,
        ],
        -1,
    );
    (k_c, res_c, ray_bounds)
}

pub fn crop_calibrated_depth(
    pred_z_p1: &Tensor,  // [T, V, 1, H, W]
    pred_cz_p1: &Tensor, // [T, V, 1, H, W]
    pred_fg_p1: &Tensor, // [T, V, 1, H, W]
    norm_boxes: &Tensor, // [T, V, 4]
    fg_thresh: f64,
) -> (Tensor, Tensor) {
    let s = pred_z_p1.size();
    let (t_len, v_len, h, w) = (s[0], s[1], s[3], s[4]);
    let dev = pred_z_p1.device();
    let kind = pred_z_p1.kind();
    let n = t_len * v_len;

    let ys = (Tensor::arange(h, (kind, dev)) + 0.5) / (h as f64);
    let xs = (Tensor::arange(w, (kind, dev)) + 0.5) / (w as f64);
    let mg = Tensor::meshgrid_indexing(&[ys, xs], "ij");
    let yy = &mg[0];
    let xx = &mg[1];

    let boxes = norm_boxes.to_device(dev).to_kind(kind).reshape([n, 4]);
    let u0 = boxes.narrow(1, 0, 1).unsqueeze(-1);
    let v0 = boxes.narrow(1, 1, 1).unsqueeze(-1);
    let u1 = boxes.narrow(1, 2, 1).unsqueeze(-1);
    let v1 = boxes.narrow(1, 3, 1).unsqueeze(-1);
    let u_orig = &u0 + xx.unsqueeze(0) * (&u1 - &u0);
    let v_orig = &v0 + yy.unsqueeze(0) * (&v1 - &v0);
    let grid = Tensor::stack(&[u_orig * 2.0 - 1.0, v_orig * 2.0 - 1.0], -1);

    let z1 = pred_z_p1.reshape([n, 1, h, w]);
    let cz1 = pred_cz_p1.reshape([n, 1, h, w]);
    let fg1 = pred_fg_p1.reshape([n, 1, h, w]);
    let w1 = fg1.gt(fg_thresh).to_kind(kind) * &fg1;

    let w_sum = w1
        .sum_dim_intlist([-2i64, -1].as_slice(), true, None)
        .clamp_min(1e-4);
    let z_fb = (&z1 * &w1).sum_dim_intlist([-2i64, -1].as_slice(), true, None) / &w_sum;
    let cz_fb = (&cz1 * &w1).sum_dim_intlist([-2i64, -1].as_slice(), true, None) / &w_sum;

    let w_crop = w1.grid_sampler(&grid, 0, 0, false);
    let z_num = (&z1 * &w1).grid_sampler(&grid, 0, 0, false);
    let cz_num = (&cz1 * &w1).grid_sampler(&grid, 0, 0, false);
    let valid = w_crop.gt(1e-3);
    let denom = w_crop.clamp_min(1e-3);
    let z_out = (z_num / &denom).where_self(&valid, &z_fb);
    let cz_out = (cz_num / &denom).where_self(&valid, &cz_fb);
    (
        z_out.reshape([t_len, v_len, 1, h, w]),
        cz_out.reshape([t_len, v_len, 1, h, w]),
    )
}

fn load_rgb_tensor(path: &Path, img_size: i64, device: Device) -> Result<Tensor, String> {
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

fn load_rgb_full_hwc(path: &Path, device: Device) -> Result<Tensor, String> {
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

fn load_cropped_rgb_clip(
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
            let ix0 = ((u0 as f64 * w_im as f64).round() as i64)
                .clamp(0, (w_im as i64 - 2).max(0)) as u32;
            let iy0 = ((v0 as f64 * h_im as f64).round() as i64)
                .clamp(0, (h_im as i64 - 2).max(0)) as u32;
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
                        if x < min_x { min_x = x; }
                        if x > max_x { max_x = x; }
                        if y < min_y { min_y = y; }
                        if y > max_y { max_y = y; }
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
            roi_orig[idx] = [pu0 + su0 * pw, pv0 + sv0 * ph, pu0 + su1 * pw, pv0 + sv1 * ph];
        }
    }
    (roi_orig, roi_active)
}

fn tensor_quantile_f64(t: &Tensor, q: f64) -> f64 {
    let qt = Tensor::from_slice(&[q as f32]).to_device(t.device());
    t.to_kind(Kind::Float)
        .quantile(&qt, None, false, "linear")
        .double_value(&[0])
}

fn compute_distal_cascade_roi_boxes(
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
    let (xy, _) = project_points(posed_verts, w2c, k); // [T, V_u, V, 2]
    let xy_sel = xy.index_select(2, &v_idx); // [T, V_u, Vs, 2]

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
            let side = ((u1 - u0).max(v1 - v0).max(0.05) * (1.0 + 2.0 * margin))
                .clamp(min_side, max_side);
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

// ---------------------------------------------------------------------------
// Canonical motion asset & paired-frame manifest I/O
// ---------------------------------------------------------------------------

pub struct CanonTokens {
    pub canon_rgb: Tensor,     // [1, C, 3, H, W] ImageNet-normalized
    pub canon_nocs: Tensor,    // [1, C, 3, G, G]
    pub canon_z_rel: Tensor,   // [1, C, 1, G, G]
    pub canon_mask: Tensor,    // [1, C, 1, G, G]
    pub canon_plucker: Tensor, // [1, C, 6, G, G]
}

pub struct MotionCanonical {
    pub doc: Value,
    pub rig: PreparedNocsRig,
    pub joint_names: Vec<String>,
    pub rig_signature: String,
    pub tokens: CanonTokens,
    pub mirrored: Option<CanonTokens>,
    pub canon_w2c: Tensor,     // [1, 2, 4, 4]
    pub canon_k: Tensor,       // [1, 2, 3, 3]
    pub canon_res: Tensor,     // [1, 2, 2]
    pub rgb_paths: [PathBuf; 2],
}

fn parse_f32_flat(v: &Value, expected: usize, label: &str) -> Result<Vec<f32>, String> {
    fn rec(v: &Value, out: &mut Vec<f32>) -> Result<(), String> {
        if let Some(f) = v.as_f64() {
            out.push(f as f32);
            return Ok(());
        }
        if let Some(arr) = v.as_array() {
            for item in arr {
                rec(item, out)?;
            }
            return Ok(());
        }
        Err(format!("expected numeric value, got {v}"))
    }
    let mut out = Vec::with_capacity(expected);
    rec(v, &mut out)?;
    if out.len() != expected {
        return Err(format!("{label}: expected {expected} floats, got {}", out.len()));
    }
    Ok(out)
}

pub fn load_motion_canonical(
    canonical_json: &Path,
    img_size: i64,
    out_size: i64,
    device: Device,
) -> Result<MotionCanonical, String> {
    let _ng = tch::no_grad_guard();
    let base_dir = canonical_json.parent().unwrap_or_else(|| Path::new("."));
    let raw = std::fs::read_to_string(canonical_json)
        .map_err(|e| format!("read {}: {e}", canonical_json.display()))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", canonical_json.display()))?;
    let rig_meta_v = &doc["rig"];
    let asset_id = rig_meta_v["asset_id"]
        .as_str()
        .unwrap_or("motion-rig")
        .to_owned();
    let node_parents: Vec<i64> = rig_meta_v["node_parents"]
        .as_array()
        .ok_or("canonical.json missing rig.node_parents")?
        .iter()
        .map(|v| v.as_i64().unwrap_or(-1))
        .collect();
    let joint_nodes: Vec<i64> = rig_meta_v["joint_nodes"]
        .as_array()
        .ok_or("canonical.json missing rig.joint_nodes")?
        .iter()
        .map(|v| v.as_i64().unwrap_or(0))
        .collect();
    let joint_names: Vec<String> = rig_meta_v["joint_names"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("").to_owned())
                .collect()
        })
        .unwrap_or_default();
    let rig_signature = doc["rig_signature"].as_str().unwrap_or("").to_owned();

    let npz_raw = doc["arrays"]["path"]
        .as_str()
        .ok_or("canonical.json missing arrays.path")?;
    let npz_path = resolve_relative(base_dir, npz_raw);
    let mut z = open_zip_mem(&npz_path)?;
    let mut scratch = Vec::with_capacity(256 * 1024);
    let verts_arr = read_npz_array(&mut z, "vertices", &mut scratch)?;
    let faces_arr = read_npz_array(&mut z, "faces", &mut scratch)?;
    let rest_local_arr = read_npz_array(&mut z, "rest_local", &mut scratch)?;
    let inv_bind_arr = read_npz_array(&mut z, "inverse_bind", &mut scratch)?;
    let skin_idx_arr = read_npz_array(&mut z, "skin_indices", &mut scratch)?;
    let skin_w_arr = read_npz_array(&mut z, "skin_weights", &mut scratch)?;

    let verts = verts_arr.to_f32_vec();
    let num_verts = verts_arr.shape[0] as i64;
    let faces = faces_arr.to_i32_vec();
    let num_faces = faces_arr.shape[0] as i64;
    let num_nodes = rest_local_arr.shape[0] as i64;
    let num_joints = inv_bind_arr.shape[0] as i64;
    let skin_k = *skin_idx_arr.shape.get(1).unwrap_or(&1) as i64;

    let mut vmin = [f32::INFINITY; 3];
    let mut vmax = [f32::NEG_INFINITY; 3];
    for v in 0..(num_verts as usize) {
        for c in 0..3 {
            let x = verts[v * 3 + c];
            if x < vmin[c] { vmin[c] = x; }
            if x > vmax[c] { vmax[c] = x; }
        }
    }
    let g_scale = ((vmax[0] - vmin[0]).powi(2)
        + (vmax[1] - vmin[1]).powi(2)
        + (vmax[2] - vmin[2]).powi(2))
    .sqrt()
    .max(1e-4);

    let mut c_w2c_v = Vec::with_capacity(32);
    let mut c_k_v = Vec::with_capacity(18);
    let mut c_res_v = Vec::with_capacity(4);
    for v in VIEWS {
        c_w2c_v.extend(parse_f32_flat(
            &doc["cameras"][v]["world_to_camera_cv"],
            16,
            "canonical w2c",
        )?);
        c_k_v.extend(parse_f32_flat(
            &doc["cameras"][v]["intrinsics"],
            9,
            "canonical K",
        )?);
        c_res_v.extend(parse_f32_flat(
            &doc["cameras"][v]["resolution"],
            2,
            "canonical res",
        )?);
    }

    let can_data = CanonicalCpuData {
        vertices: verts,
        num_verts,
        faces,
        num_faces,
        rest_local: rest_local_arr.to_f32_vec(),
        num_nodes,
        inverse_bind: inv_bind_arr.to_f32_vec(),
        num_joints,
        skin_indices: skin_idx_arr.to_i64_vec(),
        skin_weights: skin_w_arr.to_f32_vec(),
        skin_k,
        geometry_faces: (0..num_faces).collect(),
        geometry_bary: vec![1.0f32 / 3.0; (num_faces as usize) * 3],
        num_anchors: num_faces,
        geometry_scale: g_scale,
        c_w2c: c_w2c_v.clone(),
        c_k: c_k_v.clone(),
        c_res: c_res_v.clone(),
        c_near: vec![0.1, 0.1],
        c_far: vec![20.0, 20.0],
    };
    let meta = RigMeta {
        asset_id,
        node_parents,
        joint_nodes,
    };
    let rig = PreparedNocsRig::from_canonical(&can_data, &meta, device)?;

    let c_w2c = Tensor::from_slice(&c_w2c_v)
        .reshape([1, 2, 4, 4])
        .to_device(device);
    let c_k = Tensor::from_slice(&c_k_v)
        .reshape([1, 2, 3, 3])
        .to_device(device);
    let c_res = Tensor::from_slice(&c_res_v)
        .reshape([1, 2, 2])
        .to_device(device);
    let (c_near, c_far) = camera_near_far(&c_w2c, &rig.mesh_center, rig.mesh_scale);

    let grid_size = img_size / 16;
    let c_rast = rasterize_front_nocs_depth(
        &rig.vertices.unsqueeze(0),
        &rig.rest_nocs,
        &rig.faces,
        &c_w2c,
        &c_k,
        &c_res,
        &c_near,
        &c_far,
        rig.mesh_scale,
        out_size,
        None,
        true,
        0.35,
    )?;
    let (cn_p, cz_p, cm_p) = fill_canonical_patch_geometry(
        &c_rast.nocs,
        &c_rast.z_rel,
        &c_rast.valid,
        grid_size,
        6,
    );
    let c_plk = compute_plucker_rays(
        &c_w2c,
        &clamp_plucker_k(&c_k, &c_res, 2.5, 1.5),
        &c_res,
        grid_size,
    );

    let front_path = resolve_relative(
        base_dir,
        doc["rgb"]["front"]["path"]
            .as_str()
            .ok_or("canonical.json missing rgb.front.path")?,
    );
    let side_path = resolve_relative(
        base_dir,
        doc["rgb"]["side"]["path"]
            .as_str()
            .ok_or("canonical.json missing rgb.side.path")?,
    );
    let c_rgb_raw = Tensor::stack(
        &[
            load_rgb_tensor(&front_path, img_size, device)?,
            load_rgb_tensor(&side_path, img_size, device)?,
        ],
        0,
    )
    .unsqueeze(0);
    let c_rgb = normalize_imagenet(&c_rgb_raw);

    let mirrored = if needs_stereo_x_mirror(&c_w2c) {
        let (cm_w2c, cm_k) = mirror_world_x_camera(&c_w2c, &c_k, &c_res);
        let cn_mir = cn_p.flip([-1]).copy();
        let neg_x = -cn_mir.select(2, 0);
        let _ = cn_mir.select(2, 0).copy_(&neg_x);
        Some(CanonTokens {
            canon_rgb: c_rgb.flip([-1]).contiguous(),
            canon_nocs: cn_mir.contiguous(),
            canon_z_rel: cz_p.flip([-1]).contiguous(),
            canon_mask: cm_p.flip([-1]).contiguous(),
            canon_plucker: compute_plucker_rays(
                &cm_w2c,
                &clamp_plucker_k(&cm_k, &c_res, 2.5, 1.5),
                &c_res,
                grid_size,
            ),
        })
    } else {
        None
    };

    Ok(MotionCanonical {
        doc,
        rig,
        joint_names,
        rig_signature,
        tokens: CanonTokens {
            canon_rgb: c_rgb,
            canon_nocs: cn_p,
            canon_z_rel: cz_p,
            canon_mask: cm_p,
            canon_plucker: c_plk,
        },
        mirrored,
        canon_w2c: c_w2c,
        canon_k: c_k,
        canon_res: c_res,
        rgb_paths: [front_path, side_path],
    })
}

#[derive(Clone, Debug)]
pub struct CameraData {
    pub w2c: [f32; 16],
    pub k: [f32; 9],
    pub res: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct FrameView {
    pub image: PathBuf,
    pub camera: CameraData,
}

#[derive(Clone, Debug)]
pub struct PairedFrame {
    pub id: String,
    pub motion: String,
    pub timestamp: f64,
    pub views: BTreeMap<String, FrameView>,
}

fn parse_camera_val(v: &Value) -> Result<CameraData, String> {
    let w2c_v = parse_f32_flat(&v["world_to_camera_cv"], 16, "camera.world_to_camera_cv")?;
    let k_v = parse_f32_flat(&v["intrinsics"], 9, "camera.intrinsics")?;
    let res_v = parse_f32_flat(&v["resolution"], 2, "camera.resolution")?;
    let mut w2c = [0.0f32; 16];
    let mut k = [0.0f32; 9];
    let mut res = [0.0f32; 2];
    w2c.copy_from_slice(&w2c_v);
    k.copy_from_slice(&k_v);
    res.copy_from_slice(&res_v);
    Ok(CameraData { w2c, k, res })
}

pub fn read_paired_frames(manifest_path: &Path, image_root: &Path) -> Result<Vec<PairedFrame>, String> {
    let raw = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
    let img_root = image_root;

    if let Some(arr) = doc.get("frames").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for f in arr {
            let mut views = BTreeMap::new();
            for v in VIEWS {
                if let Some(vv) = f["views"].get(v) {
                    let rel = vv["image"].as_str().ok_or("frame view missing image")?;
                    views.insert(
                        v.to_owned(),
                        FrameView {
                            image: img_root.join(rel),
                            camera: parse_camera_val(&vv["camera"])?,
                        },
                    );
                }
            }
            out.push(PairedFrame {
                id: f["id"].as_str().unwrap_or("").to_owned(),
                motion: f["motion"].as_str().unwrap_or("clip").to_owned(),
                timestamp: f["timestamp"].as_f64().unwrap_or(0.0),
                views,
            });
        }
        return Ok(out);
    }

    if let Some(records) = doc.get("records").and_then(Value::as_array) {
        let mut order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, PairedFrame> = BTreeMap::new();
        for rec in records {
            let fid = rec
                .get("frame_id")
                .or_else(|| rec.get("pose_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if !grouped.contains_key(&fid) {
                order.push(fid.clone());
                grouped.insert(
                    fid.clone(),
                    PairedFrame {
                        id: fid.clone(),
                        motion: rec["motion_family_id"]
                            .as_str()
                            .unwrap_or("clip")
                            .to_owned(),
                        timestamp: rec["timestamp_seconds"].as_f64().unwrap_or(0.0),
                        views: BTreeMap::new(),
                    },
                );
            }
            let v = rec["view"].as_str().ok_or("record missing view")?.to_owned();
            let rel = rec["image"].as_str().ok_or("record missing image")?;
            grouped.get_mut(&fid).unwrap().views.insert(
                v,
                FrameView {
                    image: img_root.join(rel),
                    camera: parse_camera_val(&rec["camera"])?,
                },
            );
        }
        return Ok(order
            .into_iter()
            .filter_map(|fid| grouped.remove(&fid))
            .collect());
    }

    Err(format!(
        "Manifest {} has neither 'frames' nor 'records'",
        manifest_path.display()
    ))
}

// ---------------------------------------------------------------------------
// Vertex albedo baking & Stage-2 posed canonical rendering
// ---------------------------------------------------------------------------

pub fn bake_vertex_albedo_from_canonical(
    canonical: &MotionCanonical,
    bake_res: i64,
    diffuse_steps: usize,
) -> Result<(Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let rig = &canonical.rig;
    let dev = rig.vertices.device();
    let verts = &rig.vertices; // [V, 3]
    let faces_l = rig.faces.to_kind(Kind::Int64);
    let n_v = verts.size()[0];

    // Smooth rest vertex normals
    let v0 = verts.index_select(0, &faces_l.select(1, 0));
    let v1 = verts.index_select(0, &faces_l.select(1, 1));
    let v2 = verts.index_select(0, &faces_l.select(1, 2));
    let f_norm = (&v1 - &v0).linalg_cross(&(&v2 - &v0), -1);
    let mut vn = Tensor::zeros_like(verts);
    for c in 0..3i64 {
        let _ = vn.index_add_(0, &faces_l.select(1, c), &f_norm);
    }
    let vn = &vn
        / vn.linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-6);

    let (c_near, c_far) = camera_near_far(&canonical.canon_w2c, &rig.mesh_center, rig.mesh_scale);
    let rast_c = rasterize_front_nocs_depth(
        &verts.unsqueeze(0),
        &rig.rest_nocs,
        &rig.faces,
        &canonical.canon_w2c,
        &canonical.canon_k,
        &canonical.canon_res,
        &c_near,
        &c_far,
        rig.mesh_scale,
        bake_res,
        None,
        false,
        0.0,
    )?;
    let z_front = rast_c.z_abs.select(0, 0); // [2, 1, H, W]
    let valid_front = rast_c.valid.select(0, 0); // [2, 1, H, W]

    let mut rgb_sum = Tensor::zeros_like(verts);
    let mut w_sum = Tensor::zeros([n_v, 1], (Kind::Float, dev));
    let mut bgs = Vec::with_capacity(2);

    for vi in 0..2i64 {
        let arr = load_rgb_full_hwc(&canonical.rgb_paths[vi as usize], dev)?; // [H, W, 3]
        let h_im = arr.size()[0];
        let top = arr.narrow(0, 0, 8.min(h_im)).reshape([-1, 3]);
        let bot = arr
            .narrow(0, (h_im - 8).max(0), 8.min(h_im))
            .reshape([-1, 3]);
        let border = Tensor::cat(&[&top, &bot], 0);
        let (bg_med, _) = border.median_dim(0, false);
        bgs.push(bg_med);
        let img_chw = arr.permute([2, 0, 1]).unsqueeze(0).contiguous();

        let w2c = canonical.canon_w2c.select(0, 0).select(0, vi);
        let k = canonical.canon_k.select(0, 0).select(0, vi);
        let res = canonical.canon_res.select(0, 0).select(0, vi);

        let r_mat = w2c.narrow(0, 0, 3).narrow(1, 0, 3);
        let t_vec = w2c.narrow(0, 0, 3).select(1, 3);
        let p_cam = verts.matmul(&r_mat.transpose(0, 1)) + t_vec;
        let n_cam = vn.matmul(&r_mat.transpose(0, 1));
        let facing = (-n_cam.select(1, 2)).clamp_min(0.0);
        let px = p_cam.matmul(&k.transpose(0, 1));
        let z_safe = p_cam.select(1, 2).clamp_min(1e-4);
        let u = px.select(1, 0) / &z_safe;
        let v = px.select(1, 1) / &z_safe;
        let u_ndc = u / res.select(0, 0) * 2.0 - 1.0;
        let v_ndc = v / res.select(0, 1) * 2.0 - 1.0;
        let in_view = u_ndc
            .abs()
            .le(0.99)
            .logical_and(&v_ndc.abs().le(0.99))
            .logical_and(&p_cam.select(1, 2).gt(0.05));

        let grid = Tensor::stack(&[&u_ndc, &v_ndc], -1)
            .unsqueeze(0)
            .unsqueeze(0); // [1, 1, V, 2]
        let samp = img_chw
            .grid_sampler(&grid, 0, 1, false)
            .select(0, 0)
            .select(1, 0)
            .transpose(0, 1); // [V, 3]
        let z_samp = z_front
            .narrow(0, vi, 1)
            .grid_sampler(&grid, 1, 0, false)
            .select(0, 0)
            .select(0, 0)
            .select(0, 0);
        let v_samp = valid_front
            .narrow(0, vi, 1)
            .grid_sampler(&grid, 1, 0, false)
            .select(0, 0)
            .select(0, 0)
            .select(0, 0)
            .gt(0.5);
        let vis = in_view
            .logical_and(&v_samp)
            .logical_and(&(p_cam.select(1, 2) - z_samp).abs().le(0.04 * rig.mesh_scale))
            .logical_and(&facing.gt(0.08));
        let w = facing
            .square()
            .where_self(&vis, &Tensor::zeros_like(&facing))
            .unsqueeze(-1);
        rgb_sum = rgb_sum + samp * &w;
        w_sum = w_sum + w;
    }

    let known = w_sum.select(1, 0).gt(1e-4);
    let mut albedo = (rgb_sum / w_sum.clamp_min(1e-4)).where_self(
        &known.unsqueeze(-1),
        &Tensor::full([n_v, 3], 0.5, (Kind::Float, dev)),
    );

    if known.logical_not().any().int64_value(&[]) > 0 {
        let f0 = faces_l.select(1, 0);
        let f1 = faces_l.select(1, 1);
        let f2 = faces_l.select(1, 2);
        let src_e = Tensor::cat(&[&f0, &f1, &f2, &f1, &f2, &f0], 0);
        let dst_e = Tensor::cat(&[&f1, &f2, &f0, &f0, &f1, &f2], 0);
        let mut known_f = known.to_kind(Kind::Float).unsqueeze(-1);
        for _ in 0..diffuse_steps {
            if known_f.select(1, 0).gt(0.5).all().int64_value(&[]) > 0 {
                break;
            }
            let mut nb_rgb = Tensor::zeros_like(&albedo);
            let mut nb_w = Tensor::zeros([n_v, 1], (Kind::Float, dev));
            let _ = nb_rgb.index_add_(
                0,
                &dst_e,
                &(albedo.index_select(0, &src_e) * known_f.index_select(0, &src_e)),
            );
            let _ = nb_w.index_add_(0, &dst_e, &known_f.index_select(0, &src_e));
            let upd = known_f
                .select(1, 0)
                .lt(0.5)
                .logical_and(&nb_w.select(1, 0).gt(1e-4));
            albedo = (nb_rgb / nb_w.clamp_min(1e-4)).where_self(&upd.unsqueeze(-1), &albedo);
            known_f = Tensor::ones_like(&known_f).where_self(&upd.unsqueeze(-1), &known_f);
        }
    }

    let bg_color = Tensor::stack(&bgs, 0).mean_dim([0i64].as_slice(), false, None);
    Ok((albedo.clamp(0.0, 1.0), bg_color.clamp(0.0, 1.0)))
}

#[allow(clippy::too_many_arguments)]
fn render_posed_canonical_frame(
    rig: &PreparedNocsRig,
    posed_verts_1: &Tensor, // [1, V, 3]
    vertex_rgb: &Tensor,    // [V, 3]
    bg_rgb: &Tensor,        // [3]
    w2c_1: &Tensor,         // [1, C, 4, 4]
    k_1: &Tensor,           // [1, C, 3, 3]
    res_1: &Tensor,         // [1, C, 2]
    near_1: &Tensor,        // [1, C]
    far_1: &Tensor,         // [1, C]
    img_size: i64,
    out_size: i64,
    shade_strength: f64,
) -> Result<CanonTokens, String> {
    let _ng = tch::no_grad_guard();
    let dev = posed_verts_1.device();
    let c = w2c_1.size()[1];
    let fl = rig.faces.to_kind(Kind::Int64);
    let v = posed_verts_1.select(0, 0);
    let fn_v = (v.index_select(0, &fl.select(1, 1)) - v.index_select(0, &fl.select(1, 0)))
        .linalg_cross(
            &(v.index_select(0, &fl.select(1, 2)) - v.index_select(0, &fl.select(1, 0))),
            -1,
        );
    let mut vn = Tensor::zeros_like(&v);
    for ci in 0..3i64 {
        let _ = vn.index_add_(0, &fl.select(1, ci), &fn_v);
    }
    let vn = &vn
        / vn.linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-6);

    let r_cam = w2c_1.select(0, 0).narrow(1, 0, 3).narrow(2, 0, 3); // [C, 3, 3]
    let n_cam = vn
        .unsqueeze(0)
        .expand([c, vn.size()[0], 3], false)
        .matmul(&r_cam.transpose(-1, -2)); // [C, V, 3]
    let l_raw = Tensor::from_slice(&[0.15f32, -0.35, -0.92]).to_device(dev);
    let l_dir = &l_raw / l_raw.linalg_norm(2.0, [-1i64].as_slice(), false, None).clamp_min(1e-6);
    let ndotl = (n_cam * l_dir.view([1, 1, 3]))
        .sum_dim_intlist([-1i64].as_slice(), false, None)
        .clamp(0.0, 1.0);
    let shade = (1.0 - shade_strength) + (1.3 * shade_strength) * ndotl; // [C, V]
    let v_col = (vertex_rgb.unsqueeze(0) * shade.unsqueeze(-1))
        .clamp(0.0, 1.0)
        .unsqueeze(0)
        .contiguous(); // [1, C, V, 3]

    let (rgb_chw, _) = rasterize_mesh_rgb(
        posed_verts_1,
        &v_col,
        bg_rgb,
        &rig.faces,
        w2c_1,
        k_1,
        res_1,
        near_1,
        far_1,
        img_size,
        true,
        false,
    )?;
    let r_geo = rasterize_front_nocs_depth(
        posed_verts_1,
        &rig.rest_nocs,
        &rig.faces,
        w2c_1,
        k_1,
        res_1,
        near_1,
        far_1,
        rig.mesh_scale,
        out_size,
        None,
        false,
        0.0,
    )?;
    let grid_size = img_size / 16;
    let (cn_p, cz_p, cm_p) = fill_canonical_patch_geometry(
        &r_geo.nocs,
        &r_geo.z_rel,
        &r_geo.valid,
        grid_size,
        6,
    );
    let c_plk = compute_plucker_rays(
        w2c_1,
        &clamp_plucker_k(k_1, res_1, 2.5, 1.5),
        res_1,
        grid_size,
    );
    Ok(CanonTokens {
        canon_rgb: normalize_imagenet(&rgb_chw),
        canon_nocs: cn_p,
        canon_z_rel: cz_p,
        canon_mask: cm_p,
        canon_plucker: c_plk,
    })
}

// ---------------------------------------------------------------------------
// Neural clip NOCS prediction + sliding-window V-JEPA/temporal + mirror eq.
// ---------------------------------------------------------------------------

struct PriorCapture {
    q_tokens: Tensor,   // [T, V_u*G*G, D]
    q_plk: Tensor,      // [T, V_u, 6, G, G]
    pred_nocs: Tensor,  // [T, V_u, 3, S, S]
    pred_z: Tensor,     // [T, V_u, 1, S, S]
    pred_fg: Tensor,    // [T, V_u, 1, S, S]
    do_x_mirror: bool,
}

struct ClipPredOut {
    pred_nocs: Tensor,
    pred_z: Tensor,
    pred_cn: Tensor,
    pred_cz: Tensor,
    pred_fg: Tensor,
    vj_c: Option<Tensor>,
    prior_cap: Option<PriorCapture>,
}

#[allow(clippy::too_many_arguments)]
fn predict_clip_nocs(
    model: &NocsPoseNet,
    canonical: &MotionCanonical,
    q_imgs_all: &Tensor, // [T, V_u, 3, H, W] in [0, 1]
    w2c_all: &Tensor,    // [T, V_u, 4, 4]
    k_all: &Tensor,      // [T, V_u, 3, 3]
    res_all: &Tensor,    // [T, V_u, 2]
    batch_size: i64,
    monocular: bool,
    vj_c_cached: Option<&Tensor>,
    want_tokens: bool,
) -> Result<ClipPredOut, String> {
    let _ng = tch::no_grad_guard();
    let dev = q_imgs_all.device();
    let s = q_imgs_all.size();
    let (t_len, v_u, img_size) = (s[0], s[1], s[3]);
    let out_size = model.cfg.out_size;
    let grid_size = img_size / 16;

    let do_x_mirror = !monocular && v_u == 2 && needs_stereo_x_mirror(&w2c_all.narrow(0, 0, 1));
    let can_eff = if do_x_mirror {
        canonical.mirrored.as_ref().unwrap_or(&canonical.tokens)
    } else {
        &canonical.tokens
    };
    let (q_imgs_eff, w2c_eff, k_eff) = if do_x_mirror {
        let (wm, km) = mirror_world_x_camera(w2c_all, k_all, res_all);
        (q_imgs_all.flip([-1]).contiguous(), wm, km)
    } else {
        (
            q_imgs_all.shallow_clone(),
            w2c_all.shallow_clone(),
            k_all.shallow_clone(),
        )
    };

    let q_rgb_clip = normalize_imagenet(&q_imgs_eff);
    let q_plk_clip = compute_plucker_rays(
        &w2c_eff,
        &clamp_plucker_k(&k_eff, res_all, 2.5, 1.5),
        res_all,
        grid_size,
    );
    if monocular {
        let _ = q_plk_clip.narrow(2, 3, 3).zero_();
    }

    let mut vj_c_out: Option<Tensor> = vj_c_cached.map(Tensor::shallow_clone);
    let mut q_tok_all: Option<Tensor> = None;

    let (mut pred_nocs, mut pred_z, mut pred_cn, mut pred_cz, mut pred_fg) =
        if model.cfg.use_vjepa_v5 {
            let vj_enc = model
                .vjepa
                .as_ref()
                .ok_or("v5 NocsPoseNet requires V-JEPA encoder")?;
            let (vj_win, vj_stride) = if img_size >= 512 { (8i64, 4i64) } else { (16, 8) };
            // encode_clip_taps_per_frame expects [V, T, 3, H, W]
            let vj_clip = vj_enc.encode_clip_taps_per_frame(
                &q_rgb_clip.transpose(0, 1).contiguous(),
                &model.cfg.vjepa_taps,
                vj_win,
                vj_stride,
            )?; // [T, V_u, G, G, D_v]
            if vj_c_out.is_none() {
                let cc = can_eff.canon_rgb.size()[1];
                let vc = vj_enc.forward_taps_concat(
                    &can_eff.canon_rgb.reshape([cc, 3, img_size, img_size]),
                    &model.cfg.vjepa_taps,
                )?;
                vj_c_out = Some(vc);
            }
            let vj_c_ref = vj_c_out.as_ref();

            if model.cfg.use_temporal && t_len > 1 {
                let (win, stride) = if img_size >= 512 { (8i64, 4i64) } else { (16, 8) };
                let pn_acc = Tensor::zeros([t_len, v_u, 3, out_size, out_size], (Kind::Float, dev));
                let pz_acc = Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
                let pcn_acc =
                    Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
                let pcz_acc =
                    Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
                let pfg_acc =
                    Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
                let qt_acc = if want_tokens {
                    Some(Tensor::zeros(
                        [t_len, v_u * grid_size * grid_size, model.cfg.hidden_dim],
                        (Kind::Float, dev),
                    ))
                } else {
                    None
                };
                let counts = Tensor::zeros([t_len, 1, 1, 1, 1], (Kind::Float, dev));
                let mut s_i = 0i64;
                while s_i < t_len {
                    let mut e_i = (s_i + win).min(t_len);
                    if e_i - s_i < 4 && s_i > 0 {
                        s_i = (t_len - win).max(0);
                        e_i = t_len;
                    }
                    let b = e_i - s_i;
                    let out = model.forward_v5_full(
                        &q_rgb_clip.narrow(0, s_i, b),
                        &can_eff.canon_rgb,
                        &can_eff.canon_nocs,
                        &can_eff.canon_z_rel,
                        &can_eff.canon_mask,
                        &q_plk_clip.narrow(0, s_i, b),
                        &can_eff.canon_plucker,
                        b,
                        Some(&vj_clip.narrow(0, s_i, b)),
                        vj_c_ref,
                        false,
                        true,
                        want_tokens,
                    )?;
                    let _ = pn_acc
                        .narrow(0, s_i, b)
                        .g_add_(&out.nocs.to_kind(Kind::Float));
                    let _ = pz_acc
                        .narrow(0, s_i, b)
                        .g_add_(&out.z_rel.to_kind(Kind::Float));
                    let _ = pcn_acc
                        .narrow(0, s_i, b)
                        .g_add_(&out.conf_nocs.to_kind(Kind::Float));
                    let _ = pcz_acc
                        .narrow(0, s_i, b)
                        .g_add_(&out.conf_z.to_kind(Kind::Float));
                    let _ = pfg_acc
                        .narrow(0, s_i, b)
                        .g_add_(&out.fg_prob.to_kind(Kind::Float));
                    if let (Some(qta), Some(qt)) = (&qt_acc, &out.q_tokens) {
                        let _ = qta.narrow(0, s_i, b).g_add_(&qt.to_kind(Kind::Float));
                    }
                    let _ = counts.narrow(0, s_i, b).g_add_scalar_(1.0);
                    if e_i >= t_len {
                        break;
                    }
                    s_i += stride;
                }
                let denom = counts.clamp_min(1.0);
                let pn = pn_acc / &denom;
                let pz = pz_acc / &denom;
                let pcn = pcn_acc / &denom;
                let pcz = pcz_acc / &denom;
                let mut pfg = pfg_acc / &denom;
                if let Some(qta) = qt_acc {
                    q_tok_all = Some(qta / denom.reshape([t_len, 1, 1]));
                }
                let is_flat = q_imgs_all
                    .std_dim([2i64, 3, 4].as_slice(), true, true)
                    .lt(0.02);
                pfg = Tensor::zeros_like(&pfg).where_self(&is_flat, &pfg);
                (pn, pz, pcn, pcz, pfg)
            } else {
                let eff_bs = if img_size >= 512 {
                    batch_size.min(8)
                } else {
                    batch_size
                }
                .max(1);
                let (mut pnl, mut pzl, mut pcnl, mut pczl, mut pfgl, mut qtl) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut s_i = 0i64;
                while s_i < t_len {
                    let e_i = (s_i + eff_bs).min(t_len);
                    let b = e_i - s_i;
                    let out = model.forward_v5_full(
                        &q_rgb_clip.narrow(0, s_i, b),
                        &can_eff.canon_rgb,
                        &can_eff.canon_nocs,
                        &can_eff.canon_z_rel,
                        &can_eff.canon_mask,
                        &q_plk_clip.narrow(0, s_i, b),
                        &can_eff.canon_plucker,
                        b,
                        Some(&vj_clip.narrow(0, s_i, b)),
                        vj_c_ref,
                        false,
                        false,
                        want_tokens,
                    )?;
                    pnl.push(out.nocs.to_kind(Kind::Float));
                    pzl.push(out.z_rel.to_kind(Kind::Float));
                    pcnl.push(out.conf_nocs.to_kind(Kind::Float));
                    pczl.push(out.conf_z.to_kind(Kind::Float));
                    pfgl.push(out.fg_prob.to_kind(Kind::Float));
                    if let Some(qt) = out.q_tokens {
                        qtl.push(qt.to_kind(Kind::Float));
                    }
                    s_i = e_i;
                }
                if !qtl.is_empty() {
                    q_tok_all = Some(Tensor::cat(&qtl, 0));
                }
                (
                    Tensor::cat(&pnl, 0),
                    Tensor::cat(&pzl, 0),
                    Tensor::cat(&pcnl, 0),
                    Tensor::cat(&pczl, 0),
                    Tensor::cat(&pfgl, 0),
                )
            }
        } else {
            let eff_bs = batch_size.max(1);
            let (mut pnl, mut pzl, mut pcnl, mut pczl, mut pfgl, mut qtl) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut s_i = 0i64;
            while s_i < t_len {
                let e_i = (s_i + eff_bs).min(t_len);
                let b = e_i - s_i;
                let out = model.forward_v5_full(
                    &q_rgb_clip.narrow(0, s_i, b),
                    &can_eff.canon_rgb,
                    &can_eff.canon_nocs,
                    &can_eff.canon_z_rel,
                    &can_eff.canon_mask,
                    &q_plk_clip.narrow(0, s_i, b),
                    &can_eff.canon_plucker,
                    b,
                    None,
                    None,
                    false,
                    false,
                    want_tokens,
                )?;
                pnl.push(out.nocs.to_kind(Kind::Float));
                pzl.push(out.z_rel.to_kind(Kind::Float));
                pcnl.push(out.conf_nocs.to_kind(Kind::Float));
                pczl.push(out.conf_z.to_kind(Kind::Float));
                pfgl.push(out.fg_prob.to_kind(Kind::Float));
                if let Some(qt) = out.q_tokens {
                    qtl.push(qt.to_kind(Kind::Float));
                }
                s_i = e_i;
            }
            if !qtl.is_empty() {
                q_tok_all = Some(Tensor::cat(&qtl, 0));
            }
            (
                Tensor::cat(&pnl, 0),
                Tensor::cat(&pzl, 0),
                Tensor::cat(&pcnl, 0),
                Tensor::cat(&pczl, 0),
                Tensor::cat(&pfgl, 0),
            )
        };

    let prior_cap = q_tok_all.map(|qt| PriorCapture {
        q_tokens: qt,
        q_plk: q_plk_clip.shallow_clone(),
        pred_nocs: pred_nocs.shallow_clone(),
        pred_z: pred_z.shallow_clone(),
        pred_fg: pred_fg.shallow_clone(),
        do_x_mirror,
    });

    if do_x_mirror {
        pred_nocs = pred_nocs.flip([-1]).copy();
        let neg_x = -pred_nocs.select(2, 0);
        let _ = pred_nocs.select(2, 0).copy_(&neg_x);
        pred_z = pred_z.flip([-1]).contiguous();
        pred_cn = pred_cn.flip([-1]).contiguous();
        pred_cz = pred_cz.flip([-1]).contiguous();
        pred_fg = pred_fg.flip([-1]).contiguous();
    }

    Ok(ClipPredOut {
        pred_nocs,
        pred_z,
        pred_cn,
        pred_cz,
        pred_fg,
        vj_c: vj_c_out,
        prior_cap,
    })
}

// ---------------------------------------------------------------------------
// End-to-end paired sequence inference (Pass-1 + Pass-2 + P3 + Stage-2 Cascade + RTS)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct VideoInferConfig {
    pub batch_size: i64,
    pub monocular: bool,
    pub monocular_view: String,
    pub temporal: bool,
    pub solver_cfg: SolverConfig,
    pub auto_crop_zoom: bool,
    pub crop_zoom_min_factor: f32,
    pub local_roi_refine: bool,
    pub roi_min_gain: f32,
    pub cascade_refine: bool,
    pub cascade_min_source_px: i64,
    pub mono_cascade_refine: bool,
    pub mono_cascade_mode: String,
    pub seamless_loop: bool,
    pub extract_root_motion: bool,
    pub fps: f64,
}

impl Default for VideoInferConfig {
    fn default() -> Self {
        Self {
            batch_size: 16,
            monocular: false,
            monocular_view: "front".to_owned(),
            temporal: true,
            solver_cfg: SolverConfig::default(),
            auto_crop_zoom: true,
            crop_zoom_min_factor: 1.25,
            local_roi_refine: true,
            roi_min_gain: 1.45,
            cascade_refine: true,
            cascade_min_source_px: DEFAULT_CASCADE_MIN_SOURCE_PX,
            mono_cascade_refine: false,
            mono_cascade_mode: "full".to_owned(),
            seamless_loop: false,
            extract_root_motion: false,
            fps: 24.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CropZoomDiag {
    pub pass2_triggered: bool,
    pub pass2_mean_zoom: f64,
    pub pass3_triggered: bool,
    pub pass3_active_views: usize,
    pub cascade_triggered: bool,
    pub cascade_skipped_low_res: bool,
}

pub struct VideoInferResult {
    pub joint_rot: Tensor,    // [T, J, 3, 3]
    pub global_rot: Tensor,   // [T, 3, 3]
    pub global_trans: Tensor, // [T, 3]
    pub joints_3d: Tensor,    // [T, J, 3]
    pub joints_2d: Tensor,    // [T, 2, J, 2]
    pub sil_iou_mean: f64,
    pub sil_iou_p10: f64,
    pub sil_iou_ge_05_count: usize,
    pub rot_vel_deg_per_frame: f64,
    pub j3d_vel_cm_per_frame: f64,
    pub max_bone_length_drift_mm: f64,
    pub elapsed_seconds: f64,
    pub ms_per_frame: f64,
    pub frames: usize,
    pub crop_zoom_diag: CropZoomDiag,
    pub loop_window: Option<LoopWindow>,
    pub root_motion: Option<RootMotionStats>,
}

fn stack_frame_cameras(
    frames: &[PairedFrame],
    views: &[&str],
    device: Device,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let t_len = frames.len() as i64;
    let v_len = views.len() as i64;
    let mut w2c_v = Vec::with_capacity((t_len * v_len * 16) as usize);
    let mut k_v = Vec::with_capacity((t_len * v_len * 9) as usize);
    let mut res_v = Vec::with_capacity((t_len * v_len * 2) as usize);
    for fr in frames {
        for &v in views {
            let fv = fr
                .views
                .get(v)
                .ok_or_else(|| format!("frame '{}' missing view '{v}'", fr.id))?;
            w2c_v.extend_from_slice(&fv.camera.w2c);
            k_v.extend_from_slice(&fv.camera.k);
            res_v.extend_from_slice(&fv.camera.res);
        }
    }
    Ok((
        Tensor::from_slice(&w2c_v)
            .reshape([t_len, v_len, 4, 4])
            .to_device(device),
        Tensor::from_slice(&k_v)
            .reshape([t_len, v_len, 3, 3])
            .to_device(device),
        Tensor::from_slice(&res_v)
            .reshape([t_len, v_len, 2])
            .to_device(device),
    ))
}

pub fn infer_paired_sequence(
    model: &mut NocsPoseNet,
    canonical: &MotionCanonical,
    frames: &[PairedFrame],
    cfg: &VideoInferConfig,
    device: Device,
) -> Result<VideoInferResult, String> {
    let _ng = tch::no_grad_guard();
    model.eval();
    model.invalidate_caches();

    let rig = &canonical.rig;
    let dev = device;
    let img_size = model.cfg.img_size;
    let out_size = model.cfg.out_size;
    let t_len = frames.len() as i64;
    let t0 = Instant::now();

    let views_use: Vec<&str> = if cfg.monocular {
        vec![cfg.monocular_view.as_str()]
    } else {
        vec!["front", "side"]
    };
    let v_u = views_use.len();

    let (w2c_all, k_all, res_all) = stack_frame_cameras(frames, &views_use, device)?;
    let (near_all, far_all) = camera_near_far(&w2c_all, &rig.mesh_center, rig.mesh_scale);
    let (w2c_both, k_both, _res_both) = if frames[0].views.contains_key("front")
        && frames[0].views.contains_key("side")
    {
        stack_frame_cameras(frames, &VIEWS, device)?
    } else {
        (
            w2c_all.shallow_clone(),
            k_all.shallow_clone(),
            res_all.shallow_clone(),
        )
    };

    // Pass 1: full-frame RGB load & neural prediction
    let mut img_rows = Vec::with_capacity(frames.len());
    for fr in frames {
        let mut vs = Vec::with_capacity(v_u);
        for &v_name in &views_use {
            let fv = fr
                .views
                .get(v_name)
                .ok_or_else(|| format!("frame '{}' missing view '{v_name}'", fr.id))?;
            vs.push(load_rgb_tensor(&fv.image, img_size, device)?);
        }
        img_rows.push(Tensor::stack(&vs, 0));
    }
    let q_imgs_all = Tensor::stack(&img_rows, 0); // [T, V_u, 3, H, W]

    let use_jp = model.joint_prior.is_some()
        && (cfg.solver_cfg.joint_prior_rot_weight > 0.0
            || cfg.solver_cfg.joint_prior_pos_weight > 0.0);

    let p1 = predict_clip_nocs(
        model,
        canonical,
        &q_imgs_all,
        &w2c_all,
        &k_all,
        &res_all,
        cfg.batch_size,
        cfg.monocular,
        None,
        use_jp,
    )?;

    let pred_z_p1 = p1.pred_z.shallow_clone();
    let pred_cz_p1 = p1.pred_cz.shallow_clone();
    let pred_fg_p1 = p1.pred_fg.shallow_clone();
    let mut pred_nocs = p1.pred_nocs;
    let mut pred_z = p1.pred_z;
    let mut pred_cn = p1.pred_cn;
    let mut pred_cz = p1.pred_cz;
    let mut pred_fg = p1.pred_fg;
    let mut vj_c = p1.vj_c;
    let mut prior_cap = p1.prior_cap;
    let mut k_solve = k_all.shallow_clone();
    let mut res_solve = res_all.shallow_clone();
    let mut pass2_boxes = vec![[0.0f32, 0.0, 1.0, 1.0]; (t_len as usize) * v_u];
    let mut zoom_diag = CropZoomDiag {
        pass2_triggered: false,
        pass2_mean_zoom: 1.0,
        pass3_triggered: false,
        pass3_active_views: 0,
        cascade_triggered: false,
        cascade_skipped_low_res: false,
    };

    // Pass 2: dynamic foreground tight crop-zoom with Pass-1 calibrated depth gauge preservation
    if cfg.auto_crop_zoom && t_len >= 1 {
        let (p2_req, p2_zooms) = compute_fg_crop_boxes(&pred_fg, 0.35, 0.12, 5, 1.15);
        let max_z = p2_zooms.iter().copied().fold(1.0f32, f32::max);
        if max_z >= cfg.crop_zoom_min_factor {
            let (q_p2, p2_act) =
                load_cropped_rgb_clip(frames, &views_use, &p2_req, img_size, device)?;
            let p2_flat: Vec<f32> = p2_act.iter().flat_map(|b| b.iter().copied()).collect();
            let p2_t = Tensor::from_slice(&p2_flat)
                .reshape([t_len, v_u as i64, 4])
                .to_device(device);
            let (k_p2, res_p2, _) = crop_pinhole_camera(&k_all, &res_all, &p2_t);
            let p2 = predict_clip_nocs(
                model,
                canonical,
                &q_p2,
                &w2c_all,
                &k_p2,
                &res_p2,
                cfg.batch_size,
                cfg.monocular,
                vj_c.as_ref(),
                use_jp,
            )?;
            pred_nocs = p2.pred_nocs;
            pred_cn = p2.pred_cn;
            pred_fg = p2.pred_fg;
            vj_c = p2.vj_c;
            if p2.prior_cap.is_some() {
                prior_cap = p2.prior_cap;
            }
            let (z_c, cz_c) = crop_calibrated_depth(&pred_z_p1, &pred_cz_p1, &pred_fg_p1, &p2_t, 0.35);
            pred_z = z_c;
            pred_cz = cz_c;
            k_solve = k_p2;
            res_solve = res_p2;
            pass2_boxes = p2_act;
            zoom_diag.pass2_triggered = true;
            zoom_diag.pass2_mean_zoom =
                p2_zooms.iter().map(|&z| z as f64).sum::<f64>() / (p2_zooms.len().max(1) as f64);
        }
    }

    let mut corr = extract_correspondences(
        rig,
        &pred_nocs,
        &pred_z,
        &pred_cn,
        &pred_cz,
        &pred_fg,
        &w2c_all,
        &k_solve,
        &res_solve,
        &near_all,
        &far_all,
        cfg.solver_cfg,
    );

    let min_src_px = if res_all.numel() > 0 {
        res_all.min().double_value(&[])
    } else {
        0.0
    };
    let run_stereo_cascade = cfg.cascade_refine
        && !cfg.monocular
        && t_len >= 1
        && v_u == 2
        && min_src_px >= (cfg.cascade_min_source_px as f64);
    let run_mono_cascade = cfg.mono_cascade_refine
        && cfg.monocular
        && t_len >= 1
        && v_u == 1
        && (cfg.mono_cascade_mode == "full"
            || min_src_px >= (cfg.cascade_min_source_px as f64));
    let run_cascade = run_stereo_cascade || run_mono_cascade;
    zoom_diag.cascade_skipped_low_res =
        cfg.cascade_refine && !cfg.monocular && v_u == 2 && !run_stereo_cascade;

    // Pass 3: morphology-agnostic local core-mass ROI (skipped when Stage-2 Cascade runs)
    if cfg.local_roi_refine && !run_cascade && !cfg.monocular && t_len >= 1 {
        let (roi_req, roi_act_flags) = compute_local_roi_boxes(
            &pred_fg,
            &pass2_boxes,
            0.40,
            1.35,
            0.24,
            cfg.roi_min_gain,
            0.14,
            5,
        );
        let n_active = roi_act_flags.iter().filter(|&&b| b).count();
        if n_active > 0 {
            let (q_p3, roi_act) =
                load_cropped_rgb_clip(frames, &views_use, &roi_req, img_size, device)?;
            let roi_flat: Vec<f32> = roi_act.iter().flat_map(|b| b.iter().copied()).collect();
            let roi_t = Tensor::from_slice(&roi_flat)
                .reshape([t_len, v_u as i64, 4])
                .to_device(device);
            let (k_p3, res_p3, ray_bounds_p3) = crop_pinhole_camera(&k_all, &res_all, &roi_t);
            let p3 = predict_clip_nocs(
                model,
                canonical,
                &q_p3,
                &w2c_all,
                &k_p3,
                &res_p3,
                cfg.batch_size,
                cfg.monocular,
                vj_c.as_ref(),
                use_jp,
            )?;
            if p3.prior_cap.is_some() {
                prior_cap = p3.prior_cap;
            }
            let (dz, dcz) =
                crop_calibrated_depth(&pred_z_p1, &pred_cz_p1, &pred_fg_p1, &roi_t, 0.35);
            let corr_det = extract_correspondences(
                rig,
                &p3.pred_nocs,
                &dz,
                &p3.pred_cn,
                &dcz,
                &p3.pred_fg,
                &w2c_all,
                &k_p3,
                &res_p3,
                &near_all,
                &far_all,
                cfg.solver_cfg,
            );
            let active_t = Tensor::from_slice(&roi_act_flags)
                .reshape([t_len, v_u as i64])
                .to_device(device);
            corr = merge_correspondences_roi(&corr, &corr_det, &ray_bounds_p3, &active_t, 1.0, 0.08)?;
            zoom_diag.pass3_triggered = true;
            zoom_diag.pass3_active_views = n_active;
        }
    }

    // Stage-1 LM solve
    let (mut j_rot, mut g_rot, mut g_t) = if cfg.temporal && t_len > 1 {
        solve_video_lm_full(rig, &corr, cfg.solver_cfg, 2, None, None, None, None)?
    } else {
        solve_poses_lm_full(
            rig,
            &corr,
            cfg.solver_cfg,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )?
    };

    // P3: Windowed RigAgnosticJointPrior + warm-started Stage-2 LM + RTS smoother
    let mut p_jrot_opt: Option<Tensor> = None;
    let mut p_rconf_opt: Option<Tensor> = None;
    let mut p_jpos_opt: Option<Tensor> = None;
    let mut p_pconf_opt: Option<Tensor> = None;
    if use_jp {
        if let (Some(jp_mod), Some(cap)) = (model.joint_prior.as_ref(), prior_cap.as_ref()) {
            let rig_desc = extract_rig_graph_descriptors(rig, &jp_mod.cfg);
            let net_desc = if cap.do_x_mirror {
                Some(mirror_rig_graph_descriptors_x(rig, &rig_desc, &jp_mod.cfg))
            } else {
                None
            };
            let desc_in = net_desc.as_ref().unwrap_or(&rig_desc);
            let (_, jw_stage1) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
            let (init_r_rel_w, init_p_rel_w, root_r_phys_w) =
                jw_to_root_rel_pose(rig, &rig_desc, &jw_stage1);
            let (init_r_rel, init_p_rel, root_r_phys) = if cap.do_x_mirror {
                (
                    mirror_x_mat(&init_r_rel_w),
                    mirror_x_vec(&init_p_rel_w),
                    mirror_x_mat(&root_r_phys_w),
                )
            } else {
                (init_r_rel_w, init_p_rel_w, root_r_phys_w.shallow_clone())
            };
            let obs_ratio_all = compute_joint_obs_ratio(rig, &corr, cfg.solver_cfg);

            let j_n = rig.joint_nodes.size()[0];
            let (win_jp, stride_jp) = (16i64, 8i64);
            let r_rel_acc = Tensor::zeros([t_len, j_n, 3, 3], (Kind::Float, dev));
            let pos_rel_acc = Tensor::zeros([t_len, j_n, 3], (Kind::Float, dev));
            let lsr_acc = Tensor::zeros([t_len, j_n], (Kind::Float, dev));
            let lsp_acc = Tensor::zeros([t_len, j_n], (Kind::Float, dev));
            let cnt_jp = Tensor::zeros([t_len, 1], (Kind::Float, dev));

            let mut s_j = 0i64;
            while s_j < t_len {
                let mut e_j = (s_j + win_jp).min(t_len);
                if e_j - s_j < 4 && s_j > 0 {
                    s_j = (t_len - win_jp).max(0);
                    e_j = t_len;
                }
                let b_j = e_j - s_j;
                let jp_w = jp_mod.forward(
                    &cap.q_tokens.narrow(0, s_j, b_j),
                    desc_in,
                    Some(&root_r_phys.narrow(0, s_j, b_j)),
                    Some(&init_r_rel.narrow(0, s_j, b_j)),
                    Some(&init_p_rel.narrow(0, s_j, b_j)),
                    Some(&obs_ratio_all.narrow(0, s_j, b_j)),
                    Some(&cap.pred_nocs.narrow(0, s_j, b_j)),
                    Some(&cap.pred_z.narrow(0, s_j, b_j)),
                    Some(&cap.pred_fg.narrow(0, s_j, b_j)),
                    Some(&cap.q_plk.narrow(0, s_j, b_j)),
                    cfg.temporal && b_j > 1,
                )?;
                let _ = r_rel_acc
                    .narrow(0, s_j, b_j)
                    .g_add_(&jp_w.r_root_rel.to_kind(Kind::Float));
                let _ = pos_rel_acc
                    .narrow(0, s_j, b_j)
                    .g_add_(&jp_w.pos_root_rel.to_kind(Kind::Float));
                let _ = lsr_acc
                    .narrow(0, s_j, b_j)
                    .g_add_(&jp_w.log_sigma_rot.to_kind(Kind::Float));
                let _ = lsp_acc
                    .narrow(0, s_j, b_j)
                    .g_add_(&jp_w.log_sigma_pos.to_kind(Kind::Float));
                let _ = cnt_jp.narrow(0, s_j, b_j).g_add_scalar_(1.0);
                if e_j >= t_len {
                    break;
                }
                s_j += stride_jp;
            }

            // Exact polar SVD mean on SO(3) in root-relative frame -> analytic local rotations
            let cnt_safe = cnt_jp.clamp_min(1.0);
            let r_mean_raw = r_rel_acc / cnt_safe.view([t_len, 1, 1, 1]);
            let (u_m, _, v_m) = r_mean_raw.svd(false, true);
            let vh_m = v_m.transpose(-1, -2);
            let det_m = Tensor::linalg_det(&u_m.matmul(&vh_m));
            let sgn_m = Tensor::ones([t_len, j_n, 3], (Kind::Float, dev));
            let neg_1 = Tensor::full_like(&det_m, -1.0);
            let pos_1 = Tensor::ones_like(&det_m);
            let _ = sgn_m
                .select(-1, 2)
                .copy_(&neg_1.where_self(&det_m.lt(0.0), &pos_1));
            let r_rel_mean_net = (u_m * sgn_m.unsqueeze(-2)).matmul(&vh_m);
            let pos_rel_mean_net = pos_rel_acc / cnt_safe.unsqueeze(-1);
            let (r_rel_mean, pos_rel_mean) = if cap.do_x_mirror {
                (
                    mirror_x_mat(&r_rel_mean_net),
                    mirror_x_vec(&pos_rel_mean_net),
                )
            } else {
                (r_rel_mean_net, pos_rel_mean_net)
            };
            let p_jrot = phys_rot_to_local_rot(&rig_desc, &r_rel_mean);
            let p_jpos = pos_rel_mean
                .matmul(&root_r_phys_w.to_kind(Kind::Float).transpose(-1, -2))
                * rig.mesh_scale;
            let raw_rconf = (-(lsr_acc / &cnt_safe)).sigmoid();
            let raw_pconf = (-(lsp_acc / &cnt_safe)).sigmoid();
            // In stereo (V>=2), gate P3 completion strictly to under-observed/occluded joints
            // so well-triangulated joints (obs_ratio == 1) remain 100% driven by stereo geometry.
            let (p_rconf, p_pconf) = if !cfg.monocular {
                let occ_gate = (-&obs_ratio_all + 1.0).clamp(0.0, 1.0).square();
                (raw_rconf * &occ_gate, raw_pconf * &occ_gate)
            } else {
                (raw_rconf, raw_pconf)
            };

            // Fast warm-started Stage-2 LM refinement integrating completed occluded joints
            let ref_cfg = SolverConfig {
                lm_iters: cfg.solver_cfg.lm_iters.min(8),
                coarse_huber_mult: 1.0,
                temporal_weight: if cfg.temporal && t_len > 1 {
                    if cfg.solver_cfg.temporal_weight > 0.0 {
                        cfg.solver_cfg.temporal_weight
                    } else {
                        10.0
                    }
                } else {
                    0.0
                },
                ..cfg.solver_cfg
            };
            let n_passes = if cfg.temporal && t_len > 1 { 2 } else { 1 };
            for _ in 0..n_passes {
                let mid_r = if cfg.temporal && t_len > 1 {
                    let prev_r = Tensor::cat(
                        &[&j_rot.narrow(0, 0, 1), &j_rot.narrow(0, 0, t_len - 1)],
                        0,
                    );
                    let next_r = Tensor::cat(
                        &[&j_rot.narrow(0, 1, t_len - 1), &j_rot.narrow(0, t_len - 1, 1)],
                        0,
                    );
                    Some(prev_r.matmul(&rodrigues_exp(
                        &(so3_log(&prev_r.transpose(-1, -2).matmul(&next_r)) * 0.5),
                    )))
                } else {
                    None
                };
                let (mut j_ch, mut g_ch, mut t_ch) = (Vec::new(), Vec::new(), Vec::new());
                let mut cs = 0i64;
                while cs < t_len {
                    let ce = (cs + 64).min(t_len);
                    let cl = ce - cs;
                    let mid_sl = mid_r.as_ref().map(|m| m.narrow(0, cs, cl));
                    let (jc, gc, tc) = solve_poses_lm_full(
                        rig,
                        &corr.narrow_batch(cs, cl),
                        ref_cfg,
                        Some(&j_rot.narrow(0, cs, cl)),
                        Some(&g_rot.narrow(0, cs, cl)),
                        Some(&g_t.narrow(0, cs, cl)),
                        mid_sl.as_ref(),
                        None,
                        None,
                        None,
                        None,
                        Some(&p_jrot.narrow(0, cs, cl)),
                        Some(&p_rconf.narrow(0, cs, cl)),
                        Some(&p_jpos.narrow(0, cs, cl)),
                        Some(&p_pconf.narrow(0, cs, cl)),
                    )?;
                    j_ch.push(jc);
                    g_ch.push(gc);
                    t_ch.push(tc);
                    cs = ce;
                }
                j_rot = Tensor::cat(&j_ch, 0);
                g_rot = Tensor::cat(&g_ch, 0);
                g_t = Tensor::cat(&t_ch, 0);
            }

            if cfg.temporal && cfg.solver_cfg.rts_smooth && t_len > 2 {
                let (trans_prec, joint_prec) = video_observation_precision(rig, &corr);
                let is_mono_s = corr
                    .pred_fg
                    .as_ref()
                    .map(|f| f.size()[1] == 1)
                    .unwrap_or(false)
                    || cfg.monocular;
                let q_t = cfg
                    .solver_cfg
                    .rts_q_trans
                    .unwrap_or(if is_mono_s { 0.20 } else { 1.0 });
                let q_r = cfg
                    .solver_cfg
                    .rts_q_rot
                    .unwrap_or(if is_mono_s { 0.30 } else { 1.0 });
                let sc_m = rig.mesh_scale.max(1e-4);
                g_t = rts_smooth_cv(
                    &(&g_t / sc_m),
                    &trans_prec.unsqueeze(-1).expand([t_len, 3], false),
                    q_t,
                ) * sc_m;
                j_rot = rts_smooth_so3_manifold(&j_rot, &joint_prec, q_r, 4);
            }

            p_jrot_opt = Some(p_jrot);
            p_rconf_opt = Some(p_rconf);
            p_jpos_opt = Some(p_jpos);
            p_pconf_opt = Some(p_pconf);
        }
    }

    let (_, mut pred_jw) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
    let mut pred_verts = lbs_deform_points(
        &pred_jw,
        &rig.inverse_bind,
        &rig.vertices,
        &rig.skin_indices,
        &rig.skin_weights,
    )?;

    // Golden-Path Stage-2 Native Co-Cropped Render-and-Compare Pose Cascade (`Cc=4` / `Cc=3`)
    if run_cascade {
        let (v_albedo, bg_col) = bake_vertex_albedo_from_canonical(canonical, 512, 24)?;
        let cas_req = if run_mono_cascade && cfg.mono_cascade_mode == "full" {
            pass2_boxes.clone()
        } else {
            compute_distal_cascade_roi_boxes(
                rig,
                &pred_verts,
                &w2c_all,
                &k_all,
                &res_all,
                2.0,
                2.4,
                0.16,
                5,
            )
        };
        let (q_cas, cas_act) =
            load_cropped_rgb_clip(frames, &views_use, &cas_req, img_size, device)?;
        let cas_flat: Vec<f32> = cas_act.iter().flat_map(|b| b.iter().copied()).collect();
        let cas_t = Tensor::from_slice(&cas_flat)
            .reshape([t_len, v_u as i64, 4])
            .to_device(device);
        let (k_cas, res_cas, ray_bounds_cas) = crop_pinhole_camera(&k_all, &res_all, &cas_t);
        let do_xm = !cfg.monocular && v_u == 2 && needs_stereo_x_mirror(&w2c_all.narrow(0, 0, 1));
        let rest_can = if do_xm {
            canonical.mirrored.as_ref().unwrap_or(&canonical.tokens)
        } else {
            &canonical.tokens
        };
        let grid_size = img_size / 16;

        let vj_c_rest = if model.cfg.use_vjepa_v5 {
            if let Some(vj_enc) = model.vjepa.as_ref() {
                let c_n = rest_can.canon_rgb.size()[1];
                Some(vj_enc.forward_taps_concat(
                    &rest_can.canon_rgb.reshape([c_n, 3, img_size, img_size]),
                    &model.cfg.vjepa_taps,
                )?)
            } else {
                None
            }
        } else {
            None
        };

        let (mut dn_l, mut dcn_l, mut dfg_l) = (Vec::new(), Vec::new(), Vec::new());
        for ti in 0..t_len {
            let w2c_t = w2c_all.narrow(0, ti, 1);
            let k_t = k_cas.narrow(0, ti, 1);
            let res_t = res_cas.narrow(0, ti, 1);
            let near_t = near_all.narrow(0, ti, 1);
            let far_t = far_all.narrow(0, ti, 1);
            let q_t = q_cas.narrow(0, ti, 1);
            let posed_c = render_posed_canonical_frame(
                rig,
                &pred_verts.narrow(0, ti, 1),
                &v_albedo,
                &bg_col,
                &w2c_t,
                &k_t,
                &res_t,
                &near_t,
                &far_t,
                img_size,
                out_size,
                0.15,
            )?;
            let (q_eff, w2c_eff, k_eff, posed_eff) = if do_xm {
                let (wm, km) = mirror_world_x_camera(&w2c_t, &k_t, &res_t);
                let cn_m = posed_c.canon_nocs.flip([-1]).copy();
                let neg_x = -cn_m.select(2, 0);
                let _ = cn_m.select(2, 0).copy_(&neg_x);
                let plk_m = compute_plucker_rays(
                    &wm,
                    &clamp_plucker_k(&km, &res_t, 2.5, 1.5),
                    &res_t,
                    grid_size,
                );
                (
                    q_t.flip([-1]).contiguous(),
                    wm,
                    km,
                    CanonTokens {
                        canon_rgb: posed_c.canon_rgb.flip([-1]).contiguous(),
                        canon_nocs: cn_m.contiguous(),
                        canon_z_rel: posed_c.canon_z_rel.flip([-1]).contiguous(),
                        canon_mask: posed_c.canon_mask.flip([-1]).contiguous(),
                        canon_plucker: plk_m,
                    },
                )
            } else {
                (q_t, w2c_t, k_t, posed_c)
            };

            let q_plk = compute_plucker_rays(
                &w2c_eff,
                &clamp_plucker_k(&k_eff, &res_t, 2.5, 1.5),
                &res_t,
                grid_size,
            );
            let posed_plk = posed_eff.canon_plucker.copy();
            if cfg.monocular {
                let _ = q_plk.narrow(2, 3, 3).zero_();
                let _ = posed_plk.narrow(2, 3, 3).zero_();
            }

            let hyb_rgb = Tensor::cat(&[&rest_can.canon_rgb, &posed_eff.canon_rgb], 1);
            let hyb_nocs = Tensor::cat(&[&rest_can.canon_nocs, &posed_eff.canon_nocs], 1);
            let hyb_z = Tensor::cat(&[&rest_can.canon_z_rel, &posed_eff.canon_z_rel], 1);
            let hyb_m = Tensor::cat(&[&rest_can.canon_mask, &posed_eff.canon_mask], 1);
            let hyb_plk = Tensor::cat(&[&rest_can.canon_plucker, &posed_plk], 1);

            let q_norm = normalize_imagenet(&q_eff);
            let (vj_q_t, vj_c_t) = if let (Some(vj_enc), Some(vcr)) =
                (model.vjepa.as_ref(), vj_c_rest.as_ref())
            {
                let vq = vj_enc
                    .forward_taps_concat(
                        &q_norm.reshape([v_u as i64, 3, img_size, img_size]),
                        &model.cfg.vjepa_taps,
                    )?
                    .reshape([1, v_u as i64, grid_size, grid_size, -1]);
                let vcp = vj_enc.forward_taps_concat(
                    &posed_eff
                        .canon_rgb
                        .reshape([v_u as i64, 3, img_size, img_size]),
                    &model.cfg.vjepa_taps,
                )?;
                (Some(vq), Some(Tensor::cat(&[vcr, &vcp], 0)))
            } else {
                (None, None)
            };

            let out_c = model.forward_v5(
                &q_norm,
                &hyb_rgb,
                &hyb_nocs,
                &hyb_z,
                &hyb_m,
                &q_plk,
                &hyb_plk,
                1,
                vj_q_t.as_ref(),
                vj_c_t.as_ref(),
                false,
                false,
            )?;
            let mut pn_t = out_c.nocs.to_kind(Kind::Float);
            let mut pcn_t = out_c.conf_nocs.to_kind(Kind::Float);
            let mut pfg_t = out_c.fg_prob.to_kind(Kind::Float);
            if do_xm {
                pn_t = pn_t.flip([-1]).copy();
                let neg_x = -pn_t.select(2, 0);
                let _ = pn_t.select(2, 0).copy_(&neg_x);
                pcn_t = pcn_t.flip([-1]).contiguous();
                pfg_t = pfg_t.flip([-1]).contiguous();
            }
            dn_l.push(pn_t);
            dcn_l.push(pcn_t);
            dfg_l.push(pfg_t);
        }

        let dn_cas = Tensor::cat(&dn_l, 0);
        let dcn_cas = Tensor::cat(&dcn_l, 0);
        let dfg_cas = Tensor::cat(&dfg_l, 0);
        let (dz_cas, dcz_cas) =
            crop_calibrated_depth(&pred_z_p1, &pred_cz_p1, &pred_fg_p1, &cas_t, 0.35);
        let corr_cas = extract_correspondences(
            rig,
            &dn_cas,
            &dz_cas,
            &dcn_cas,
            &dcz_cas,
            &dfg_cas,
            &w2c_all,
            &k_cas,
            &res_cas,
            &near_all,
            &far_all,
            cfg.solver_cfg,
        );
        corr = if run_mono_cascade && cfg.mono_cascade_mode == "full" {
            corr_cas
        } else {
            let all_on = Tensor::ones([t_len, v_u as i64], (Kind::Bool, device));
            merge_correspondences_roi(&corr, &corr_cas, &ray_bounds_cas, &all_on, 1.5, 0.04)?
        };
        let (jr2, gr2, gt2) = if cfg.temporal && t_len > 1 {
            solve_video_lm_full(
                rig,
                &corr,
                cfg.solver_cfg,
                2,
                p_jrot_opt.as_ref(),
                p_rconf_opt.as_ref(),
                p_jpos_opt.as_ref(),
                p_pconf_opt.as_ref(),
            )?
        } else {
            solve_poses_lm_full(
                rig,
                &corr,
                cfg.solver_cfg,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                p_jrot_opt.as_ref(),
                p_rconf_opt.as_ref(),
                p_jpos_opt.as_ref(),
                p_pconf_opt.as_ref(),
            )?
        };
        j_rot = jr2;
        g_rot = gr2;
        g_t = gt2;
        let (_, jw2) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
        pred_jw = jw2;
        pred_verts = lbs_deform_points(
            &pred_jw,
            &rig.inverse_bind,
            &rig.vertices,
            &rig.skin_indices,
            &rig.skin_weights,
        )?;
        zoom_diag.cascade_triggered = true;
    }

    // Optional post-processing (seamless loop & treadmill root-motion extraction)
    let mut loop_window = None;
    let mut root_motion = None;
    let mut pred_j3d = pred_jw.narrow(-2, 0, 3).select(-1, 3);
    if cfg.extract_root_motion && t_len >= 3 {
        let (c_idx, h0) = detect_ground_contacts(rig, 0.14);
        let (new_gt, stats) = extract_root_motion(&pred_j3d, &g_t, &c_idx, &h0, cfg.fps);
        g_t = new_gt;
        let (_, jw_rm) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
        pred_jw = jw_rm;
        pred_j3d = pred_jw.narrow(-2, 0, 3).select(-1, 3);
        root_motion = Some(stats);
    }
    if cfg.seamless_loop && t_len >= 24 {
        let lw = find_seamless_loop(&pred_j3d, &g_t, 12, 20, 96);
        let (j_l, g_l, t_l) = make_seamless_loop(&j_rot, &g_rot, &g_t, lw.start, lw.period);
        j_rot = j_l;
        g_rot = g_l;
        g_t = t_l;
        let (_, jw_l) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
        pred_jw = jw_l;
        pred_j3d = pred_jw.narrow(-2, 0, 3).select(-1, 3);
        loop_window = Some(lw);
    }

    let out_t = pred_j3d.size()[0];
    let (pred_j2d, _) = project_points(
        &pred_j3d,
        &w2c_both.narrow(0, 0, out_t),
        &k_both.narrow(0, 0, out_t),
    );

    if device.is_cuda() {
        kernels::synchronize();
    }
    let elapsed = t0.elapsed().as_secs_f64();

    // Self-consistency posed silhouette IoU vs pred_fg
    let rast_posed = rasterize_front_nocs_depth(
        &pred_verts,
        &rig.rest_nocs,
        &rig.faces,
        &w2c_all,
        &k_solve,
        &res_solve,
        &near_all,
        &far_all,
        rig.mesh_scale,
        out_size,
        None,
        false,
        0.0,
    )?;
    let m_rig = rast_posed.valid.gt(0.5).to_kind(Kind::Float);
    let m_obs = pred_fg.gt(0.5).to_kind(Kind::Float);
    let inter = (&m_rig * &m_obs).sum_dim_intlist([-3i64, -2, -1].as_slice(), false, None);
    let union = (&m_rig + &m_obs)
        .gt(0.5)
        .to_kind(Kind::Float)
        .sum_dim_intlist([-3i64, -2, -1].as_slice(), false, None)
        .clamp_min(1.0);
    let sil_per_f = (inter / union).mean_dim([-1i64].as_slice(), false, None);
    let sil_mean = sil_per_f.mean(Kind::Float).double_value(&[]);
    let sil_p10 = tensor_quantile_f64(&sil_per_f, 0.10);
    let sil_ge05 = sil_per_f.ge(0.5).sum(Kind::Int64).int64_value(&[]) as usize;

    let (rot_vel_deg, j3d_vel_cm) = if out_t > 1 {
        let rv = geodesic_degrees(
            &j_rot.narrow(0, 1, out_t - 1),
            &j_rot.narrow(0, 0, out_t - 1),
        )
        .mean(Kind::Float)
        .double_value(&[]);
        let jv = (pred_j3d.narrow(0, 1, out_t - 1) - pred_j3d.narrow(0, 0, out_t - 1))
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .mean(Kind::Float)
            .double_value(&[])
            * 100.0;
        (rv, jv)
    } else {
        (0.0, 0.0)
    };

    // Rigid bone-length invariance check
    let mut bone_drift_mm = 0.0f64;
    for (j, &p) in rig.joint_parents.iter().enumerate() {
        if p < 0 {
            continue;
        }
        let rest_len = (rig.rest_joints.select(0, j as i64) - rig.rest_joints.select(0, p))
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .double_value(&[]);
        let pred_len = (pred_j3d.select(1, j as i64) - pred_j3d.select(1, p))
            .linalg_norm(2.0, [-1i64].as_slice(), false, None);
        let d_mm = (pred_len - rest_len).abs().max().double_value(&[]) * 1000.0;
        if d_mm > bone_drift_mm {
            bone_drift_mm = d_mm;
        }
    }

    Ok(VideoInferResult {
        joint_rot: j_rot,
        global_rot: g_rot,
        global_trans: g_t,
        joints_3d: pred_j3d,
        joints_2d: pred_j2d,
        sil_iou_mean: sil_mean,
        sil_iou_p10: sil_p10,
        sil_iou_ge_05_count: sil_ge05,
        rot_vel_deg_per_frame: rot_vel_deg,
        j3d_vel_cm_per_frame: j3d_vel_cm,
        max_bone_length_drift_mm: bone_drift_mm,
        elapsed_seconds: elapsed,
        ms_per_frame: elapsed / (out_t.max(1) as f64) * 1000.0,
        frames: out_t as usize,
        crop_zoom_diag: zoom_diag,
        loop_window,
        root_motion,
    })
}

/// Apply a WSP JSON edit script directly onto a loaded `NocsPoseNet` in place.
pub fn apply_wsp_script_to_model(
    model: &mut NocsPoseNet,
    script_path: &Path,
    verify_base_sha256: bool,
) -> Result<super::wsp::WspApplyReport, String> {
    let script = load_wsp_script(script_path)?;
    let base_sd = model.state_dict();
    let (new_sd, report) = apply_wsp_script(&base_sd, &script, verify_base_sha256)?;
    model.load_state_dict_from_map(&new_sd, "")?;
    model.invalidate_caches();
    Ok(report)
}

/// Serialize a `VideoInferResult` into a compact JSON summary + per-frame poses (`autorig-dino.predictions.v1`-compatible).
pub fn serialize_clip_predictions(
    canonical: &MotionCanonical,
    frames: &[PairedFrame],
    res: &VideoInferResult,
    include_arrays: bool,
) -> Value {
    let mut obj = serde_json::json!({
        "schema": "movedarig.video-predictions.v1",
        "asset_id": canonical.rig.asset_id,
        "rig_signature": canonical.rig_signature,
        "joint_names": canonical.joint_names,
        "frames": res.frames,
        "ms_per_frame": res.ms_per_frame,
        "elapsed_seconds": res.elapsed_seconds,
        "sil_iou_mean": res.sil_iou_mean,
        "sil_iou_p10": res.sil_iou_p10,
        "sil_iou_ge_05_count": res.sil_iou_ge_05_count,
        "rot_vel_deg_per_frame": res.rot_vel_deg_per_frame,
        "j3d_vel_cm_per_frame": res.j3d_vel_cm_per_frame,
        "max_bone_length_drift_mm": res.max_bone_length_drift_mm,
        "crop_zoom_diag": res.crop_zoom_diag,
        "loop_window": res.loop_window,
        "root_motion": res.root_motion,
    });
    if include_arrays {
        let t_out = res.frames;
        let j_n = canonical.joint_names.len().max(res.joints_3d.size()[1] as usize);
        let j3d: Vec<f32> = Vec::try_from(
            res.joints_3d
                .detach()
                .to_device(Device::Cpu)
                .to_kind(Kind::Float)
                .contiguous()
                .reshape([-1]),
        )
        .unwrap_or_default();
        let gtr: Vec<f32> = Vec::try_from(
            res.global_trans
                .detach()
                .to_device(Device::Cpu)
                .to_kind(Kind::Float)
                .contiguous()
                .reshape([-1]),
        )
        .unwrap_or_default();
        let grot: Vec<f32> = Vec::try_from(
            res.global_rot
                .detach()
                .to_device(Device::Cpu)
                .to_kind(Kind::Float)
                .contiguous()
                .reshape([-1]),
        )
        .unwrap_or_default();
        let jrot: Vec<f32> = Vec::try_from(
            res.joint_rot
                .detach()
                .to_device(Device::Cpu)
                .to_kind(Kind::Float)
                .contiguous()
                .reshape([-1]),
        )
        .unwrap_or_default();
        let frame_ids: Vec<&str> = frames.iter().take(t_out).map(|f| f.id.as_str()).collect();
        obj["frame_ids"] = serde_json::json!(frame_ids);
        obj["num_joints"] = serde_json::json!(j_n);
        obj["joints_3d_world_flat"] = serde_json::json!(j3d);
        obj["global_trans_flat"] = serde_json::json!(gtr);
        obj["global_rot_flat"] = serde_json::json!(grot);
        obj["joint_rot_flat"] = serde_json::json!(jrot);
    }
    obj
}
