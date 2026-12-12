//! Dense foreground correspondence extraction, ROI merging, and P1 monocular ray/depth helpers.

use super::super::geometry::PreparedNocsRig;
use super::config::{Correspondences, SolverConfig};
use super::constraints::detect_bilateral_pairs;
use tch::{Device, Kind, Tensor};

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
        // Keep exact per-view point budget (no M inflation -> preserves H_data / H_reg / H_sil calibration)
        // and gate inverse-area small-joint stratification strictly to multi-view Stereo (c >= 2)
        // so monocular root-depth centroids stay 100% invariant.
        let pv = max_fg.min(cfg.max_fg_points_per_view).max(1);
        let bonus = if c >= 2 {
            cfg.distal_stratify_bonus.max(0).min(pv / 2)
        } else {
            0
        };
        let ti = Tensor::zeros([b, c, pv], (Kind::Int64, dev));
        let sf = Tensor::zeros([b, c, pv], (Kind::Bool, dev));

        // Precompute inverse-area joint priority & NOCS joint centers once for O(n_k * J) stratification
        let strat_prep = if bonus > 0 && max_fg > pv {
            let j_cnt = rig.joint_nodes.size()[0];
            let v_area_t = Tensor::zeros([j_cnt], (Kind::Float, dev)).scatter_add(
                0,
                &rig.skin_indices.reshape([-1]),
                &rig.skin_weights.reshape([-1]),
            );
            let v_area_vec: Vec<f32> =
                Vec::try_from(v_area_t.to_device(Device::Cpu)).unwrap_or_default();
            let active_areas: Vec<f32> = v_area_vec.iter().copied().filter(|&a| a > 1e-3).collect();
            let mean_area = if !active_areas.is_empty() {
                active_areas.iter().sum::<f32>() / (active_areas.len() as f32)
            } else {
                0.0
            };
            let small_thresh = 0.25 * mean_area;
            let has_small = v_area_vec.iter().any(|&a| a > 1e-3 && a < small_thresh);
            if has_small {
                let rj_nocs = (&rig.rest_joints.to_kind(Kind::Float)
                    - rig.mesh_center.unsqueeze(0))
                    / rig.mesh_scale.max(1e-6);
                let nocs_all = pred_nocs.reshape([b, c, 3, h * w]).permute([0, 1, 3, 2]);
                Some((j_cnt as usize, v_area_vec, small_thresh, rj_nocs, nocs_all))
            } else {
                None
            }
        } else {
            None
        };

        for bi in 0..b {
            for ci in 0..c {
                let nz = cand_fg
                    .select(0, bi)
                    .select(0, ci)
                    .nonzero()
                    .squeeze_dim(-1);
                let n_k = nz.size()[0];
                if n_k == 0 {
                    continue;
                }
                let src_row = cand_idx.select(0, bi).select(0, ci);
                if n_k <= pv {
                    let vals = src_row.index_select(0, &nz);
                    let _ = ti
                        .select(0, bi)
                        .select(0, ci)
                        .narrow(0, 0, n_k)
                        .copy_(&vals);
                    let _ = sf.select(0, bi).select(0, ci).narrow(0, 0, n_k).fill_(1);
                } else if let Some((j_cnt, v_area_vec, small_thresh, rj_nocs, nocs_all)) =
                    &strat_prep
                {
                    let fg_pix_idx = src_row.index_select(0, &nz);
                    let pts_n = nocs_all
                        .select(0, bi)
                        .select(0, ci)
                        .index_select(0, &fg_pix_idx);
                    let near_j = Tensor::cdist(&pts_n, rj_nocs, 2.0, None).argmin(-1, false);
                    let near_vec: Vec<i64> =
                        Vec::try_from(near_j.to_device(Device::Cpu)).unwrap_or_default();
                    let n_k_u = n_k as usize;
                    let pv_u = pv as usize;
                    let bonus_u = (bonus as usize).min(pv_u / 2);

                    let mut by_j: Vec<Vec<usize>> = vec![Vec::new(); *j_cnt];
                    for (pos, &jid) in near_vec.iter().enumerate() {
                        if jid >= 0 && (jid as usize) < *j_cnt {
                            by_j[jid as usize].push(pos);
                        }
                    }
                    // Only protect genuinely starved small-surface joints (e.g. fingers, toes, claws)
                    // whose expected uniform pixel share is below 10 points.
                    let mut starved: Vec<usize> = (0..*j_cnt)
                        .filter(|&j| {
                            !by_j[j].is_empty()
                                && v_area_vec[j] < *small_thresh
                                && (by_j[j].len() * pv_u) < (10 * n_k_u)
                        })
                        .collect();
                    if starved.is_empty() {
                        let pick = Tensor::linspace(0.0, (n_k - 1) as f64, pv, opts)
                            .round()
                            .to_kind(Kind::Int64);
                        let sel = nz.index_select(0, &pick);
                        let vals = src_row.index_select(0, &sel);
                        let _ = ti.select(0, bi).select(0, ci).copy_(&vals);
                        let _ = sf.select(0, bi).select(0, ci).fill_(1);
                        continue;
                    }
                    starved.sort_by(|&a, &b| v_area_vec[a].total_cmp(&v_area_vec[b]));
                    let quota = (bonus_u / starved.len().max(1)).clamp(4, 12);
                    let mut chosen = vec![false; n_k_u];
                    let mut chosen_cnt = 0usize;
                    for j in starved {
                        let idxs = &by_j[j];
                        let take = idxs.len().min(quota).min(bonus_u.saturating_sub(chosen_cnt));
                        if take == 0 {
                            break;
                        }
                        if take >= idxs.len() {
                            for &p in idxs {
                                if !chosen[p] {
                                    chosen[p] = true;
                                    chosen_cnt += 1;
                                }
                            }
                        } else {
                            let denom = (take - 1).max(1) as f64;
                            let span = (idxs.len() - 1) as f64;
                            for k in 0..take {
                                let p = idxs[((k as f64) * span / denom).round() as usize];
                                if !chosen[p] {
                                    chosen[p] = true;
                                    chosen_cnt += 1;
                                }
                            }
                        }
                        if chosen_cnt >= bonus_u {
                            break;
                        }
                    }
                    let rem_need = pv_u.saturating_sub(chosen_cnt);
                    if rem_need > 0 {
                        let rem_pos: Vec<usize> = (0..n_k_u).filter(|&p| !chosen[p]).collect();
                        if rem_pos.len() <= rem_need {
                            for p in rem_pos {
                                chosen[p] = true;
                            }
                        } else {
                            let denom = (rem_need - 1).max(1) as f64;
                            let span = (rem_pos.len() - 1) as f64;
                            for k in 0..rem_need {
                                let idx = if rem_need == 1 {
                                    0
                                } else {
                                    ((k as f64) * span / denom).round() as usize
                                };
                                chosen[rem_pos[idx]] = true;
                            }
                        }
                    }
                    let sel_local: Vec<i64> = chosen
                        .iter()
                        .enumerate()
                        .filter_map(|(p, &ok)| ok.then_some(p as i64))
                        .take(pv_u)
                        .collect();
                    let sel_n = sel_local.len() as i64;
                    let pick_t = Tensor::from_slice(&sel_local).to_device(dev);
                    let vals = fg_pix_idx.index_select(0, &pick_t);
                    let _ = ti
                        .select(0, bi)
                        .select(0, ci)
                        .narrow(0, 0, sel_n)
                        .copy_(&vals);
                    let _ = sf.select(0, bi).select(0, ci).narrow(0, 0, sel_n).fill_(1);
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
    let snapped_rest =
        (&nn_verts * inv_w.unsqueeze(-1)).sum_dim_intlist([2i64].as_slice(), false, None);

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

    let base_keep = base
        .valid
        .logical_and(&b_act.logical_and(&b_in).logical_not());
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
        let _ = out_rest
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_rest.select(0, bi).index_select(0, &nz));
        let _ = out_si
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_si.select(0, bi).index_select(0, &nz));
        let _ = out_sw
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_sw.select(0, bi).index_select(0, &nz));
        let _ = out_t3
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_t3.select(0, bi).index_select(0, &nz));
        let _ = out_uv
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_uv.select(0, bi).index_select(0, &nz));
        let _ = out_r
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_r.select(0, bi).index_select(0, &nz));
        let _ = out_t
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_t.select(0, bi).index_select(0, &nz));
        let _ = out_w3
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_w3.select(0, bi).index_select(0, &nz));
        let _ = out_w2
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_w2.select(0, bi).index_select(0, &nz));
        let _ = out_valid.select(0, bi).narrow(0, 0, n).fill_(1);
        let _ = out_vidx
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_vidx.select(0, bi).index_select(0, &nz));
        if let (Some(ors), Some(crs)) = (out_rs.as_ref(), cat_rs.as_ref()) {
            let _ = ors
                .select(0, bi)
                .narrow(0, 0, n)
                .copy_(&crs.select(0, bi).index_select(0, &nz));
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

/// Additive joint-filtered ROI fusion: appends `detail` correspondences strictly on
/// `target_joint_mask` while downweighting overlapping `base` correspondences on those joints
/// per `(frame, view)`. When `rig` is supplied, guards against single-frame zoomed-crop failures
/// by rejecting detached background/shadow points far outside `base` foreground (`d_ray > 0.10`)
/// and rejecting any `(frame, view)` whose overlapping bilateral limbs flip chirality relative to
/// full-body `base` (`flip_rate > 0.45` over `>= 8` matched bilateral points).
pub fn merge_correspondences_filtered(
    base: &Correspondences,
    detail: &Correspondences,
    target_joint_mask: &[bool],
    detail_weight_scale: f64,
    base_overlap_scale: f64,
    rig: Option<&PreparedNocsRig>,
) -> Result<Correspondences, String> {
    let _ng = tch::no_grad_guard();
    let b = base.rest_points.size()[0];
    let dev = base.rest_points.device();
    let jmask = Tensor::from_slice(target_joint_mask).to_device(dev);

    let r_dom_k = detail.skin_weights.argmax(-1, true);
    let r_dom_j = detail.skin_indices.gather(2, &r_dom_k, false).squeeze_dim(-1);
    let r_in_cluster = jmask.index_select(0, &r_dom_j.reshape([-1])).reshape(r_dom_j.size());
    let keep_roi = detail.valid.logical_and(&r_in_cluster);

    let b_dom_k = base.skin_weights.argmax(-1, true);
    let b_dom_j = base.skin_indices.gather(2, &b_dom_k, false).squeeze_dim(-1);
    let b_in_cluster = jmask.index_select(0, &b_dom_j.reshape([-1])).reshape(b_dom_j.size());

    if let (Some(rig_ref), Some(b_vidx), Some(d_vidx)) = (rig, &base.view_idx, &detail.view_idx) {
        if b > 0 && b_vidx.numel() > 0 && d_vidx.numel() > 0 {
            let j_cnt = rig_ref.joint_nodes.size()[0] as usize;
            let mut sides = vec![0i64; j_cnt];
            let (b_pos, b_neg, _, _) = detect_bilateral_pairs(rig_ref, 0.10, 0.16);
            if b_pos.numel() > 0 {
                let bp: Vec<i64> = Vec::try_from(b_pos.to_device(Device::Cpu)).unwrap_or_default();
                let bn: Vec<i64> = Vec::try_from(b_neg.to_device(Device::Cpu)).unwrap_or_default();
                for &j in &bp {
                    if j >= 0 && (j as usize) < j_cnt {
                        sides[j as usize] = 1;
                    }
                }
                for &j in &bn {
                    if j >= 0 && (j as usize) < j_cnt {
                        sides[j as usize] = -1;
                    }
                }
                for _ in 0..j_cnt {
                    let mut changed = false;
                    for j in 0..j_cnt {
                        if sides[j] != 0 {
                            continue;
                        }
                        let p = rig_ref.joint_parents[j];
                        if p >= 0 && (p as usize) < j_cnt && sides[p as usize] != 0 {
                            sides[j] = sides[p as usize];
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
            let j_side = Tensor::from_slice(&sides).to_device(dev);
            let max_views = b_vidx
                .max()
                .maximum(&d_vidx.max())
                .int64_value(&[])
                .max(0)
                + 1;
            let base_fr = if let (Some(bk), Some(bres)) = (&base.view_k, &base.view_res) {
                Some(
                    Tensor::stack(
                        &[
                            bk.select(-2, 0).select(-1, 0) / bres.select(-1, 0).clamp_min(1.0),
                            bk.select(-2, 1).select(-1, 1) / bres.select(-1, 1).clamp_min(1.0),
                        ],
                        -1,
                    ) / 1.25,
                )
            } else {
                None
            };
            let ones_rs = Tensor::ones([1, 2], (Kind::Float, dev));
            for bi in 0..b {
                let b_val_i = base.valid.select(0, bi);
                let b_vi_i = b_vidx.select(0, bi);
                let d_vi_i = d_vidx.select(0, bi);
                for vi in 0..max_views {
                    let dm = keep_roi.select(0, bi).logical_and(&d_vi_i.eq(vi));
                    let d_idx = dm.nonzero().squeeze_dim(-1);
                    if d_idx.size()[0] == 0 {
                        continue;
                    }
                    let bm = b_val_i.logical_and(&b_vi_i.eq(vi));
                    let b_idx = bm.nonzero().squeeze_dim(-1);
                    if b_idx.size()[0] == 0 {
                        continue;
                    }
                    let rs = if let Some(brs) = &base.ray_scale {
                        brs.select(0, bi).index_select(0, &b_idx.narrow(0, 0, 1))
                    } else if let Some(fr) = &base_fr {
                        if vi < fr.size()[1] {
                            fr.select(0, bi).select(0, vi).unsqueeze(0)
                        } else {
                            ones_rs.shallow_clone()
                        }
                    } else {
                        ones_rs.shallow_clone()
                    };
                    let b_uv = base.ray_uv.select(0, bi).index_select(0, &b_idx) * &rs;
                    let d_uv = detail.ray_uv.select(0, bi).index_select(0, &d_idx) * &rs;
                    let dist_ray = Tensor::cdist(&d_uv, &b_uv, 2.0, None);
                    let (min_dr, nn_b) = dist_ray.min_dim(-1, false);

                    let b_nn_j = b_dom_j
                        .select(0, bi)
                        .index_select(0, &b_idx)
                        .index_select(0, &nn_b);
                    let d_j = r_dom_j.select(0, bi).index_select(0, &d_idx);
                    let b_s = j_side.index_select(0, &b_nn_j);
                    let d_s = j_side.index_select(0, &d_j);
                    let matched = min_dr.le(0.06);
                    let bilat = matched
                        .logical_and(&b_s.ne(0))
                        .logical_and(&d_s.ne(0));
                    let n_bilat = bilat.sum(Kind::Int64).int64_value(&[]);
                    let flipped_view = if n_bilat >= 8 {
                        let n_flip = bilat
                            .logical_and(&b_s.eq_tensor(&(-&d_s)))
                            .sum(Kind::Int64)
                            .int64_value(&[]);
                        (n_flip as f64) > 0.45 * (n_bilat as f64)
                    } else {
                        false
                    };
                    if flipped_view {
                        let _ = keep_roi.select(0, bi).index_fill_(0, &d_idx, 0);
                    } else {
                        let far_mask = min_dr.gt(0.10);
                        if far_mask.any().int64_value(&[]) > 0 {
                            let drop_idx = d_idx.masked_select(&far_mask);
                            let _ = keep_roi.select(0, bi).index_fill_(0, &drop_idx, 0);
                        }
                    }
                }
            }
        }
    }

    let b_overlap = if let (Some(b_vidx), Some(d_vidx)) = (&base.view_idx, &detail.view_idx) {
        if b > 0 && b_vidx.numel() > 0 && d_vidx.numel() > 0 {
            let max_views = b_vidx
                .max()
                .maximum(&d_vidx.max())
                .int64_value(&[])
                .max(0)
                + 1;
            let mut roi_counts = Tensor::zeros([b, max_views], (Kind::Int64, dev));
            let _ = roi_counts.scatter_add_(1, d_vidx, &keep_roi.to_kind(Kind::Int64));
            let has_roi_b = roi_counts.ge(4).gather(1, b_vidx, false);
            has_roi_b.logical_and(&b_in_cluster)
        } else {
            let has_roi = keep_roi
                .sum_dim_intlist([1i64].as_slice(), true, None)
                .ge(4);
            has_roi.logical_and(&b_in_cluster)
        }
    } else {
        let has_roi = keep_roi
            .sum_dim_intlist([1i64].as_slice(), true, None)
            .ge(4);
        has_roi.logical_and(&b_in_cluster)
    };
    let b_scale = Tensor::full_like(&base.weight_2d, base_overlap_scale)
        .where_self(&b_overlap, &Tensor::ones_like(&base.weight_2d));

    let cat_valid = Tensor::cat(&[&base.valid, &keep_roi], 1);
    let cat_rest = Tensor::cat(&[&base.rest_points, &detail.rest_points], 1);
    let cat_si = Tensor::cat(&[&base.skin_indices, &detail.skin_indices], 1);
    let cat_sw = Tensor::cat(&[&base.skin_weights, &detail.skin_weights], 1);
    let cat_t3 = Tensor::cat(&[&base.target_3d, &detail.target_3d], 1);
    let cat_uv = Tensor::cat(&[&base.ray_uv, &detail.ray_uv], 1);
    let cat_r = Tensor::cat(&[&base.cam_r, &detail.cam_r], 1);
    let cat_t = Tensor::cat(&[&base.cam_t, &detail.cam_t], 1);
    let keep_roi_f = keep_roi.to_kind(Kind::Float);
    let cat_w3 = Tensor::cat(
        &[
            &base.weight_3d * &b_scale,
            &detail.weight_3d * detail_weight_scale * &keep_roi_f,
        ],
        1,
    );
    let cat_w2 = Tensor::cat(
        &[
            &base.weight_2d * &b_scale,
            &detail.weight_2d * detail_weight_scale * &keep_roi_f,
        ],
        1,
    );
    let cat_vidx = match (&base.view_idx, &detail.view_idx) {
        (Some(bv), Some(dv)) => Some(Tensor::cat(&[bv, dv], 1)),
        _ => None,
    };
    let cat_rs = if let (Some(brs), Some(bk), Some(bres), Some(dv)) =
        (&base.ray_scale, &base.view_k, &base.view_res, &detail.view_idx)
    {
        let base_fr = Tensor::stack(
            &[
                bk.select(-2, 0).select(-1, 0) / bres.select(-1, 0).clamp_min(1.0),
                bk.select(-2, 1).select(-1, 1) / bres.select(-1, 1).clamp_min(1.0),
            ],
            -1,
        ) / 1.25;
        let det_rs = base_fr.gather(1, &dv.unsqueeze(-1).expand([-1, -1, 2], false), false);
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
    let out_vidx = cat_vidx
        .as_ref()
        .map(|_| Tensor::zeros([b, max_k], (Kind::Int64, dev)));
    let out_rs = cat_rs
        .as_ref()
        .map(|_| Tensor::ones([b, max_k, 2], (Kind::Float, dev)));

    for bi in 0..b {
        let nz = cat_valid.select(0, bi).nonzero().squeeze_dim(-1);
        let n = nz.size()[0];
        if n == 0 {
            continue;
        }
        let _ = out_rest
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_rest.select(0, bi).index_select(0, &nz));
        let _ = out_si
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_si.select(0, bi).index_select(0, &nz));
        let _ = out_sw
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_sw.select(0, bi).index_select(0, &nz));
        let _ = out_t3
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_t3.select(0, bi).index_select(0, &nz));
        let _ = out_uv
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_uv.select(0, bi).index_select(0, &nz));
        let _ = out_r
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_r.select(0, bi).index_select(0, &nz));
        let _ = out_t
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_t.select(0, bi).index_select(0, &nz));
        let _ = out_w3
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_w3.select(0, bi).index_select(0, &nz));
        let _ = out_w2
            .select(0, bi)
            .narrow(0, 0, n)
            .copy_(&cat_w2.select(0, bi).index_select(0, &nz));
        let _ = out_valid.select(0, bi).narrow(0, 0, n).fill_(1);
        if let (Some(ovi), Some(cvi)) = (out_vidx.as_ref(), cat_vidx.as_ref()) {
            let _ = ovi
                .select(0, bi)
                .narrow(0, 0, n)
                .copy_(&cvi.select(0, bi).index_select(0, &nz));
        }
        if let (Some(ors), Some(crs)) = (out_rs.as_ref(), cat_rs.as_ref()) {
            let _ = ors
                .select(0, bi)
                .narrow(0, 0, n)
                .copy_(&crs.select(0, bi).index_select(0, &nz));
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
        view_idx: out_vidx,
        ray_scale: out_rs,
    })
}

pub(super) fn is_mono_view(corr: &Correspondences) -> bool {
    if let Some(p_fg) = &corr.pred_fg {
        return p_fg.size()[1] == 1;
    }
    if let Some(vidx) = &corr.view_idx {
        return vidx.max().int64_value(&[]) == 0;
    }
    true
}

pub(super) fn is_mono_centered(corr: &Correspondences, cfg: SolverConfig) -> bool {
    cfg.mono_centered_depth && is_mono_view(corr)
}

pub(super) fn is_mono_ray_space(corr: &Correspondences, cfg: SolverConfig) -> bool {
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
pub(super) fn mono_telephoto_depth_weight(corr: &Correspondences) -> Option<Tensor> {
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
        rs.select(1, 0)
            .select(-1, 0)
            .maximum(&rs.select(1, 0).select(-1, 1))
            * 1.25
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
pub(super) fn mono_centered_depth_eval(
    p_cam: &Tensor,    // [B, M, 3]
    z_target: &Tensor, // [B, M]
    w3_base: &Tensor,  // [B, M]
    inv_scale: f64,
    h3_delta: f64,
    global_weight: f64,
    tele_global_weight: Option<&Tensor>,
) -> (Tensor, Tensor, Tensor, Tensor, Tensor) {
    let dz = (p_cam.select(-1, 2) - z_target) * inv_scale;
    let w_sum0 = w3_base
        .sum_dim_intlist([1i64].as_slice(), true, None)
        .clamp_min(1e-6);
    let dz_bar0 = (w3_base * &dz).sum_dim_intlist([1i64].as_slice(), true, None) / w_sum0;
    let e_rel = (&dz - &dz_bar0).abs().clamp_min(1e-6);
    let h_rel =
        Tensor::ones_like(&e_rel).where_self(&e_rel.le(h3_delta), &(e_rel.reciprocal() * h3_delta));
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

#[cfg(test)]
mod tests {
    use super::super::super::geometry::{CanonicalCpuData, RigMeta};
    use super::*;

    #[test]
    fn filtered_merge_guard_rejects_flipped_view_and_detached_shadows() {
        let mk_mat = |tx: f32, ty: f32, tz: f32| -> [f32; 16] {
            [
                1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, ty, 0.0, 0.0, 1.0, tz, 0.0, 0.0, 0.0, 1.0,
            ]
        };
        let mut rest_local = Vec::new();
        rest_local.extend_from_slice(&mk_mat(0.0, 0.0, 0.5));
        rest_local.extend_from_slice(&mk_mat(0.3, 0.0, -0.3));
        rest_local.extend_from_slice(&mk_mat(0.0, 0.0, -0.2));
        rest_local.extend_from_slice(&mk_mat(-0.3, 0.0, -0.3));
        rest_local.extend_from_slice(&mk_mat(0.0, 0.0, -0.2));
        let mut inv_bind = Vec::new();
        inv_bind.extend_from_slice(&mk_mat(0.0, 0.0, -0.5));
        inv_bind.extend_from_slice(&mk_mat(-0.3, 0.0, -0.2));
        inv_bind.extend_from_slice(&mk_mat(-0.3, 0.0, 0.0));
        inv_bind.extend_from_slice(&mk_mat(0.3, 0.0, -0.2));
        inv_bind.extend_from_slice(&mk_mat(0.3, 0.0, 0.0));
        let can = CanonicalCpuData {
            vertices: vec![
                0.0, 0.0, 0.5, 0.0, 0.0, 0.9, 0.3, 0.0, 0.2, 0.3, 0.0, 0.0, -0.3, 0.0, 0.2, -0.3,
                0.0, 0.0, 0.0, 0.2, 0.5, 0.0, -0.2, 0.5,
            ],
            num_verts: 8,
            faces: vec![0, 1, 6, 0, 1, 7, 0, 2, 3, 0, 4, 5],
            num_faces: 4,
            rest_local,
            num_nodes: 5,
            inverse_bind: inv_bind,
            num_joints: 5,
            skin_indices: vec![0, 0, 0, 0, 1, 0, 2, 1, 3, 0, 4, 3, 0, 0, 0, 0],
            skin_weights: vec![
                1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.9, 0.1, 1.0, 0.0, 0.9, 0.1, 1.0, 0.0, 1.0, 0.0,
            ],
            skin_k: 2,
            geometry_faces: vec![0, 1, 2, 3],
            geometry_bary: vec![1.0 / 3.0; 12],
            num_anchors: 4,
            geometry_scale: 1.0,
            c_w2c: vec![0.0; 32],
            c_k: vec![0.0; 18],
            c_res: vec![512.0; 4],
            c_near: vec![1.0; 2],
            c_far: vec![5.0; 2],
        };
        let meta = RigMeta {
            asset_id: "bilat-guard-test".to_owned(),
            node_parents: vec![-1, 0, 1, 0, 3],
            joint_nodes: vec![0, 1, 2, 3, 4],
        };
        let rig = PreparedNocsRig::from_canonical(&can, &meta, Device::Cpu).expect("rig");
        let target_mask = [false, true, true, true, true];

        let mk_corr = |uvs: &[[f32; 2]], jids: &[i64], vids: &[i64]| -> Correspondences {
            let m = jids.len() as i64;
            let mut si = vec![0i64; (m * 2) as usize];
            let mut sw = vec![0.0f32; (m * 2) as usize];
            for (i, &j) in jids.iter().enumerate() {
                si[i * 2] = j;
                sw[i * 2] = 1.0;
            }
            let uv_flat: Vec<f32> = uvs.iter().flat_map(|p| [p[0], p[1]]).collect();
            Correspondences {
                rest_points: Tensor::zeros([1, m, 3], (Kind::Float, Device::Cpu)),
                skin_indices: Tensor::from_slice(&si).reshape([1, m, 2]),
                skin_weights: Tensor::from_slice(&sw).reshape([1, m, 2]),
                target_3d: Tensor::zeros([1, m, 3], (Kind::Float, Device::Cpu)),
                ray_uv: Tensor::from_slice(&uv_flat).reshape([1, m, 2]),
                cam_r: Tensor::eye(3, (Kind::Float, Device::Cpu))
                    .reshape([1, 1, 3, 3])
                    .expand([1, m, 3, 3], false)
                    .contiguous(),
                cam_t: Tensor::zeros([1, m, 3], (Kind::Float, Device::Cpu)),
                weight_3d: Tensor::ones([1, m], (Kind::Float, Device::Cpu)),
                weight_2d: Tensor::ones([1, m], (Kind::Float, Device::Cpu)),
                valid: Tensor::ones([1, m], (Kind::Bool, Device::Cpu)),
                pred_fg: None,
                view_w2c: None,
                view_k: None,
                view_res: None,
                view_idx: Some(Tensor::from_slice(vids).reshape([1, m])),
                ray_scale: Some(Tensor::ones([1, m, 2], (Kind::Float, Device::Cpu))),
            }
        };

        let mut b_uv = Vec::new();
        for i in 0..5 {
            b_uv.push([0.10, 0.02 * i as f32]);
        }
        for i in 0..5 {
            b_uv.push([-0.10, 0.02 * i as f32]);
        }
        let b_j: Vec<i64> = [2, 2, 2, 2, 2, 4, 4, 4, 4, 4].to_vec();
        let mut base_uv = b_uv.clone();
        base_uv.extend_from_slice(&b_uv);
        let mut base_j = b_j.clone();
        base_j.extend_from_slice(&b_j);
        let mut base_v = vec![0i64; 10];
        base_v.extend(vec![1i64; 10]);
        let c_base = mk_corr(&base_uv, &base_j, &base_v);

        let mut det_uv = b_uv.clone();
        det_uv.extend_from_slice(&b_uv);
        det_uv.push([-0.35, 0.0]);
        det_uv.push([-0.38, 0.02]);
        let mut det_j = vec![4, 4, 4, 4, 4, 2, 2, 2, 2, 2]; // View 0 flipped!
        det_j.extend_from_slice(&b_j); // View 1 clean
        det_j.extend_from_slice(&[4, 4]); // 2 detached shadows
        let mut det_v = vec![0i64; 10];
        det_v.extend(vec![1i64; 12]);
        let c_det = mk_corr(&det_uv, &det_j, &det_v);

        let merged = merge_correspondences_filtered(&c_base, &c_det, &target_mask, 1.25, 0.35, Some(&rig))
            .expect("merge");
        assert_eq!(merged.valid.select(0, 0).sum(Kind::Int64).int64_value(&[]), 30);
        let vidx = merged.view_idx.as_ref().unwrap().select(0, 0);
        let w2 = merged.weight_2d.select(0, 0);
        let v0_w: Vec<f32> = Vec::try_from(w2.masked_select(&vidx.eq(0))).unwrap();
        let v1_w: Vec<f32> = Vec::try_from(w2.masked_select(&vidx.eq(1))).unwrap();
        assert_eq!(v0_w.len(), 10);
        assert!(v0_w.iter().all(|&w| (w - 1.0).abs() < 1e-5));
        assert_eq!(v1_w.len(), 20);
        assert_eq!(v1_w.iter().filter(|&&w| (w - 0.35).abs() < 1e-5).count(), 10);
        assert_eq!(v1_w.iter().filter(|&&w| (w - 1.25).abs() < 1e-5).count(), 10);
    }
}
