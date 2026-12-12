//! Stage-2 refinement passes for video inference: P3 `RigAgnosticJointPrior` completion and
//! co-cropped render-and-compare pose cascade.

use super::super::{
    io::normalize_imagenet,
    geometry::{compute_plucker_rays, fk_from_matrices, rodrigues_exp, so3_log, PreparedNocsRig},
    joint_prior::{
        compute_joint_obs_ratio, extract_rig_graph_descriptors, jw_to_root_rel_pose,
        mirror_rig_graph_descriptors_x, mirror_x_mat, mirror_x_vec, phys_rot_to_local_rot,
        RigAgnosticJointPrior,
    },
    model::NocsPoseNet,
    solver::{
        extract_correspondences, merge_correspondences_filtered, merge_correspondences_roi,
        rts_smooth_cv, rts_smooth_so3_manifold, solve_poses_lm_full, solve_video_lm_full,
        video_observation_precision, Correspondences, SolverConfig,
    },
};
use super::{
    camera::{
        clamp_plucker_k, crop_calibrated_depth, crop_pinhole_camera, mirror_world_x_camera,
        needs_stereo_x_mirror, posed_camera_near_far,
    },
    cascade::{bake_vertex_albedo_from_canonical, render_posed_canonical_frame, PriorCapture},
    crops::{
        boxes_mean_iou, compute_cluster_roi_boxes, compute_distal_cascade_roi_boxes,
        compute_rig_agnostic_distal_clusters, load_cropped_rgb_clip,
    },
    io::{CanonTokens, MotionCanonical, PairedFrame},
    pipeline::VideoInferConfig,
};
use tch::{Device, Kind, Tensor};

pub(super) struct PriorPriors {
    pub(super) jrot: Tensor,
    pub(super) rconf: Tensor,
    pub(super) jpos: Tensor,
    pub(super) pconf: Tensor,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_p3_joint_prior_stage(
    jp_mod: &RigAgnosticJointPrior,
    cap: &PriorCapture,
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: &VideoInferConfig,
    j_rot: &mut Tensor,
    g_rot: &mut Tensor,
    g_t: &mut Tensor,
    dev: Device,
) -> Result<PriorPriors, String> {
    let t_len = j_rot.size()[0];
    let rig_desc = extract_rig_graph_descriptors(rig, &jp_mod.cfg);
    let net_desc = if cap.do_x_mirror {
        Some(mirror_rig_graph_descriptors_x(rig, &rig_desc, &jp_mod.cfg))
    } else {
        None
    };
    let desc_in = net_desc.as_ref().unwrap_or(&rig_desc);
    let (_, jw_stage1) = fk_from_matrices(rig, j_rot, Some(g_rot), Some(g_t));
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
    let obs_ratio_all = compute_joint_obs_ratio(rig, corr, cfg.solver_cfg);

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
    let p_jpos =
        pos_rel_mean.matmul(&root_r_phys_w.to_kind(Kind::Float).transpose(-1, -2)) * rig.mesh_scale;
    let raw_rconf = (-(lsr_acc / &cnt_safe)).sigmoid();
    let raw_pconf = (-(lsp_acc / &cnt_safe)).sigmoid();
    let (p_rconf, p_pconf) = if !cfg.monocular {
        let occ_gate = (-&obs_ratio_all + 1.0).clamp(0.0, 1.0).square();
        (raw_rconf * &occ_gate, raw_pconf * &occ_gate)
    } else {
        (raw_rconf, raw_pconf)
    };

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
            let prev_r = Tensor::cat(&[&j_rot.narrow(0, 0, 1), &j_rot.narrow(0, 0, t_len - 1)], 0);
            let next_r = Tensor::cat(
                &[
                    &j_rot.narrow(0, 1, t_len - 1),
                    &j_rot.narrow(0, t_len - 1, 1),
                ],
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
        *j_rot = Tensor::cat(&j_ch, 0);
        *g_rot = Tensor::cat(&g_ch, 0);
        *g_t = Tensor::cat(&t_ch, 0);
    }

    if cfg.temporal && cfg.solver_cfg.rts_smooth && t_len > 2 {
        let (trans_prec, joint_prec) = video_observation_precision(rig, corr);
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
        *g_t = rts_smooth_cv(
            &(&*g_t / sc_m),
            &trans_prec.unsqueeze(-1).expand([t_len, 3], false),
            q_t,
        ) * sc_m;
        *j_rot = rts_smooth_so3_manifold(j_rot, &joint_prec, q_r, 4);
    }

    Ok(PriorPriors {
        jrot: p_jrot,
        rconf: p_rconf,
        jpos: p_jpos,
        pconf: p_pconf,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_single_cocrop_pass(
    model: &NocsPoseNet,
    canonical: &MotionCanonical,
    frames: &[PairedFrame],
    views_use: &[&str],
    cfg: &VideoInferConfig,
    cas_req: &[[f32; 4]],
    pred_verts: &Tensor,
    v_albedo: &Tensor,
    bg_col: &Tensor,
    rest_can: &CanonTokens,
    vj_c_rest: Option<&Tensor>,
    do_xm: bool,
    w2c_all: &Tensor,
    k_all: &Tensor,
    res_all: &Tensor,
    near_all: &Tensor,
    far_all: &Tensor,
    pred_z_p1: &Tensor,
    pred_cz_p1: &Tensor,
    pred_fg_p1: &Tensor,
    extract_cfg: SolverConfig,
    device: Device,
) -> Result<(Correspondences, Tensor), String> {
    let rig = &canonical.rig;
    let img_size = model.cfg.img_size;
    let out_size = model.cfg.out_size;
    let grid_size = img_size / 16;
    let t_len = frames.len() as i64;
    let v_u = views_use.len();

    let (q_cas, cas_act) = load_cropped_rgb_clip(frames, views_use, cas_req, img_size, device)?;
    let cas_flat: Vec<f32> = cas_act.iter().flat_map(|b| b.iter().copied()).collect();
    let cas_t = Tensor::from_slice(&cas_flat)
        .reshape([t_len, v_u as i64, 4])
        .to_device(device);
    let (k_cas, res_cas, ray_bounds_cas) = crop_pinhole_camera(k_all, res_all, &cas_t);

    let (mut dn_l, mut dcn_l, mut dfg_l) = (Vec::new(), Vec::new(), Vec::new());
    for ti in 0..t_len {
        let w2c_t = w2c_all.narrow(0, ti, 1);
        let k_t = k_cas.narrow(0, ti, 1);
        let res_t = res_cas.narrow(0, ti, 1);
        let pv_t = pred_verts.narrow(0, ti, 1);
        let (near_t, far_t) = posed_camera_near_far(
            &w2c_t,
            &pv_t,
            rig.mesh_scale,
            &near_all.narrow(0, ti, 1),
            &far_all.narrow(0, ti, 1),
        );
        let q_t = q_cas.narrow(0, ti, 1);
        let posed_c = render_posed_canonical_frame(
            rig,
            &pv_t,
            v_albedo,
            bg_col,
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
        let (vj_q_t, vj_c_t) = if let (Some(vj_enc), Some(vcr)) = (model.vjepa.as_ref(), vj_c_rest)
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
    let (dz_cas, dcz_cas) = crop_calibrated_depth(pred_z_p1, pred_cz_p1, pred_fg_p1, &cas_t, 0.35);
    let corr_cas = extract_correspondences(
        rig,
        &dn_cas,
        &dz_cas,
        &dcn_cas,
        &dcz_cas,
        &dfg_cas,
        w2c_all,
        &k_cas,
        &res_cas,
        near_all,
        far_all,
        extract_cfg,
    );
    Ok((corr_cas, ray_bounds_cas))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_stage2_cascade(
    model: &NocsPoseNet,
    canonical: &MotionCanonical,
    frames: &[PairedFrame],
    views_use: &[&str],
    cfg: &VideoInferConfig,
    run_mono_cascade: bool,
    pass2_boxes: &[[f32; 4]],
    pred_verts: &Tensor,
    pred_j3d: &Tensor,
    w2c_all: &Tensor,
    k_all: &Tensor,
    res_all: &Tensor,
    near_all: &Tensor,
    far_all: &Tensor,
    pred_z_p1: &Tensor,
    pred_cz_p1: &Tensor,
    pred_fg_p1: &Tensor,
    base_corr: &Correspondences,
    priors: Option<&PriorPriors>,
    device: Device,
) -> Result<(Tensor, Tensor, Tensor, usize), String> {
    let rig = &canonical.rig;
    let img_size = model.cfg.img_size;
    let t_len = frames.len() as i64;
    let v_u = views_use.len();

    let (v_albedo, bg_col) = bake_vertex_albedo_from_canonical(canonical, 512, 24)?;
    let do_xm = !cfg.monocular && v_u == 2 && needs_stereo_x_mirror(&w2c_all.narrow(0, 0, 1));
    let rest_can = if do_xm {
        canonical.mirrored.as_ref().unwrap_or(&canonical.tokens)
    } else {
        &canonical.tokens
    };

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

    let (corr_merged, n_clusters_used) = if cfg.multi_roi_cascade && !cfg.monocular && v_u == 2 {
        let mut clusters = compute_rig_agnostic_distal_clusters(rig);
        let mut boxes_list: Vec<Vec<[f32; 4]>> = clusters
            .iter()
            .map(|cm| {
                compute_cluster_roi_boxes(
                    pred_j3d,
                    cm,
                    &rig.root_joints,
                    w2c_all,
                    k_all,
                    res_all,
                    cfg.multi_roi_zoom_lo,
                    cfg.multi_roi_zoom_hi,
                    0.16,
                    5,
                )
            })
            .collect();
        // Collapse redundant 2nd ROI if both cluster boxes heavily overlap (compact rig)
        if clusters.len() == 2 && boxes_mean_iou(&boxes_list[0], &boxes_list[1]) > 0.72 {
            let union_m: Vec<bool> = clusters[0]
                .iter()
                .zip(clusters[1].iter())
                .map(|(&a, &b)| a || b)
                .collect();
            let union_b = compute_cluster_roi_boxes(
                pred_j3d,
                &union_m,
                &rig.root_joints,
                w2c_all,
                k_all,
                res_all,
                cfg.multi_roi_zoom_lo,
                cfg.multi_roi_zoom_hi,
                0.16,
                5,
            );
            clusters = vec![union_m];
            boxes_list = vec![union_b];
        }
        let roi_extract_cfg = SolverConfig {
            max_fg_points_per_view: 512,
            distal_stratify_bonus: cfg.solver_cfg.distal_stratify_bonus.min(256),
            ..cfg.solver_cfg
        };
        let mut merged = base_corr.narrow_batch(0, t_len);
        for (cm, cas_req) in clusters.iter().zip(boxes_list.iter()) {
            let (corr_r, _) = run_single_cocrop_pass(
                model,
                canonical,
                frames,
                views_use,
                cfg,
                cas_req,
                pred_verts,
                &v_albedo,
                &bg_col,
                rest_can,
                vj_c_rest.as_ref(),
                do_xm,
                w2c_all,
                k_all,
                res_all,
                near_all,
                far_all,
                pred_z_p1,
                pred_cz_p1,
                pred_fg_p1,
                roi_extract_cfg,
                device,
            )?;
            merged = merge_correspondences_filtered(&merged, &corr_r, cm, 1.25, 0.35, Some(rig))?;
        }
        (merged, clusters.len())
    } else {
        let cas_req = if run_mono_cascade && cfg.mono_cascade_mode == "full" {
            pass2_boxes.to_vec()
        } else {
            compute_distal_cascade_roi_boxes(
                rig, pred_verts, w2c_all, k_all, res_all, 2.0, 2.4, 0.16, 5,
            )
        };
        let (corr_cas, ray_bounds_cas) = run_single_cocrop_pass(
            model,
            canonical,
            frames,
            views_use,
            cfg,
            &cas_req,
            pred_verts,
            &v_albedo,
            &bg_col,
            rest_can,
            vj_c_rest.as_ref(),
            do_xm,
            w2c_all,
            k_all,
            res_all,
            near_all,
            far_all,
            pred_z_p1,
            pred_cz_p1,
            pred_fg_p1,
            cfg.solver_cfg,
            device,
        )?;
        let merged = if run_mono_cascade && cfg.mono_cascade_mode == "full" {
            corr_cas
        } else {
            let all_on = Tensor::ones([t_len, v_u as i64], (Kind::Bool, device));
            merge_correspondences_roi(base_corr, &corr_cas, &ray_bounds_cas, &all_on, 1.5, 0.04)?
        };
        (merged, 1)
    };

    let p_jr = priors.map(|p| &p.jrot);
    let p_rc = priors.map(|p| &p.rconf);
    let p_jp = priors.map(|p| &p.jpos);
    let p_pc = priors.map(|p| &p.pconf);
    let (jr, gr, gt) = if cfg.temporal && t_len > 1 {
        solve_video_lm_full(rig, &corr_merged, cfg.solver_cfg, 2, p_jr, p_rc, p_jp, p_pc)?
    } else {
        solve_poses_lm_full(
            rig,
            &corr_merged,
            cfg.solver_cfg,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            p_jr,
            p_rc,
            p_jp,
            p_pc,
        )?
    };
    Ok((jr, gr, gt, n_clusters_used))
}
