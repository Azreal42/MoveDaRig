//! End-to-end paired video inference orchestrator (`Pass-1 -> Pass-2 -> Pass-3 -> Stage-1 -> P3 -> Cascade -> Metrics`).

use super::super::{
    geometry::{
        PreparedNocsRig, fk_from_matrices, geodesic_degrees, lbs_deform_points, project_points,
        rasterize_front_nocs_depth,
    },
    model::NocsPoseNet,
    postprocess::{
        LoopWindow, RootMotionStats, extract_root_motion, find_seamless_loop, make_seamless_loop,
    },
    solver::{
        SolverConfig, detect_ground_contacts, extract_correspondences, merge_correspondences_roi,
        solve_poses_lm_full, solve_video_lm_full,
    },
};
use super::{
    DEFAULT_CASCADE_MIN_SOURCE_PX, VIEWS,
    camera::{
        camera_near_far, crop_calibrated_depth, crop_pinhole_camera, posed_camera_near_far,
        stack_frame_cameras,
    },
    cascade::predict_clip_nocs,
    crops::{
        compute_fg_crop_boxes, compute_local_roi_boxes, load_cropped_rgb_clip, load_rgb_tensor,
        tensor_quantile_f64,
    },
    io::{MotionCanonical, PairedFrame},
    stages::{run_p3_joint_prior_stage, run_stage2_cascade},
};
use crate::kernels;
use serde::{Deserialize, Serialize};
use std::time::Instant;
use tch::{Device, Kind, Tensor};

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
    pub multi_roi_cascade: bool,
    pub multi_roi_zoom_lo: f32,
    pub multi_roi_zoom_hi: f32,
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
            multi_roi_cascade: true,
            multi_roi_zoom_lo: 1.8,
            multi_roi_zoom_hi: 2.2,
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
    pub multi_roi_clusters: usize,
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

#[allow(clippy::too_many_arguments)]
fn compute_sequence_metrics(
    rig: &PreparedNocsRig,
    pred_verts: &Tensor,
    pred_fg: &Tensor,
    j_rot: &Tensor,
    pred_j3d: &Tensor,
    w2c_all: &Tensor,
    k_solve: &Tensor,
    res_solve: &Tensor,
    near_all: &Tensor,
    far_all: &Tensor,
    out_size: i64,
) -> Result<(f64, f64, usize, f64, f64, f64), String> {
    let out_t = pred_j3d.size()[0];
    let (near_eval, far_eval) =
        posed_camera_near_far(w2c_all, pred_verts, rig.mesh_scale, near_all, far_all);
    let rast_posed = rasterize_front_nocs_depth(
        pred_verts,
        &rig.rest_nocs,
        &rig.faces,
        w2c_all,
        k_solve,
        res_solve,
        &near_eval,
        &far_eval,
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

    let mut bone_drift_mm = 0.0f64;
    for (j, &p) in rig.joint_parents.iter().enumerate() {
        if p < 0 {
            continue;
        }
        let rest_len = (rig.rest_joints.select(0, j as i64) - rig.rest_joints.select(0, p))
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .double_value(&[]);
        let pred_len = (pred_j3d.select(1, j as i64) - pred_j3d.select(1, p)).linalg_norm(
            2.0,
            [-1i64].as_slice(),
            false,
            None,
        );
        let d_mm = (pred_len - rest_len).abs().max().double_value(&[]) * 1000.0;
        if d_mm > bone_drift_mm {
            bone_drift_mm = d_mm;
        }
    }
    Ok((
        sil_mean,
        sil_p10,
        sil_ge05,
        rot_vel_deg,
        j3d_vel_cm,
        bone_drift_mm,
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
    let (w2c_both, k_both, _res_both) =
        if frames[0].views.contains_key("front") && frames[0].views.contains_key("side") {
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
    let q_imgs_all = Tensor::stack(&img_rows, 0);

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
        multi_roi_clusters: 0,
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
            let (z_c, cz_c) =
                crop_calibrated_depth(&pred_z_p1, &pred_cz_p1, &pred_fg_p1, &p2_t, 0.35);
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
        && (cfg.mono_cascade_mode == "full" || min_src_px >= (cfg.cascade_min_source_px as f64));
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
            corr =
                merge_correspondences_roi(&corr, &corr_det, &ray_bounds_p3, &active_t, 1.0, 0.08)?;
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
    let priors = if use_jp {
        if let (Some(jp_mod), Some(cap)) = (model.joint_prior.as_ref(), prior_cap.as_ref()) {
            Some(run_p3_joint_prior_stage(
                jp_mod, cap, rig, &corr, cfg, &mut j_rot, &mut g_rot, &mut g_t, device,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    let (_, mut pred_jw) = fk_from_matrices(rig, &j_rot, Some(&g_rot), Some(&g_t));
    let mut pred_verts = lbs_deform_points(
        &pred_jw,
        &rig.inverse_bind,
        &rig.vertices,
        &rig.skin_indices,
        &rig.skin_weights,
    )?;

    // Stage-2 Native Co-Cropped Render-and-Compare Pose Cascade (Multi-ROI 2.0x stereo / single-ROI mono)
    if run_cascade {
        let stage1_j3d = pred_jw.narrow(-2, 0, 3).select(-1, 3);
        let (jr2, gr2, gt2, n_clusters) = run_stage2_cascade(
            model,
            canonical,
            frames,
            &views_use,
            cfg,
            run_mono_cascade,
            &pass2_boxes,
            &pred_verts,
            &stage1_j3d,
            &w2c_all,
            &k_all,
            &res_all,
            &near_all,
            &far_all,
            &pred_z_p1,
            &pred_cz_p1,
            &pred_fg_p1,
            &corr,
            priors.as_ref(),
            device,
        )?;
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
        zoom_diag.multi_roi_clusters = n_clusters;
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

    let (sil_mean, sil_p10, sil_ge05, rot_vel_deg, j3d_vel_cm, bone_drift_mm) =
        compute_sequence_metrics(
            rig,
            &pred_verts,
            &pred_fg,
            &j_rot,
            &pred_j3d,
            &w2c_all,
            &k_solve,
            &res_solve,
            &near_all,
            &far_all,
            out_size,
        )?;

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
