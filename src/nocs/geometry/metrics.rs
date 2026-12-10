//! R8-compatible validation and test evaluation metrics.

use super::{
    camera::project_points,
    rig::{PreparedNocsRig, fk_from_matrices, lbs_deform_points, sample_surface_anchors},
    so3::geodesic_degrees,
};
use serde::{Deserialize, Serialize};
use tch::{Kind, Tensor};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct R8Metrics {
    pub pairs: f64,
    pub root_error_degrees: f64,
    pub root_identity_degrees: f64,
    pub nonroot_error_degrees: f64,
    pub nonroot_identity_degrees: f64,
    pub nonroot_joint_count: f64,
    pub core_error_degrees: f64,
    pub core_identity_degrees: f64,
    pub local_rotation_error_degrees: f64,
    pub identity_local_rotation_error_degrees: f64,
    pub normalized_joint_3d_error: f64,
    pub identity_normalized_joint_3d_error: f64,
    pub surface_anchor_error_normalized: f64,
    pub surface_anchor_error_world: f64,
    pub mean_joint_pixel_error: f64,
    pub pck1: f64,
    pub pck2: f64,
    pub pck5: f64,
    #[serde(default)]
    pub nocs_l1: f64,
    #[serde(default)]
    pub z_l1: f64,
    #[serde(default)]
    pub fg_iou: f64,
}

fn polar_orthonormal_3x3(q: &Tensor) -> Tensor {
    let (u, _, v) = q.svd(false, true);
    let vt = v.transpose(-1, -2);
    let q0 = u.matmul(&vt);
    if Tensor::linalg_det(&q0).double_value(&[]) < 0.0 {
        let u_fix = u.copy();
        let last_col = -u_fix.select(1, 2);
        let _ = u_fix.select(1, 2).copy_(&last_col);
        u_fix.matmul(&vt)
    } else {
        q0
    }
}

fn fold_global_onto_single_root(
    rig: &PreparedNocsRig,
    joint_rot: &Tensor,
    global_rot: &Tensor,
) -> Tensor {
    let eff = joint_rot.copy();
    let r_idx = rig.root_joints[0] as i64;
    let r_node = rig.joint_nodes.int64_value(&[r_idx]);
    let q0_raw = rig
        .rest_world
        .select(0, r_node)
        .narrow(0, 0, 3)
        .narrow(1, 0, 3);
    let q0 = polar_orthonormal_3x3(&q0_raw);
    let folded = q0
        .transpose(0, 1)
        .unsqueeze(0)
        .matmul(global_rot)
        .matmul(&q0.unsqueeze(0))
        .matmul(&joint_rot.select(1, r_idx));
    let _ = eff.select(1, r_idx).copy_(&folded);
    eff
}

/// Exact R8-compatible validation/test metrics for one asset batch.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_r8_metrics(
    rig: &PreparedNocsRig,
    pred_joint_rot: &Tensor,          // [B, J, 3, 3]
    pred_global_trans: &Tensor,       // [B, 3]
    gt_joint_rot: &Tensor,            // [B, J, 3, 3]
    gt_global_rot: &Tensor,           // [B, 3, 3]
    gt_joints_3d: &Tensor,            // [B, J, 3]
    gt_anchors_3d: &Tensor,           // [B, S, 3]
    gt_joints_2d: &Tensor,            // [B, C, J, 2]
    annotated: &Tensor,               // [B, C, J] bool
    in_frame: &Tensor,                // [B, C, J] bool
    w2c: &Tensor,                     // [B, C, 4, 4]
    k: &Tensor,                       // [B, C, 3, 3]
    res: &Tensor,                     // [B, C, 2]
    near: &Tensor,                    // [B, C]
    far: &Tensor,                     // [B, C]
    pred_global_rot: Option<&Tensor>, // [B, 3, 3]
) -> Result<R8Metrics, String> {
    let _ng = tch::no_grad_guard();
    let s = pred_joint_rot.size();
    let (b, j) = (s[0], s[1]);
    let dev = pred_joint_rot.device();
    let kind = pred_joint_rot.kind();
    let eye3 = Tensor::eye(3, (kind, dev));
    let eye3_b = eye3.unsqueeze(0).expand([b, 3, 3], false);
    let p_grot = match pred_global_rot {
        Some(gr) => gr.shallow_clone(),
        None => eye3_b.shallow_clone(),
    };

    let eff_pred_rot = if rig.root_joints.len() == 1 {
        fold_global_onto_single_root(rig, pred_joint_rot, &p_grot)
    } else {
        pred_joint_rot.copy()
    };

    let eff_gt_rot = if rig.root_joints.len() == 1
        && geodesic_degrees(gt_global_rot, &eye3_b)
            .amax(&[0i64], false)
            .double_value(&[])
            > 1e-3
    {
        fold_global_onto_single_root(rig, gt_joint_rot, gt_global_rot)
    } else {
        gt_joint_rot.copy()
    };

    let rot_err = geodesic_degrees(&eff_pred_rot, &eff_gt_rot); // [B, J]
    let id_err = geodesic_degrees(
        &eye3.unsqueeze(0).unsqueeze(0).expand([b, j, 3, 3], false),
        &eff_gt_rot,
    ); // [B, J]

    let mut root_vec = vec![false; j as usize];
    for &r in &rig.root_joints {
        root_vec[r] = true;
    }
    let root_idx_vec: Vec<i64> = root_vec
        .iter()
        .enumerate()
        .filter_map(|(i, &is_r)| is_r.then_some(i as i64))
        .collect();
    let nonroot_idx_vec: Vec<i64> = root_vec
        .iter()
        .enumerate()
        .filter_map(|(i, &is_r)| (!is_r).then_some(i as i64))
        .collect();

    let (_, pred_jw) =
        fk_from_matrices(rig, pred_joint_rot, Some(&p_grot), Some(pred_global_trans));
    let pred_j3d = pred_jw.narrow(2, 0, 3).select(3, 3); // [B, J, 3]
    let pred_verts = lbs_deform_points(
        &pred_jw,
        &rig.inverse_bind,
        &rig.vertices,
        &rig.skin_indices,
        &rig.skin_weights,
    )?;
    let pred_anchors = sample_surface_anchors(rig, &pred_verts);

    let j3d_err = (&pred_j3d - gt_joints_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);
    let id_j3d_err = (rig.rest_joints.unsqueeze(0) - gt_joints_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);
    let anc_err = (&pred_anchors - gt_anchors_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);

    let (xy, depth) = project_points(&pred_j3d, w2c, k);
    let eligible = annotated.logical_and(in_frame);
    let px_dist = (&xy - gt_joints_2d).linalg_norm(2.0, [-1i64].as_slice(), false, None);
    let valid = px_dist
        .isfinite()
        .logical_and(&depth.gt_tensor(&near.unsqueeze(-1)))
        .logical_and(&depth.lt_tensor(&far.unsqueeze(-1)));
    let inf_t = Tensor::full_like(&px_dist, f64::INFINITY);
    let px_dist_valid = px_dist.where_self(&valid, &inf_t);
    let norm_px = px_dist_valid / res.amax([-1i64].as_slice(), false).unsqueeze(-1);

    let elig_f = eligible
        .to_kind(Kind::Float)
        .sum(Kind::Float)
        .clamp_min(1.0)
        .double_value(&[]);
    let finite_elig = eligible.logical_and(&px_dist.isfinite());
    let mean_px = if finite_elig.any().int64_value(&[]) != 0 {
        px_dist
            .masked_select(&finite_elig)
            .mean(Kind::Float)
            .double_value(&[])
    } else {
        f64::NAN
    };

    let subset_mean = |idx_vec: &[i64]| -> (f64, f64) {
        if idx_vec.is_empty() {
            return (0.0, 0.0);
        }
        let idx = Tensor::from_slice(idx_vec).to_device(dev);
        (
            rot_err
                .index_select(1, &idx)
                .mean(Kind::Float)
                .double_value(&[]),
            id_err
                .index_select(1, &idx)
                .mean(Kind::Float)
                .double_value(&[]),
        )
    };
    let (root_err, root_id) = subset_mean(&root_idx_vec);
    let (nonroot_err, nonroot_id) = subset_mean(&nonroot_idx_vec);

    let core_idx = rig.core_mask.nonzero().squeeze_dim(-1);
    let (core_err, core_id) = if core_idx.numel() > 0 {
        (
            rot_err
                .index_select(1, &core_idx)
                .mean(Kind::Float)
                .double_value(&[]),
            id_err
                .index_select(1, &core_idx)
                .mean(Kind::Float)
                .double_value(&[]),
        )
    } else {
        (0.0, 0.0)
    };

    let pck = |thresh: f64| -> f64 {
        norm_px
            .le(thresh)
            .logical_and(&eligible)
            .to_kind(Kind::Float)
            .sum(Kind::Float)
            .double_value(&[])
            / elig_f
    };

    Ok(R8Metrics {
        pairs: b as f64,
        root_error_degrees: root_err,
        root_identity_degrees: root_id,
        nonroot_error_degrees: nonroot_err,
        nonroot_identity_degrees: nonroot_id,
        nonroot_joint_count: nonroot_idx_vec.len() as f64,
        core_error_degrees: core_err,
        core_identity_degrees: core_id,
        local_rotation_error_degrees: rot_err.mean(Kind::Float).double_value(&[]),
        identity_local_rotation_error_degrees: id_err.mean(Kind::Float).double_value(&[]),
        normalized_joint_3d_error: (&j3d_err / rig.geometry_scale)
            .mean(Kind::Float)
            .double_value(&[]),
        identity_normalized_joint_3d_error: (&id_j3d_err / rig.geometry_scale)
            .mean(Kind::Float)
            .double_value(&[]),
        surface_anchor_error_normalized: (&anc_err / rig.geometry_scale)
            .mean(Kind::Float)
            .double_value(&[]),
        surface_anchor_error_world: anc_err.mean(Kind::Float).double_value(&[]),
        mean_joint_pixel_error: mean_px,
        pck1: pck(0.01),
        pck2: pck(0.02),
        pck5: pck(0.05),
        nocs_l1: 0.0,
        z_l1: 0.0,
        fg_iou: 0.0,
    })
}
