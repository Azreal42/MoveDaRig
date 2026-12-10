//! Training loss and diagnostic metrics for `RigAgnosticJointPrior`.

use super::descriptors::{JointPriorLossMetrics, JointPriorOutput, RigGraphDescriptors};
use crate::nocs::geometry::{geodesic_degrees, so3_log};
use tch::{Kind, Tensor};

fn smooth_l1_none(pred: &Tensor, target: &Tensor, beta: f64) -> Tensor {
    let diff = (pred - target).abs();
    let quad = diff.square() * (0.5 / beta);
    let lin = &diff - 0.5 * beta;
    quad.where_self(&diff.lt(beta), &lin)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_joint_prior_loss(
    pred: &JointPriorOutput,
    desc: &RigGraphDescriptors,
    gt_r_root_rel: &Tensor, // [B, J, 3, 3]
    gt_p_root_rel: &Tensor, // [B, J, 3]
    obs_ratio: Option<&Tensor>,
    temporal_clip: bool,
    rot_weight: f64,
    vel_weight: f64,
) -> (Tensor, JointPriorLossMetrics) {
    let s = gt_r_root_rel.size();
    let (b, j) = (s[0], s[1]);
    let dev = gt_r_root_rel.device();
    let nr = desc.nonroot_mask.unsqueeze(0).to_kind(Kind::Float);
    let w_j = match obs_ratio {
        Some(o) => &nr * (1.0 + 1.5 * (-o.to_kind(Kind::Float).clamp(0.0, 1.0) + 1.0)),
        None => nr.expand([b, j], false),
    };
    let w_sum = w_j.sum(Kind::Float).clamp_min(1.0);

    let gt_pf = gt_p_root_rel.to_kind(Kind::Float);
    let e_pos = smooth_l1_none(&pred.pos_root_rel, &gt_pf, 0.04).sum_dim_intlist(
        [-1i64].as_slice(),
        false,
        None,
    );
    let sp = &pred.log_sigma_pos;
    let l_pos_dir = (&e_pos * &w_j).sum(Kind::Float) / &w_sum;
    let l_pos_unc = ((&e_pos * (-sp).exp() + sp * 0.15) * &w_j).sum(Kind::Float) / &w_sum;
    let loss_pos = l_pos_dir * 0.75 + l_pos_unc * 0.25;

    let gt_rf = gt_r_root_rel.to_kind(Kind::Float);
    let r_err = gt_rf.transpose(-1, -2).matmul(&pred.r_root_rel);
    let ang_err = so3_log(&r_err).linalg_norm(2.0, [-1i64].as_slice(), false, None);
    let e_rot = smooth_l1_none(&ang_err, &Tensor::zeros_like(&ang_err), 0.12);
    let sr = &pred.log_sigma_rot;
    let l_rot_dir = (&e_rot * &w_j).sum(Kind::Float) / &w_sum;
    let l_rot_unc = ((&e_rot * (-sr).exp() + sr * 0.15) * &w_j).sum(Kind::Float) / &w_sum;
    let loss_rot = l_rot_dir * 0.75 + l_rot_unc * 0.25;

    let loss_vel = if temporal_clip && b > 1 {
        let pred_v = so3_log(
            &pred
                .r_root_rel
                .narrow(0, 0, b - 1)
                .transpose(-1, -2)
                .matmul(&pred.r_root_rel.narrow(0, 1, b - 1)),
        );
        let gt_v = so3_log(
            &gt_rf
                .narrow(0, 0, b - 1)
                .transpose(-1, -2)
                .matmul(&gt_rf.narrow(0, 1, b - 1)),
        );
        let lv_r = smooth_l1_none(&pred_v, &gt_v, 0.08).mean(Kind::Float);
        let lv_p = smooth_l1_none(
            &(pred.pos_root_rel.narrow(0, 1, b - 1) - pred.pos_root_rel.narrow(0, 0, b - 1)),
            &(gt_pf.narrow(0, 1, b - 1) - gt_pf.narrow(0, 0, b - 1)),
            0.03,
        )
        .mean(Kind::Float);
        lv_r + lv_p
    } else {
        Tensor::zeros([], (Kind::Float, dev))
    };

    let total = &loss_pos + &loss_rot * rot_weight + &loss_vel * vel_weight;
    let metrics = tch::no_grad(|| {
        let nr_sum = nr.expand([b, j], false).sum(Kind::Float).clamp_min(1.0);
        let pos_l2 =
            ((&pred.pos_root_rel - &gt_pf).linalg_norm(2.0, [-1i64].as_slice(), false, None) * &nr)
                .sum(Kind::Float)
                / &nr_sum;
        let geo = geodesic_degrees(&pred.r_root_rel, &gt_rf);
        let rot_deg = (&geo * &nr).sum(Kind::Float) / &nr_sum;
        let occ_rot = match obs_ratio {
            Some(o) if o.lt(0.25).any().int64_value(&[]) != 0 => {
                let occ_m = o.lt(0.25).to_kind(Kind::Float) * &nr;
                (&geo * &occ_m).sum(Kind::Float) / occ_m.sum(Kind::Float).clamp_min(1.0)
            }
            _ => rot_deg.shallow_clone(),
        };
        JointPriorLossMetrics {
            jp_loss: total.double_value(&[]),
            jp_pos_norm: pos_l2.double_value(&[]),
            jp_rot_deg: rot_deg.double_value(&[]),
            jp_occ_rot_deg: occ_rot.double_value(&[]),
            jp_vel: loss_vel.double_value(&[]),
        }
    });
    (total, metrics)
}
