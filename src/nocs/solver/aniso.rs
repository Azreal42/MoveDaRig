//! Lever-arm-proportional anisotropic null-space regularization metrics for monocular LM.

use super::config::SolverConfig;
use tch::{Device, Kind, Tensor};

pub(super) struct AnisoMetrics {
    pub(super) reg: Tensor,           // [B, J, 3, 3]
    pub(super) temp: Option<Tensor>,  // [B, J, 3, 3]
    pub(super) prior: Option<Tensor>, // [B, J, 3, 3]
}

pub(super) fn embed_blk_diag(blk: &Tensor, b: i64, j: i64, d: i64, dev: Device) -> Tensor {
    let kind = Kind::Float;
    let blk_mat = Tensor::zeros([b, 3 * j, 3 * j], (kind, dev));
    let _ = blk_mat
        .view([b, j, 3, j, 3])
        .diagonal(0, 1, 3)
        .copy_(&blk.permute([0, 2, 3, 1]));
    let out = Tensor::zeros([b, d, d], (kind, dev));
    let _ = out.narrow(1, 0, 3 * j).narrow(2, 0, 3 * j).copy_(&blk_mat);
    out
}

pub(super) fn init_aniso_metrics(
    eye3: &Tensor,
    b: i64,
    j: i64,
    reg_j: &Tensor,
    has_temp: bool,
    w_prior_rot: Option<&Tensor>,
    cfg: SolverConfig,
) -> AnisoMetrics {
    let eye_bj = eye3.view([1, 1, 3, 3]).expand([b, j, 3, 3], false);
    AnisoMetrics {
        reg: reg_j.unsqueeze(-1).unsqueeze(-1) * &eye_bj,
        temp: if has_temp && cfg.temporal_weight > 0.0 {
            Some(&eye_bj * cfg.temporal_weight)
        } else {
            None
        },
        prior: w_prior_rot.map(|wpr| wpr.unsqueeze(-1).unsqueeze(-1) * &eye_bj),
    }
}

/// Build per-joint 3x3 anisotropic metric matrices from the 2D data Hessian `H_2d`.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_aniso_from_h2(
    h2_mat: &Tensor,
    b: i64,
    j: i64,
    nonroot_f: &Tensor,
    reg_j: &Tensor,
    has_temp: bool,
    w_prior_rot: Option<&Tensor>,
    cfg: SolverConfig,
) -> AnisoMetrics {
    let h2_blk = h2_mat
        .narrow(1, 0, 3 * j)
        .narrow(2, 0, 3 * j)
        .contiguous()
        .view([b, j, 3, j, 3])
        .diagonal(0, 1, 3)
        .permute([0, 3, 1, 2])
        .contiguous();
    let h2_sym = (&h2_blk + h2_blk.transpose(-1, -2)) * 0.5;
    let (evals, evecs) = h2_sym.linalg_eigh("L");
    let lam_p = evals.clamp_min(0.0);
    let lam2 = lam_p.square();
    let tau2 = cfg.mono_aniso_tau * cfg.mono_aniso_tau;
    let s_obs = &lam2 / (&lam2 + tau2); // [B, J, 3] in [0, 1]
    let nr_j1 = nonroot_f.view([1, j, 1]);
    let ev_t = evecs.transpose(-1, -2);

    let r_hi = reg_j.unsqueeze(-1);
    let r_cap = r_hi.minimum(&(&lam_p * cfg.mono_aniso_reg_inplane).clamp_min(0.15));
    let r_eigs = (&r_hi * (-&s_obs + 1.0) + &r_cap * &s_obs) * &nr_j1;
    let reg = evecs.matmul(&(r_eigs.unsqueeze(-1) * &ev_t));

    let temp = if has_temp && cfg.temporal_weight > 0.0 {
        let wt = Tensor::full_like(&lam_p, cfg.temporal_weight);
        let t_cap = wt.minimum(&(&lam_p * cfg.mono_aniso_temp_ratio).clamp_min(0.8));
        let s_nr = &s_obs * &nr_j1;
        let t_eigs = &wt * (-&s_nr + 1.0) + &t_cap * &s_nr;
        Some(evecs.matmul(&(t_eigs.unsqueeze(-1) * &ev_t)))
    } else {
        None
    };

    let prior = w_prior_rot.map(|wpr| {
        let p_hi = wpr.unsqueeze(-1);
        let p_cap = p_hi.minimum(&(&lam_p * cfg.mono_aniso_p3_damp));
        let p_eigs = &p_hi * (-&s_obs + 1.0) + &p_cap * &s_obs;
        evecs.matmul(&(p_eigs.unsqueeze(-1) * &ev_t))
    });

    AnisoMetrics { reg, temp, prior }
}
