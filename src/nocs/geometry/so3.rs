//! Lie-algebra `SO(3)` / `so(3)` primitives (skew-symmetric, Rodrigues exp, log, geodesic).

use std::f64::consts::PI;
use tch::Tensor;

pub fn skew_symmetric(v: &Tensor) -> Tensor {
    let mut s = v.size();
    let x = v.select(-1, 0);
    let y = v.select(-1, 1);
    let z = v.select(-1, 2);
    let zero = Tensor::zeros_like(&x);
    let flat = Tensor::stack(
        &[&zero, &(-&z), &y, &z, &zero, &(-&x), &(-&y), &x, &zero],
        -1,
    );
    let last = s.len() - 1;
    s[last] = 3;
    s.push(3);
    flat.reshape(&s)
}

pub fn rodrigues_exp(omega: &Tensor) -> Tensor {
    let skew = skew_symmetric(omega);
    let sq = omega
        .square()
        .sum_dim_intlist([-1i64].as_slice(), false, None);
    let theta = sq.clamp_min(1e-8).sqrt();
    let a_series: Tensor = &sq * (&sq * (-&sq / 5040.0 + 1.0 / 120.0) - 1.0 / 6.0) + 1.0;
    let b_series: Tensor = &sq * (&sq * (-&sq / 40320.0 + 1.0 / 720.0) - 1.0 / 24.0) + 0.5;
    let small = sq.lt(1e-4);
    let a = a_series.where_self(&small, &(theta.sin() / &theta));
    let b = b_series.where_self(&small, &((-theta.cos() + 1.0) / sq.clamp_min(1e-8)));
    let eye = Tensor::eye(3, (omega.kind(), omega.device()));
    eye + a.unsqueeze(-1).unsqueeze(-1) * &skew + b.unsqueeze(-1).unsqueeze(-1) * skew.matmul(&skew)
}

pub fn so3_log(r: &Tensor) -> Tensor {
    let trace = r.select(-2, 0).select(-1, 0)
        + r.select(-2, 1).select(-1, 1)
        + r.select(-2, 2).select(-1, 2);
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7);
    let theta = cos_t.acos();
    let vee = Tensor::stack(
        &[
            r.select(-2, 2).select(-1, 1) - r.select(-2, 1).select(-1, 2),
            r.select(-2, 0).select(-1, 2) - r.select(-2, 2).select(-1, 0),
            r.select(-2, 1).select(-1, 0) - r.select(-2, 0).select(-1, 1),
        ],
        -1,
    );
    let small = theta.lt(1e-3);
    let scale = (theta.square() / 12.0 + 0.5)
        .where_self(&small, &(&theta / (theta.sin().clamp_min(1e-7) * 2.0)));
    vee * scale.unsqueeze(-1)
}

pub fn geodesic_degrees(r_pred: &Tensor, r_gt: &Tensor) -> Tensor {
    let rel = r_pred.transpose(-1, -2).matmul(r_gt);
    let trace = rel.select(-2, 0).select(-1, 0)
        + rel.select(-2, 1).select(-1, 1)
        + rel.select(-2, 2).select(-1, 2);
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_t.acos() * (180.0 / PI)
}
