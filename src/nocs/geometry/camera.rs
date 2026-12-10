//! Camera projection, native CUDA front-surface NOCS/RGB rasterization, and Plücker rays.

use crate::kernels;
use tch::{Kind, Tensor};

pub fn project_points(points: &Tensor, w2c: &Tensor, k: &Tensor) -> (Tensor, Tensor) {
    let cv = points
        .unsqueeze(1)
        .matmul(&w2c.narrow(-2, 0, 3).narrow(-1, 0, 3).transpose(-1, -2))
        + w2c.narrow(-2, 0, 3).select(-1, 3).unsqueeze(-2);
    let z = cv.select(-1, 2);
    let img = cv.matmul(&k.transpose(-1, -2));
    let denom = z.where_self(&z.abs().gt(1e-6), &Tensor::ones_like(&z));
    let xy = img.narrow(-1, 0, 2) / denom.unsqueeze(-1);
    (xy, z)
}

pub struct RasterResult {
    pub nocs: Tensor,  // [B, C, 3, S, S]
    pub z_abs: Tensor, // [B, C, 1, S, S]
    pub z_rel: Tensor, // [B, C, 1, S, S]
    pub valid: Tensor, // [B, C, 1, S, S]
    pub fg: Tensor,    // [B, C, 1, S, S]
}

#[allow(clippy::too_many_arguments)]
pub fn rasterize_front_nocs_depth(
    posed_vertices: &Tensor,
    rest_nocs: &Tensor,
    faces: &Tensor,
    w2c: &Tensor,
    k: &Tensor,
    res: &Tensor,
    near: &Tensor,
    far: &Tensor,
    mesh_scale: f64,
    out_size: i64,
    fg_mask: Option<&Tensor>,
    cull_backfaces: bool,
    depth_envelope_ratio: f64,
) -> Result<RasterResult, String> {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let bv = b * c;

    let (nocs_raw, z_abs, valid_f) = kernels::nocs_rasterize(
        posed_vertices,
        rest_nocs,
        faces,
        w2c,
        k,
        res,
        near,
        far,
        out_size,
        cull_backfaces,
    )?;

    let mut valid = valid_f.gt(0.5);
    let z_flat = z_abs.reshape([bv, 1, out_size, out_size]);
    let mut valid_flat = valid.reshape([bv, 1, out_size, out_size]);

    if depth_envelope_ratio > 0.0 {
        let big = Tensor::full_like(&z_flat, 1e6);
        let z_for_min = z_flat.where_self(&valid_flat, &big);
        let local_min = -(-z_for_min).max_pool2d([5, 5], [1, 1], [2, 2], [1, 1], false);
        let env_ok = (&z_flat - local_min).le(depth_envelope_ratio * mesh_scale);
        valid_flat = valid_flat.logical_and(&env_ok);
    }

    let fg_out = if let Some(fgm) = fg_mask {
        let fg_r = fgm
            .reshape([bv, 1, fgm.size()[2], fgm.size()[3]])
            .to_kind(Kind::Float)
            .upsample_bilinear2d([out_size, out_size], false, None, None);
        valid_flat = valid_flat.logical_and(&fg_r.gt(0.5));
        fg_r.reshape([b, c, 1, out_size, out_size])
    } else {
        valid_flat
            .to_kind(Kind::Float)
            .reshape([b, c, 1, out_size, out_size])
    };

    valid = valid_flat.reshape([b, c, 1, out_size, out_size]);
    let d_ref = (near + far) * 0.5;
    let z_rel_raw =
        ((&z_abs - d_ref.reshape([b, c, 1, 1, 1])) / mesh_scale.max(1e-4)).clamp(-4.0, 4.0);
    let zero_z = Tensor::zeros_like(&z_rel_raw);
    let zero_n = Tensor::zeros_like(&nocs_raw);
    let z_rel = z_rel_raw.where_self(&valid, &zero_z);
    let nocs = nocs_raw.where_self(&valid, &zero_n);

    Ok(RasterResult {
        nocs,
        z_abs,
        z_rel,
        valid: valid.to_kind(Kind::Float),
        fg: fg_out,
    })
}

/// Rasterize per-view shaded vertex RGB composited over `bg_rgb`, with optional 2x2 SSAA antialiasing.
/// Returns `(rgb [B, C, 3, S, S], fg [B, C, 1, S, S])` in `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_mesh_rgb(
    posed_vertices: &Tensor, // [B, V, 3]
    vertex_rgb: &Tensor,     // [B, C, V, 3]
    bg_rgb: &Tensor,         // [3]
    faces: &Tensor,          // [F, 3]
    w2c: &Tensor,            // [B, C, 4, 4]
    k: &Tensor,              // [B, C, 3, 3]
    res: &Tensor,            // [B, C, 2]
    near: &Tensor,           // [B, C]
    far: &Tensor,            // [B, C]
    out_size: i64,
    antialias: bool,
    cull_backfaces: bool,
) -> Result<(Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let scale = if antialias { 2i64 } else { 1i64 };
    let render_s = out_size * scale;
    let (rgb_hi, fg_hi) = kernels::nocs_rasterize_rgb(
        posed_vertices,
        vertex_rgb,
        bg_rgb,
        faces,
        w2c,
        k,
        res,
        near,
        far,
        render_s,
        cull_backfaces,
    )?;
    if scale > 1 {
        let bv = b * c;
        let rgb_ds = rgb_hi
            .reshape([bv, 3, render_s, render_s])
            .avg_pool2d([scale, scale], [scale, scale], [0, 0], false, true, None)
            .reshape([b, c, 3, out_size, out_size])
            .clamp(0.0, 1.0);
        let fg_ds = fg_hi
            .reshape([bv, 1, render_s, render_s])
            .avg_pool2d([scale, scale], [scale, scale], [0, 0], false, true, None)
            .reshape([b, c, 1, out_size, out_size])
            .clamp(0.0, 1.0);
        Ok((rgb_ds, fg_ds))
    } else {
        Ok((rgb_hi.clamp(0.0, 1.0), fg_hi.clamp(0.0, 1.0)))
    }
}

pub fn fill_canonical_patch_geometry(
    nocs_hi: &Tensor,  // [B, C, 3, H, W]
    z_rel_hi: &Tensor, // [B, C, 1, H, W]
    valid_hi: &Tensor, // [B, C, 1, H, W]
    grid_size: i64,
    fill_steps: usize,
) -> (Tensor, Tensor, Tensor) {
    let _ng = tch::no_grad_guard();
    let s = nocs_hi.size();
    let (b, c, h, w) = (s[0], s[1], s[3], s[4]);
    let bv = b * c;
    let v = valid_hi.reshape([bv, 1, h, w]).to_kind(Kind::Float);
    let feat = Tensor::cat(
        &[
            nocs_hi.reshape([bv, 3, h, w]),
            z_rel_hi.reshape([bv, 1, h, w]),
        ],
        1,
    ) * &v;
    let v_sum = v.adaptive_avg_pool2d([grid_size, grid_size]);
    let f_sum = feat.adaptive_avg_pool2d([grid_size, grid_size]);
    let mut has = v_sum.gt(1e-6).to_kind(Kind::Float);
    let mut out = f_sum / v_sum.clamp_min(1e-6);

    for _ in 0..fill_steps {
        let n_sum = (&out * &has).avg_pool2d([3, 3], [1, 1], [1, 1], false, true, None);
        let w_sum = has.avg_pool2d([3, 3], [1, 1], [1, 1], false, true, None);
        let filled = n_sum / w_sum.clamp_min(1e-6);
        let newly = has.lt(0.5).logical_and(&w_sum.gt(1e-6));
        out = filled.where_self(&newly, &out);
        has = Tensor::ones_like(&has).where_self(&newly, &has);
    }
    out = out * &has;
    let nocs_p = out.narrow(1, 0, 3).reshape([b, c, 3, grid_size, grid_size]);
    let z_p = out.narrow(1, 3, 1).reshape([b, c, 1, grid_size, grid_size]);
    let m_p = has.reshape([b, c, 1, grid_size, grid_size]);
    (nocs_p, z_p, m_p)
}

pub fn compute_plucker_rays(w2c: &Tensor, k: &Tensor, res: &Tensor, grid_size: i64) -> Tensor {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let dev = w2c.device();
    let kind = w2c.kind();

    let r_c = w2c.narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t_c = w2c.narrow(-2, 0, 3).select(-1, 3);
    let r_c_inv = r_c.transpose(-1, -2);
    let t_c_inv = -r_c_inv.matmul(&t_c.unsqueeze(-1)).squeeze_dim(-1);

    let r_0 = r_c.narrow(1, 0, 1);
    let t_0 = t_c.narrow(1, 0, 1);
    let r_rel = r_0.matmul(&r_c_inv); // [B, C, 3, 3]
    let t_rel = r_0.matmul(&t_c_inv.unsqueeze(-1)).squeeze_dim(-1) + t_0; // [B, C, 3]

    let baseline = t_rel
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .amax([-1i64].as_slice(), true)
        .clamp_min(1e-3);
    let origins = t_rel / baseline.unsqueeze(-1); // [B, C, 3]

    let ys = (Tensor::arange(grid_size, (kind, dev)) + 0.5) / (grid_size as f64);
    let xs = (Tensor::arange(grid_size, (kind, dev)) + 0.5) / (grid_size as f64);
    let grid = Tensor::meshgrid_indexing(&[ys, xs], "ij");
    let yy = &grid[0];
    let xx = &grid[1];
    let u = xx.unsqueeze(0).unsqueeze(0) * res.select(-1, 0).unsqueeze(-1).unsqueeze(-1);
    let v = yy.unsqueeze(0).unsqueeze(0) * res.select(-1, 1).unsqueeze(-1).unsqueeze(-1);
    let ones = Tensor::ones_like(&u);
    let pix = Tensor::stack(&[&u, &v, &ones], -1); // [B, C, G, G, 3]

    let k_inv = Tensor::linalg_inv(k);
    let pix_flat = pix.reshape([b, c, grid_size * grid_size, 3]);
    let d_cam_raw = pix_flat.matmul(&k_inv.transpose(-1, -2));
    let d_cam = &d_cam_raw
        / d_cam_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-12);
    let dirs = d_cam
        .matmul(&r_rel.transpose(-1, -2))
        .reshape([b, c, grid_size, grid_size, 3]);
    let orig_exp = origins.unsqueeze(2).unsqueeze(2).expand_as(&dirs);
    let moments = orig_exp.linalg_cross(&dirs, -1);
    Tensor::cat(&[&dirs, &moments], -1)
        .permute([0, 1, 4, 2, 3])
        .contiguous()
}
