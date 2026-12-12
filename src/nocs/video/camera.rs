//! Camera near/far bounds, stereo X-mirror equivariance, Plücker clamping, and pinhole crop helpers.

use super::io::PairedFrame;
use tch::{Device, Kind, Tensor};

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

/// Re-center camera near/far bounds on the posed mesh when any posed vertex approaches
/// or crosses the rest-centered clipping margin; bit-exact no-op when unclipped.
pub fn posed_camera_near_far(
    w2c: &Tensor,         // [T, V, 4, 4]
    posed_verts: &Tensor, // [T, P, 3]
    mesh_scale: f64,
    rest_near: &Tensor,   // [T, V]
    rest_far: &Tensor,    // [T, V]
) -> (Tensor, Tensor) {
    let v_f = posed_verts.to_kind(w2c.kind());
    let r2 = w2c.narrow(-2, 0, 3).narrow(-1, 0, 3).select(-2, 2); // [T, V, 3]
    let t2 = w2c.narrow(-2, 0, 3).select(-1, 3).select(-1, 2); // [T, V]
    let z_cam = r2.matmul(&v_f.transpose(-1, -2)) + t2.unsqueeze(-1); // [T, V, P]
    let z_min = z_cam.amin([-1i64].as_slice(), false);
    let z_max = z_cam.amax([-1i64].as_slice(), false);
    let margin = 0.25 * mesh_scale;
    let clip_risk = z_min
        .lt_tensor(&(rest_near + margin))
        .logical_or(&z_max.gt_tensor(&(rest_far - margin)));
    if clip_risk.any().int64_value(&[]) == 0 {
        return (rest_near.shallow_clone(), rest_far.shallow_clone());
    }
    let vmin = v_f.amin([1i64].as_slice(), false);
    let vmax = v_f.amax([1i64].as_slice(), false);
    let posed_c = (&vmin + &vmax) * 0.5;
    let (near_p, far_p) = camera_near_far(w2c, &posed_c.unsqueeze(1), mesh_scale);
    let pad = 0.15 * mesh_scale;
    let near_safe = near_p.minimum(&(&z_min - pad)).clamp_min(0.05);
    let far_safe = far_p.maximum(&(&z_max + pad)).maximum(&(&near_safe + 0.1));
    (
        near_safe.where_self(&clip_risk, rest_near),
        far_safe.where_self(&clip_risk, rest_far),
    )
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
    let c1_w = -r1
        .transpose(-1, -2)
        .matmul(&t1.unsqueeze(-1))
        .squeeze_dim(-1);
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

pub(super) fn stack_frame_cameras(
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posed_camera_near_far_preserves_rest_and_unclips_approaching_mesh() {
        let dev = Device::Cpu;
        let mesh_center = Tensor::from_slice(&[0.0f32, 0.0, 0.91]).to_device(dev);
        let mesh_scale = 0.91f64;
        let w2c_one = Tensor::from_slice(&[
            1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.91, 0.0, 1.0, 0.0, 5.05, 0.0, 0.0, 0.0, 1.0,
        ])
        .reshape([1, 1, 4, 4])
        .to_device(dev);
        let w2c = w2c_one.expand([2, 1, 4, 4], false).contiguous();
        let (rest_near, rest_far) = camera_near_far(&w2c, &mesh_center, mesh_scale);
        let verts = Tensor::from_slice(&[
            -0.3f32, -0.15, 0.0, 0.3, 0.15, 1.82, -0.3, -2.90, 0.0, 0.3, -2.60, 1.82,
        ])
        .reshape([2, 2, 3])
        .to_device(dev);
        let (near_out, far_out) =
            posed_camera_near_far(&w2c, &verts, mesh_scale, &rest_near, &rest_far);
        assert_eq!(
            near_out.select(0, 0).double_value(&[0]),
            rest_near.select(0, 0).double_value(&[0])
        );
        assert_eq!(
            far_out.select(0, 0).double_value(&[0]),
            rest_far.select(0, 0).double_value(&[0])
        );
        assert!(near_out.select(0, 1).double_value(&[0]) < 2.05);
        assert!(far_out.select(0, 1).double_value(&[0]) > 2.55);
    }
}
