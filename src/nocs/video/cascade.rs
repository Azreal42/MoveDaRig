//! Vertex albedo baking, posed canonical rendering, and sliding-window neural NOCS clip prediction.

use super::super::{
    geometry::{
        PreparedNocsRig, compute_plucker_rays, fill_canonical_patch_geometry,
        rasterize_front_nocs_depth, rasterize_mesh_rgb,
    },
    io::normalize_imagenet,
    model::NocsPoseNet,
};
use super::{
    camera::{camera_near_far, clamp_plucker_k, mirror_world_x_camera, needs_stereo_x_mirror},
    crops::load_rgb_full_hwc,
    io::{CanonTokens, MotionCanonical},
};
use tch::{Kind, Tensor};

pub fn bake_vertex_albedo_from_canonical(
    canonical: &MotionCanonical,
    bake_res: i64,
    diffuse_steps: usize,
) -> Result<(Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let rig = &canonical.rig;
    let dev = rig.vertices.device();
    let verts = &rig.vertices;
    let faces_l = rig.faces.to_kind(Kind::Int64);
    let n_v = verts.size()[0];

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
    let z_front = rast_c.z_abs.select(0, 0);
    let valid_front = rast_c.valid.select(0, 0);

    let mut rgb_sum = Tensor::zeros_like(verts);
    let mut w_sum = Tensor::zeros([n_v, 1], (Kind::Float, dev));
    let mut bgs = Vec::with_capacity(2);

    for vi in 0..2i64 {
        let arr = load_rgb_full_hwc(&canonical.rgb_paths[vi as usize], dev)?;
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
            .unsqueeze(0);
        let samp = img_chw
            .grid_sampler(&grid, 0, 1, false)
            .select(0, 0)
            .select(1, 0)
            .transpose(0, 1);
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
            .logical_and(
                &(p_cam.select(1, 2) - z_samp)
                    .abs()
                    .le(0.04 * rig.mesh_scale),
            )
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
pub(super) fn render_posed_canonical_frame(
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

    let r_cam = w2c_1.select(0, 0).narrow(1, 0, 3).narrow(2, 0, 3);
    let n_cam = vn
        .unsqueeze(0)
        .expand([c, vn.size()[0], 3], false)
        .matmul(&r_cam.transpose(-1, -2));
    let l_raw = Tensor::from_slice(&[0.15f32, -0.35, -0.92]).to_device(dev);
    let l_dir = &l_raw
        / l_raw
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            .clamp_min(1e-6);
    let ndotl = (n_cam * l_dir.view([1, 1, 3]))
        .sum_dim_intlist([-1i64].as_slice(), false, None)
        .clamp(0.0, 1.0);
    let shade = (1.0 - shade_strength) + (1.3 * shade_strength) * ndotl;
    let v_col = (vertex_rgb.unsqueeze(0) * shade.unsqueeze(-1))
        .clamp(0.0, 1.0)
        .unsqueeze(0)
        .contiguous();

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
    let (cn_p, cz_p, cm_p) =
        fill_canonical_patch_geometry(&r_geo.nocs, &r_geo.z_rel, &r_geo.valid, grid_size, 6);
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

pub(super) struct PriorCapture {
    pub(super) q_tokens: Tensor,  // [T, V_u*G*G, D]
    pub(super) q_plk: Tensor,     // [T, V_u, 6, G, G]
    pub(super) pred_nocs: Tensor, // [T, V_u, 3, S, S]
    pub(super) pred_z: Tensor,    // [T, V_u, 1, S, S]
    pub(super) pred_fg: Tensor,   // [T, V_u, 1, S, S]
    pub(super) do_x_mirror: bool,
}

pub(super) struct ClipPredOut {
    pub(super) pred_nocs: Tensor,
    pub(super) pred_z: Tensor,
    pub(super) pred_cn: Tensor,
    pub(super) pred_cz: Tensor,
    pub(super) pred_fg: Tensor,
    pub(super) vj_c: Option<Tensor>,
    pub(super) prior_cap: Option<PriorCapture>,
}

type BatchedMaps = (Tensor, Tensor, Tensor, Tensor, Tensor, Option<Tensor>);

#[allow(clippy::too_many_arguments)]
fn run_batched_nocs_chunks(
    model: &NocsPoseNet,
    q_rgb_clip: &Tensor,
    q_plk_clip: &Tensor,
    can_eff: &CanonTokens,
    vj_clip: Option<&Tensor>,
    vj_c_ref: Option<&Tensor>,
    eff_bs: i64,
    want_tokens: bool,
) -> Result<BatchedMaps, String> {
    let t_len = q_rgb_clip.size()[0];
    let (mut pnl, mut pzl, mut pcnl, mut pczl, mut pfgl, mut qtl) = (
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let mut s_i = 0i64;
    while s_i < t_len {
        let e_i = (s_i + eff_bs).min(t_len);
        let b = e_i - s_i;
        let vj_sl = vj_clip.map(|v| v.narrow(0, s_i, b));
        let out = model.forward_v5_full(
            &q_rgb_clip.narrow(0, s_i, b),
            &can_eff.canon_rgb,
            &can_eff.canon_nocs,
            &can_eff.canon_z_rel,
            &can_eff.canon_mask,
            &q_plk_clip.narrow(0, s_i, b),
            &can_eff.canon_plucker,
            b,
            vj_sl.as_ref(),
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
    let q_tok = (!qtl.is_empty()).then(|| Tensor::cat(&qtl, 0));
    Ok((
        Tensor::cat(&pnl, 0),
        Tensor::cat(&pzl, 0),
        Tensor::cat(&pcnl, 0),
        Tensor::cat(&pczl, 0),
        Tensor::cat(&pfgl, 0),
        q_tok,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn predict_clip_nocs(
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
    let (mut pred_nocs, mut pred_z, mut pred_cn, mut pred_cz, mut pred_fg, q_tok_all) = if model
        .cfg
        .use_vjepa_v5
    {
        let vj_enc = model
            .vjepa
            .as_ref()
            .ok_or("v5 NocsPoseNet requires V-JEPA encoder")?;
        let (vj_win, vj_stride) = if img_size >= 512 {
            (8i64, 4i64)
        } else {
            (16, 8)
        };
        let vj_clip = vj_enc.encode_clip_taps_per_frame(
            &q_rgb_clip.transpose(0, 1).contiguous(),
            &model.cfg.vjepa_taps,
            vj_win,
            vj_stride,
        )?;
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
            let (win, stride) = if img_size >= 512 {
                (8i64, 4i64)
            } else {
                (16, 8)
            };
            let pn_acc = Tensor::zeros([t_len, v_u, 3, out_size, out_size], (Kind::Float, dev));
            let pz_acc = Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
            let pcn_acc = Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
            let pcz_acc = Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
            let pfg_acc = Tensor::zeros([t_len, v_u, 1, out_size, out_size], (Kind::Float, dev));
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
            let qt_out = qt_acc.map(|qta| qta / denom.reshape([t_len, 1, 1]));
            let is_flat = q_imgs_all
                .std_dim([2i64, 3, 4].as_slice(), true, true)
                .lt(0.02);
            pfg = Tensor::zeros_like(&pfg).where_self(&is_flat, &pfg);
            (pn, pz, pcn, pcz, pfg, qt_out)
        } else {
            let eff_bs = if img_size >= 512 {
                batch_size.min(8)
            } else {
                batch_size
            }
            .max(1);
            run_batched_nocs_chunks(
                model,
                &q_rgb_clip,
                &q_plk_clip,
                can_eff,
                Some(&vj_clip),
                vj_c_ref,
                eff_bs,
                want_tokens,
            )?
        }
    } else {
        run_batched_nocs_chunks(
            model,
            &q_rgb_clip,
            &q_plk_clip,
            can_eff,
            None,
            None,
            batch_size.max(1),
            want_tokens,
        )?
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
