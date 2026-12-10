//! Forward passes for `NocsPoseNet` (backbone taps, V-JEPA fusion, ViewBlocks, and DPT decoder).

use super::{config::NocsOutput, init::NocsPoseNet};
use crate::kernels;
use tch::{Kind, Tensor};

impl NocsPoseNet {
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        query_rgb: &Tensor,     // [B, Cq, 3, H, W]
        canon_rgb: &Tensor,     // [A, Cc, 3, H, W]
        canon_nocs: &Tensor,    // [A, Cc, 3, G, G]
        canon_z_rel: &Tensor,   // [A, Cc, 1, G, G]
        canon_mask: &Tensor,    // [A, Cc, 1, G, G]
        query_plucker: &Tensor, // [B, Cq, 6, G, G]
        canon_plucker: &Tensor, // [A, Cc, 6, G, G]
        poses_per_asset: i64,
    ) -> Result<NocsOutput, String> {
        self.forward_v5(
            query_rgb,
            canon_rgb,
            canon_nocs,
            canon_z_rel,
            canon_mask,
            query_plucker,
            canon_plucker,
            poses_per_asset,
            None,
            None,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_vjepa(
        &self,
        query_rgb: &Tensor,
        canon_rgb: &Tensor,
        canon_nocs: &Tensor,
        canon_z_rel: &Tensor,
        canon_mask: &Tensor,
        query_plucker: &Tensor,
        canon_plucker: &Tensor,
        poses_per_asset: i64,
        vjepa_tokens: Option<&Tensor>,
    ) -> Result<NocsOutput, String> {
        self.forward_v5(
            query_rgb,
            canon_rgb,
            canon_nocs,
            canon_z_rel,
            canon_mask,
            query_plucker,
            canon_plucker,
            poses_per_asset,
            vjepa_tokens,
            None,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_v5(
        &self,
        query_rgb: &Tensor,
        canon_rgb: &Tensor,
        canon_nocs: &Tensor,
        canon_z_rel: &Tensor,
        canon_mask: &Tensor,
        query_plucker: &Tensor,
        canon_plucker: &Tensor,
        poses_per_asset: i64,
        vjepa_q_tokens: Option<&Tensor>,
        vjepa_c_tokens: Option<&Tensor>,
        vjepa_video_tubelet: bool,
        temporal_clip: bool,
    ) -> Result<NocsOutput, String> {
        self.forward_v5_full(
            query_rgb,
            canon_rgb,
            canon_nocs,
            canon_z_rel,
            canon_mask,
            query_plucker,
            canon_plucker,
            poses_per_asset,
            vjepa_q_tokens,
            vjepa_c_tokens,
            vjepa_video_tubelet,
            temporal_clip,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_vjepa_tokens(
        &self,
        all_rgb: &Tensor,
        q_rgb_flat: &Tensor,
        c_rgb_flat: &Tensor,
        b: i64,
        cq: i64,
        a: i64,
        cc: i64,
        h: i64,
        w: i64,
        n_tok: i64,
        vjepa_q_tokens: Option<&Tensor>,
        vjepa_c_tokens: Option<&Tensor>,
        vjepa_video_tubelet: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>), String> {
        if !self.cfg.use_vjepa_v5 {
            return Ok((None, None));
        }
        let vj_dim = self.cfg.vjepa_dim;
        let taps = &self.cfg.vjepa_taps;
        if vjepa_q_tokens.is_none() && vjepa_c_tokens.is_none() && !vjepa_video_tubelet {
            let enc = self
                .vjepa
                .as_ref()
                .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
            let vj_all = enc.forward_taps_concat(all_rgb, taps)?;
            let vj_q = vj_all.narrow(0, 0, b * cq).reshape([b, cq * n_tok, vj_dim]);
            let vj_c = vj_all
                .narrow(0, b * cq, a * cc)
                .reshape([a, cc * n_tok, vj_dim]);
            return Ok((Some(vj_q), Some(vj_c)));
        }
        let vj_q = if let Some(vq) = vjepa_q_tokens {
            vq.reshape([b, cq * n_tok, vj_dim])
        } else {
            let enc = self
                .vjepa
                .as_ref()
                .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
            let vq_raw = if vjepa_video_tubelet {
                let q_t2 = q_rgb_flat.unsqueeze(2).expand([b * cq, 3, 2, h, w], false);
                enc.forward_taps_concat(&q_t2, taps)?
            } else {
                enc.forward_taps_concat(q_rgb_flat, taps)?
            };
            vq_raw.reshape([b, cq * n_tok, vj_dim])
        };
        let vj_c = if let Some(vc) = vjepa_c_tokens {
            vc.reshape([a, cc * n_tok, vj_dim])
        } else {
            let enc = self
                .vjepa
                .as_ref()
                .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
            enc.forward_taps_concat(c_rgb_flat, taps)?
                .reshape([a, cc * n_tok, vj_dim])
        };
        Ok((Some(vj_q), Some(vj_c)))
    }

    fn run_view_blocks(
        &self,
        mut q_tokens: Tensor,
        c_tokens_a: &Tensor,
        poses_per_asset: i64,
        fused_ln: bool,
    ) -> Result<Tensor, String> {
        let mut pre_norm1: Option<Tensor> = None;
        for blk_i in 0..self.cfg.num_transformer_layers {
            let p = format!("view_blocks.{blk_i}");
            let q_n1 = match pre_norm1.take() {
                Some(n) => n,
                None => self.layer_norm(&q_tokens, &format!("{p}.norm1")),
            };
            let sa = self.mha_self(&q_n1, &format!("{p}.self_attn"))?;
            let (q_mid, q_n2) = if fused_ln && self.cfg.bf16 {
                kernels::layerscale_add_layernorm_bf16_out(
                    &sa,
                    &q_tokens,
                    self.head.get(&format!("{p}.ls1")),
                    self.head.get(&format!("{p}.norm2_q.weight")),
                    self.head.get(&format!("{p}.norm2_q.bias")),
                    1e-5,
                )?
            } else {
                let ls1 = self.cast(self.head.get(&format!("{p}.ls1")));
                let h = q_tokens + ls1 * sa;
                let n = self.layer_norm(&h, &format!("{p}.norm2_q"));
                (h, n)
            };
            let c_n2_a = self.layer_norm(c_tokens_a, &format!("{p}.norm2_kv"));
            let ca =
                self.mha_cross_shared(&q_n2, &c_n2_a, poses_per_asset, &format!("{p}.cross_attn"))?;
            let (q_mid2, q_n3) = if fused_ln && self.cfg.bf16 {
                kernels::layerscale_add_layernorm_bf16_out(
                    &ca,
                    &q_mid,
                    self.head.get(&format!("{p}.ls2")),
                    self.head.get(&format!("{p}.norm3.weight")),
                    self.head.get(&format!("{p}.norm3.bias")),
                    1e-5,
                )?
            } else {
                let ls2 = self.cast(self.head.get(&format!("{p}.ls2")));
                let h = q_mid + ls2 * ca;
                let n = self.layer_norm(&h, &format!("{p}.norm3"));
                (h, n)
            };
            let mlp = self
                .head
                .linear(&q_n3, &format!("{p}.mlp.0"), self.cfg.bf16)
                .gelu("none");
            let mlp = self.head.linear(&mlp, &format!("{p}.mlp.2"), self.cfg.bf16);
            let next_norm_name = if blk_i + 1 < self.cfg.num_transformer_layers {
                format!("view_blocks.{}.norm1", blk_i + 1)
            } else {
                "post_norm".to_owned()
            };
            if fused_ln && self.cfg.bf16 {
                let (h, next_n) = kernels::layerscale_add_layernorm_bf16_out(
                    &mlp,
                    &q_mid2,
                    self.head.get(&format!("{p}.ls3")),
                    self.head.get(&format!("{next_norm_name}.weight")),
                    self.head.get(&format!("{next_norm_name}.bias")),
                    1e-5,
                )?;
                q_tokens = h;
                pre_norm1 = Some(next_n);
            } else {
                let ls3 = self.cast(self.head.get(&format!("{p}.ls3")));
                q_tokens = q_mid2 + ls3 * mlp;
                pre_norm1 = None;
            }
        }
        Ok(match pre_norm1 {
            Some(n) => n,
            None => self.layer_norm(&q_tokens, "post_norm"),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_dense_outputs(
        &self,
        q_tokens: &Tensor,
        q_taps: &[Tensor],
        c_tokens_a: &Tensor,
        c_nocs_a: &Tensor,
        c_fg_a: &Tensor,
        b: i64,
        cq: i64,
        a: i64,
        g: i64,
        poses_per_asset: i64,
        saved_q_tokens: Option<Tensor>,
    ) -> Result<NocsOutput, String> {
        let n_tok = g * g;
        let d = self.cfg.hidden_dim;
        let out_sz = self.cfg.out_size;

        let p_eff = poses_per_asset.max(1);
        let q_corr_raw = self
            .head
            .linear(q_tokens, "corr_q", self.cfg.bf16)
            .to_kind(Kind::Float)
            .reshape([a, p_eff * cq * n_tok, 128]);
        let k_corr_raw = self
            .head
            .linear(c_tokens_a, "corr_k", self.cfg.bf16)
            .to_kind(Kind::Float);
        let q_corr = &q_corr_raw
            / q_corr_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-12);
        let k_corr = &k_corr_raw
            / k_corr_raw
                .linalg_norm(2.0, [-1i64].as_slice(), true, None)
                .clamp_min(1e-12);
        let temp = self.head.get("corr_log_temp").exp().clamp(0.02, 1.0);
        let logits = q_corr.bmm(&k_corr.transpose(1, 2)) / temp;
        let has_any_fg = c_fg_a.any_dim(-1, true);
        let valid_k = Tensor::ones_like(c_fg_a).where_self(&has_any_fg.logical_not(), c_fg_a);
        let logits = logits.masked_fill(&valid_k.unsqueeze(1).logical_not(), -1e4);
        let attn_w = logits.softmax(-1, Kind::Float);
        let x_attn = attn_w.bmm(&c_nocs_a.to_kind(Kind::Float));
        let x_attn_grid = x_attn
            .reshape([b * cq, g, g, 3])
            .permute([0, 3, 1, 2])
            .contiguous();
        let x_attn_up = self.bilinear2d(&x_attn_grid, out_sz)?;

        let proj_1x1 = |tokens: &Tensor, name: &str| -> Tensor {
            let w = self
                .head
                .get(&format!("{name}.weight"))
                .squeeze_dim(-1)
                .squeeze_dim(-1);
            let b_t = self.head.0.get(&format!("{name}.bias"));
            let out_ch = w.size()[0];
            let y = if self.cfg.bf16 {
                let xi = self.cast(tokens);
                let wb = w.to_kind(Kind::BFloat16);
                let bb = b_t.map(|v| v.to_kind(Kind::BFloat16));
                xi.linear(&wb, bb.as_ref())
            } else {
                tokens.linear(&w, b_t)
            };
            y.reshape([b * cq, g, g, out_ch])
                .permute([0, 3, 1, 2])
                .contiguous()
        };

        let mut tap_maps = Vec::with_capacity(4);
        for (i, t) in q_taps.iter().enumerate() {
            tap_maps.push(proj_1x1(t, &format!("tap_projs.{i}")));
        }
        let fused_map = proj_1x1(&q_tokens.reshape([b * cq, n_tok, d]), "fused_proj");
        let h24 = self.res_conv_block(
            &Tensor::cat(&[&fused_map, &tap_maps[2], &tap_maps[3]], 1),
            "fuse_24",
        )?;
        let mid_sz = out_sz / 2;
        let h48_in = Tensor::cat(
            &[
                self.bilinear2d(&h24, mid_sz)?,
                self.bilinear2d(&tap_maps[1], mid_sz)?,
            ],
            1,
        );
        let h48 = self.res_conv_block(&h48_in, "up_48")?;
        let h96_in = Tensor::cat(
            &[
                self.bilinear2d(&h48, out_sz)?,
                self.bilinear2d(&tap_maps[0], out_sz)?,
                self.cast(&x_attn_up),
            ],
            1,
        );
        let h96 = self.res_conv_block(&h96_in, "up_96")?;
        let head_h = self.conv2d(&h96, "out_head.0", 1).gelu("none");
        let mut raw = self.conv2d(&head_h, "out_head.2", 0).to_kind(Kind::Float);
        if self.head.0.contains_key("hi_refine.conv2.weight") {
            let q_post_2d = q_tokens
                .reshape([b * cq, g, g, d])
                .permute([0, 3, 1, 2])
                .contiguous();
            let q_proj = self.conv2d(&q_post_2d, "hi_refine.tok_proj", 0);
            let q_up = self.bilinear2d(&q_proj, out_sz)?;
            let hr_h = self
                .conv2d(&Tensor::cat(&[&h96, &q_up], 1), "hi_refine.conv1", 1)
                .gelu("none");
            let hr_delta = self
                .conv2d(&hr_h, "hi_refine.conv2", 0)
                .to_kind(Kind::Float);
            raw = raw + hr_delta;
        }

        let pred_nocs = (&x_attn_up + raw.narrow(1, 0, 3)).clamp(-1.6, 1.6);
        let pred_z_rel = raw.narrow(1, 3, 1).clamp(-4.0, 4.0);
        let log_sigma_nocs = raw.narrow(1, 4, 1).clamp(-2.5, 1.5);
        let log_sigma_z = raw.narrow(1, 5, 1).clamp(-2.5, 1.5);
        let fg_logit = raw.narrow(1, 6, 1);

        let conf_nocs = (-&log_sigma_nocs).exp();
        let conf_z = (-&log_sigma_z).exp();
        let fg_prob = fg_logit.sigmoid();

        Ok(NocsOutput {
            nocs: pred_nocs.reshape([b, cq, 3, out_sz, out_sz]),
            nocs_attn: x_attn_up.reshape([b, cq, 3, out_sz, out_sz]),
            z_rel: pred_z_rel.reshape([b, cq, 1, out_sz, out_sz]),
            log_sigma_nocs: log_sigma_nocs.reshape([b, cq, 1, out_sz, out_sz]),
            log_sigma_z: log_sigma_z.reshape([b, cq, 1, out_sz, out_sz]),
            conf_nocs: conf_nocs.reshape([b, cq, 1, out_sz, out_sz]),
            conf_z: conf_z.reshape([b, cq, 1, out_sz, out_sz]),
            fg_logit: fg_logit.reshape([b, cq, 1, out_sz, out_sz]),
            fg_prob: fg_prob.reshape([b, cq, 1, out_sz, out_sz]),
            q_tokens: saved_q_tokens,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_v5_full(
        &self,
        query_rgb: &Tensor,     // [B, Cq, 3, H, W]
        canon_rgb: &Tensor,     // [A, Cc, 3, H, W]
        canon_nocs: &Tensor,    // [A, Cc, 3, G, G]
        canon_z_rel: &Tensor,   // [A, Cc, 1, G, G]
        canon_mask: &Tensor,    // [A, Cc, 1, G, G]
        query_plucker: &Tensor, // [B, Cq, 6, G, G]
        canon_plucker: &Tensor, // [A, Cc, 6, G, G]
        poses_per_asset: i64,
        vjepa_q_tokens: Option<&Tensor>, // Optional precomputed query V-JEPA tokens
        vjepa_c_tokens: Option<&Tensor>, // Optional precomputed canonical V-JEPA tokens
        vjepa_video_tubelet: bool,       // Encode static query RGB as T=2 tubelet
        temporal_clip: bool,             // True only when dim 0 is an ordered video sequence [T]
        return_tokens: bool,             // Return post-ViewBlocks/V-JEPA/temporal query tokens
    ) -> Result<NocsOutput, String> {
        let qs = query_rgb.size();
        let cs = canon_rgb.size();
        let (b, cq, h, w) = (qs[0], qs[1], qs[3], qs[4]);
        let (a, cc) = (cs[0], cs[1]);
        let g = h / 16;
        let n_tok = g * g;
        let d = self.cfg.hidden_dim;

        let q_rgb_flat = query_rgb.reshape([b * cq, 3, h, w]);
        let c_rgb_flat = canon_rgb.reshape([a * cc, 3, h, w]);
        let all_rgb = Tensor::cat(&[&q_rgb_flat, &c_rgb_flat], 0);
        let freeze_below = 12usize.saturating_sub(self.cfg.unfreeze_backbone_blocks);
        let taps_all = self
            .backbone
            .forward_taps(&all_rgb, freeze_below, &self.cfg.tap_layers)?;

        let q_taps: Vec<Tensor> = taps_all.iter().map(|t| t.narrow(0, 0, b * cq)).collect();
        let c_last = taps_all[3].narrow(0, b * cq, a * cc);

        let (vj_q_owned, vj_c_owned) = self.extract_vjepa_tokens(
            &all_rgb,
            &q_rgb_flat,
            &c_rgb_flat,
            b,
            cq,
            a,
            cc,
            h,
            w,
            n_tok,
            vjepa_q_tokens,
            vjepa_c_tokens,
            vjepa_video_tubelet,
        )?;

        // Canonical geometry tagging (computed once per unique asset A)
        let c_nocs_tok = canon_nocs
            .permute([0, 1, 3, 4, 2])
            .reshape([a * cc, n_tok, 3]);
        let c_z_tok = canon_z_rel
            .permute([0, 1, 3, 4, 2])
            .reshape([a * cc, n_tok, 1]);
        let c_m_tok = canon_mask
            .permute([0, 1, 3, 4, 2])
            .reshape([a * cc, n_tok, 1]);
        let c_plk_tok = canon_plucker
            .permute([0, 1, 3, 4, 2])
            .reshape([a * cc, n_tok, 6]);
        let c_geo = Tensor::cat(
            &[
                &self.fourier_3d(&c_nocs_tok),
                &c_z_tok,
                &c_m_tok,
                &c_plk_tok,
            ],
            -1,
        );
        let c_geo_h = self.head.linear(&c_geo, "canon_geo_mlp.0", self.cfg.bf16);
        let c_geo_h = self.layer_norm(&c_geo_h, "canon_geo_mlp.1").gelu("none");
        let c_geo_h = self.head.linear(&c_geo_h, "canon_geo_mlp.3", self.cfg.bf16);
        let c_type = self.cast(self.head.get("canon_type_embed"));
        let mut c_tokens_a = (self.cast(&c_last) + c_geo_h + c_type).reshape([a, cc * n_tok, d]);
        if let (Some(vc), true) = (
            vj_c_owned.as_ref(),
            self.head.0.contains_key("vjepa_pre.gate"),
        ) {
            c_tokens_a = c_tokens_a + self.apply_vjepa_pre_delta(vc);
        }
        let c_nocs_a = c_nocs_tok.reshape([a, cc * n_tok, 3]);
        let c_fg_a = canon_mask.reshape([a, cc * n_tok]).gt(0.5);

        // Query Plücker ray conditioning
        let q_plk_tok = query_plucker
            .permute([0, 1, 3, 4, 2])
            .reshape([b * cq, n_tok, 6]);
        let q_ray_h = self
            .head
            .linear(&q_plk_tok, "query_ray_mlp.0", self.cfg.bf16);
        let q_ray_h = self.layer_norm(&q_ray_h, "query_ray_mlp.1").gelu("none");
        let q_ray_h = self.head.linear(&q_ray_h, "query_ray_mlp.3", self.cfg.bf16);
        let fused_ln = self.cfg.fused_kernels && self.device.is_cuda();
        let mut q_tokens = if fused_ln && self.cfg.bf16 {
            (q_taps[3].to_kind(Kind::Float)
                + q_ray_h.to_kind(Kind::Float)
                + self.head.get("query_type_embed"))
            .reshape([b, cq * n_tok, d])
        } else {
            let q_type = self.cast(self.head.get("query_type_embed"));
            (self.cast(&q_taps[3]) + q_ray_h + q_type).reshape([b, cq * n_tok, d])
        };

        if let (Some(vq), true) = (
            vj_q_owned.as_ref(),
            self.head.0.contains_key("vjepa_pre.gate"),
        ) {
            let vj_delta = self.apply_vjepa_pre_delta(vq);
            if q_tokens.kind() == Kind::Float {
                q_tokens = q_tokens + vj_delta.to_kind(Kind::Float);
            } else {
                q_tokens = q_tokens + vj_delta;
            }
        } else if let (Some(vj_tok), true) = (
            vjepa_q_tokens,
            self.head.0.contains_key("vjepa_adapter.gate"),
        ) {
            let vj_flat = vj_tok.reshape([b, cq * n_tok, self.cfg.vjepa_dim]);
            let vj_n = self.layer_norm(&vj_flat, "vjepa_adapter.norm");
            let vj_h = self
                .head
                .linear(&vj_n, "vjepa_adapter.proj.0", self.cfg.bf16)
                .gelu("none");
            let vj_delta = self
                .head
                .linear(&vj_h, "vjepa_adapter.proj.2", self.cfg.bf16);
            let gate = self.head.get("vjepa_adapter.gate").tanh();
            if q_tokens.kind() == Kind::Float {
                q_tokens = q_tokens + gate * vj_delta.to_kind(Kind::Float);
            } else {
                q_tokens = q_tokens + self.cast(&gate) * vj_delta;
            }
        }

        let mut q_tokens =
            self.run_view_blocks(q_tokens, &c_tokens_a, poses_per_asset, fused_ln)?;

        if let (Some(vq), true) = (
            vj_q_owned.as_ref(),
            self.head.0.contains_key("vjepa_post.gate"),
        ) {
            q_tokens = self.apply_vjepa_post(&q_tokens, vq, b, cq, g);
        }

        if temporal_clip && b > 1 && self.head.0.contains_key("temporal_blocks.gate") {
            q_tokens = self.apply_temporal_blocks(&q_tokens, cq, g)?;
        }
        let saved_q_tokens = if return_tokens {
            Some(q_tokens.shallow_clone())
        } else {
            None
        };

        self.decode_dense_outputs(
            &q_tokens,
            &q_taps,
            &c_tokens_a,
            &c_nocs_a,
            &c_fg_a,
            b,
            cq,
            a,
            g,
            poses_per_asset,
            saved_q_tokens,
        )
    }
}
