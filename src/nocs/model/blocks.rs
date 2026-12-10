//! Internal neural layers for `NocsPoseNet`: norms, attention, V-JEPA fusion, temporal blocks, and DPT convs.

use super::{config::apply_1d_rope, init::NocsPoseNet};
use crate::kernels;
use tch::{Kind, Tensor};

impl NocsPoseNet {
    pub(super) fn fourier_3d(&self, x: &Tensor) -> Tensor {
        let f = if self.freq_cache.kind() == x.kind() {
            self.freq_cache.shallow_clone()
        } else {
            self.freq_cache.to_kind(x.kind())
        };
        let angles = x.unsqueeze(-1) * f;
        let mut flat = x.size();
        let last = flat.len() - 1;
        flat[last] = 3 * self.cfg.fourier_freqs;
        Tensor::cat(
            &[
                x,
                &angles.sin().reshape(&flat),
                &angles.cos().reshape(&flat),
            ],
            -1,
        )
    }

    pub(super) fn cast(&self, t: &Tensor) -> Tensor {
        if self.cfg.bf16 && t.kind() != Kind::BFloat16 {
            t.to_kind(Kind::BFloat16)
        } else if !self.cfg.bf16 && t.kind() != Kind::Float {
            t.to_kind(Kind::Float)
        } else {
            t.shallow_clone()
        }
    }

    pub(super) fn layer_norm(&self, x: &Tensor, name: &str) -> Tensor {
        let w = self.head.get(&format!("{name}.weight"));
        let b = self.head.get(&format!("{name}.bias"));
        let d = w.size()[0];
        if self.cfg.bf16 {
            x.to_kind(Kind::Float)
                .layer_norm([d], Some(w), Some(b), 1e-5, true)
                .to_kind(Kind::BFloat16)
        } else {
            x.layer_norm([d], Some(w), Some(b), 1e-5, true)
        }
    }

    pub(super) fn bilinear2d(&self, x: &Tensor, size: i64) -> Result<Tensor, String> {
        if self.cfg.fused_kernels && x.device().is_cuda() {
            kernels::nocs_bilinear2d(x, size, size)
        } else {
            Ok(x.upsample_bilinear2d([size, size], false, None, None))
        }
    }

    pub(super) fn conv2d(&self, x: &Tensor, name: &str, padding: i64) -> Tensor {
        self.conv2d_grouped(x, name, padding, 1)
    }

    pub(super) fn conv2d_grouped(
        &self,
        x: &Tensor,
        name: &str,
        padding: i64,
        groups: i64,
    ) -> Tensor {
        let w = self.head.get(&format!("{name}.weight"));
        let b = self.head.0.get(&format!("{name}.bias"));
        if self.cfg.bf16 {
            let xi = self.cast(x);
            let wb = w.to_kind(Kind::BFloat16);
            let bb = b.map(|v| v.to_kind(Kind::BFloat16));
            xi.conv2d(&wb, bb.as_ref(), [1, 1], [padding, padding], [1, 1], groups)
        } else {
            x.conv2d(w, b, [1, 1], [padding, padding], [1, 1], groups)
        }
    }

    pub(super) fn apply_vjepa_pre_delta(&self, vj_flat: &Tensor) -> Tensor {
        let vj_n = self.layer_norm(vj_flat, "vjepa_pre.norm");
        let vj_h = self
            .head
            .linear(&vj_n, "vjepa_pre.proj.0", self.cfg.bf16)
            .gelu("none");
        let vj_delta = self.head.linear(&vj_h, "vjepa_pre.proj.2", self.cfg.bf16);
        let gate = self.head.get("vjepa_pre.gate").tanh();
        if self.cfg.bf16 {
            self.cast(&gate) * vj_delta
        } else {
            gate * vj_delta
        }
    }

    pub(super) fn apply_vjepa_post(
        &self,
        q_tokens: &Tensor,
        vj_q: &Tensor,
        b: i64,
        cq: i64,
        g: i64,
    ) -> Tensor {
        let d = self.cfg.hidden_dim;
        let n_tok = g * g;
        let vn = self.layer_norm(vj_q, "vjepa_post.norm_vj");
        let qn = self.layer_norm(q_tokens, "vjepa_post.norm_q");
        let h = self
            .head
            .linear(
                &Tensor::cat(&[&vn, &qn], -1),
                "vjepa_post.fc1",
                self.cfg.bf16,
            )
            .gelu("none");
        let h2d = self.conv2d_grouped(
            &h.reshape([b * cq, g, g, d])
                .permute([0, 3, 1, 2])
                .contiguous(),
            "vjepa_post.dwconv",
            1,
            d,
        );
        let h_flat = h2d
            .permute([0, 2, 3, 1])
            .contiguous()
            .reshape([b, cq * n_tok, d])
            .gelu("none");
        let delta = self.head.linear(&h_flat, "vjepa_post.fc2", self.cfg.bf16);
        let gate = self.cast(&self.head.get("vjepa_post.gate").tanh());
        q_tokens + gate * delta
    }

    pub(super) fn apply_temporal_blocks(
        &self,
        q_tokens: &Tensor, // [T, Cq*N, D]
        cq: i64,
        g: i64,
    ) -> Result<Tensor, String> {
        let t = q_tokens.size()[0];
        if t <= 1 {
            return Ok(q_tokens.shallow_clone());
        }
        let d = self.cfg.hidden_dim;
        let n_tok = g * g;
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let scale = 1.0 / (hd as f64).sqrt();
        let mut h = q_tokens.reshape([t, cq, n_tok, d]);
        for li in 0..self.cfg.num_temporal_layers {
            let lp = format!("temporal_blocks.layers.{li}");
            let ht = self
                .layer_norm(&h, &format!("{lp}.norm_t"))
                .permute([1, 2, 0, 3])
                .contiguous()
                .reshape([cq * n_tok, t, d]);
            let qkv = self.head.linear(&ht, &format!("{lp}.qkv"), self.cfg.bf16);
            let qkv_u = qkv
                .reshape([cq * n_tok, t, 3, nh, hd])
                .permute([2, 0, 3, 1, 4]);
            let q = apply_1d_rope(&qkv_u.select(0, 0));
            let k = apply_1d_rope(&qkv_u.select(0, 1));
            let v = qkv_u.select(0, 2);
            let attn = if self.cfg.bf16 && self.cfg.fused_kernels && q.device().is_cuda() {
                kernels::fast_attention(&q.contiguous(), &k.contiguous(), &v.contiguous(), scale)?
            } else {
                Tensor::scaled_dot_product_attention::<Tensor>(
                    &q,
                    &k,
                    &v,
                    None,
                    0.0,
                    false,
                    Some(scale),
                    false,
                )
            };
            let attn_flat = attn
                .transpose(1, 2)
                .contiguous()
                .reshape([cq * n_tok, t, d]);
            let attn_out = self
                .head
                .linear(&attn_flat, &format!("{lp}.proj"), self.cfg.bf16)
                .reshape([cq, n_tok, t, d])
                .permute([2, 0, 1, 3]);
            h = h + attn_out;

            let hs = self.layer_norm(&h, &format!("{lp}.norm_s"));
            let hs_2d = self.conv2d_grouped(
                &hs.reshape([t * cq, g, g, d])
                    .permute([0, 3, 1, 2])
                    .contiguous(),
                &format!("{lp}.dwconv"),
                1,
                d,
            );
            let hs_flat = hs_2d
                .permute([0, 2, 3, 1])
                .contiguous()
                .reshape([t, cq, n_tok, d]);
            let pw = self
                .head
                .linear(&hs_flat, &format!("{lp}.pw1"), self.cfg.bf16)
                .gelu("none");
            let pw = self.head.linear(&pw, &format!("{lp}.pw2"), self.cfg.bf16);
            h = h + pw;
        }
        let h_out = self.layer_norm(&h, "temporal_blocks.out_norm");
        let delta = self
            .head
            .linear(&h_out, "temporal_blocks.out_proj", self.cfg.bf16)
            .reshape([t, cq * n_tok, d]);
        let gate = self.cast(&self.head.get("temporal_blocks.gate").tanh());
        Ok(q_tokens + gate * delta)
    }

    fn conv2d_pad296(&self, x_296: &Tensor, name: &str, padding: i64) -> Tensor {
        let w = self.head.get(&format!("{name}.weight"));
        let ws = w.size();
        let pad_w = Tensor::zeros([ws[0], 5, ws[2], ws[3]], (w.kind(), w.device()));
        let w296 = Tensor::cat(&[w, &pad_w], 1);
        let b = self.head.0.get(&format!("{name}.bias"));
        if self.cfg.bf16 {
            let xi = self.cast(x_296);
            let wb = w296.to_kind(Kind::BFloat16);
            let bb = b.map(|v| v.to_kind(Kind::BFloat16));
            xi.conv2d(&wb, bb.as_ref(), [1, 1], [padding, padding], [1, 1], 1)
        } else {
            x_296.conv2d(&w296, b, [1, 1], [padding, padding], [1, 1], 1)
        }
    }

    fn group_norm_gelu(
        &self,
        x: &Tensor,
        skip: Option<&Tensor>,
        name: &str,
    ) -> Result<Tensor, String> {
        let w = self.head.get(&format!("{name}.weight"));
        let b = self.head.get(&format!("{name}.bias"));
        let ch = w.size()[0];
        let groups = if ch % 8 == 0 { 8 } else { 4 };
        if self.cfg.fused_kernels && x.device().is_cuda() {
            return kernels::nocs_groupnorm_gelu(x, skip, w, b, groups, 1e-5);
        }
        let gn = if self.cfg.bf16 {
            x.to_kind(Kind::Float)
                .group_norm(groups, Some(w), Some(b), 1e-5, true)
                .to_kind(Kind::BFloat16)
        } else {
            x.group_norm(groups, Some(w), Some(b), 1e-5, true)
        };
        let pre = match skip {
            Some(s) => gn + self.cast(s),
            None => gn,
        };
        Ok(pre.gelu("none"))
    }

    pub(super) fn res_conv_block(&self, x: &Tensor, name: &str) -> Result<Tensor, String> {
        let pad296 = self.cfg.bf16 && name == "up_96" && x.size()[1] == 291;
        let x_in = if pad296 {
            let s = x.size();
            let z5 = Tensor::zeros([s[0], 5, s[2], s[3]], (x.kind(), x.device()));
            Tensor::cat(&[x, &z5], 1)
        } else {
            x.shallow_clone()
        };
        let h = if pad296 {
            self.conv2d_pad296(&x_in, &format!("{name}.conv1"), 1)
        } else {
            self.conv2d(&x_in, &format!("{name}.conv1"), 1)
        };
        let h = self.group_norm_gelu(&h, None, &format!("{name}.gn1"))?;
        let h = self.conv2d(&h, &format!("{name}.conv2"), 1);
        let skip = if self.head.0.contains_key(&format!("{name}.skip.weight")) {
            if pad296 {
                self.conv2d_pad296(&x_in, &format!("{name}.skip"), 0)
            } else {
                self.conv2d(&x_in, &format!("{name}.skip"), 0)
            }
        } else {
            self.cast(x)
        };
        self.group_norm_gelu(&h, Some(&skip), &format!("{name}.gn2"))
    }

    pub(super) fn mha_self(&self, x: &Tensor, prefix: &str) -> Result<Tensor, String> {
        let s = x.size();
        let (b, n, c) = (s[0], s[1], s[2]);
        let nh = self.cfg.num_heads;
        let hd = c / nh;
        let scale = 1.0 / (hd as f64).sqrt();

        let wq = self.head.get(&format!("{prefix}.q_proj.weight"));
        let wk = self.head.get(&format!("{prefix}.k_proj.weight"));
        let wv = self.head.get(&format!("{prefix}.v_proj.weight"));
        let bq = self.head.get(&format!("{prefix}.q_proj.bias"));
        let bk = self.head.get(&format!("{prefix}.k_proj.bias"));
        let bv = self.head.get(&format!("{prefix}.v_proj.bias"));

        let w_cat = Tensor::cat(&[wq, wk, wv], 0);
        let b_cat = Tensor::cat(&[bq, bk, bv], 0);
        let qkv = if self.cfg.bf16 {
            self.cast(x).linear(
                &w_cat.to_kind(Kind::BFloat16),
                Some(&b_cat.to_kind(Kind::BFloat16)),
            )
        } else {
            x.linear(&w_cat, Some(&b_cat))
        };
        let attn = if self.cfg.fused_kernels && x.device().is_cuda() {
            let (q, k, v) = kernels::nocs_qkv_split(&qkv, nh)?;
            if self.cfg.bf16 {
                kernels::fast_attention(&q, &k, &v, scale)?
            } else {
                Tensor::scaled_dot_product_attention::<Tensor>(
                    &q,
                    &k,
                    &v,
                    None,
                    0.0,
                    false,
                    Some(scale),
                    false,
                )
            }
        } else {
            let chunks = qkv.chunk(3, -1);
            let q = chunks[0].reshape([b, n, nh, hd]).transpose(1, 2);
            let k = chunks[1].reshape([b, n, nh, hd]).transpose(1, 2);
            let v = chunks[2].reshape([b, n, nh, hd]).transpose(1, 2);
            Tensor::scaled_dot_product_attention::<Tensor>(
                &q,
                &k,
                &v,
                None,
                0.0,
                false,
                Some(scale),
                false,
            )
        };
        let flat = attn.transpose(1, 2).contiguous().reshape([b, n, c]);
        Ok(self
            .head
            .linear(&flat, &format!("{prefix}.o_proj"), self.cfg.bf16))
    }

    /// Shared-canonical Cross-Attention: `kv_in_a` has shape `[A, Nk, D]` (computed once per asset).
    pub(super) fn mha_cross_shared(
        &self,
        q_in: &Tensor,
        kv_in_a: &Tensor,
        poses_per_asset: i64,
        prefix: &str,
    ) -> Result<Tensor, String> {
        let sq = q_in.size();
        let sk = kv_in_a.size();
        let (b, nq, c) = (sq[0], sq[1], sq[2]);
        let (a, nk) = (sk[0], sk[1]);
        let nh = self.cfg.num_heads;
        let hd = c / nh;
        let scale = 1.0 / (hd as f64).sqrt();

        let q = self
            .head
            .linear(q_in, &format!("{prefix}.q_proj"), self.cfg.bf16)
            .reshape([b, nq, nh, hd])
            .transpose(1, 2);
        let wk = self.head.get(&format!("{prefix}.k_proj.weight"));
        let wv = self.head.get(&format!("{prefix}.v_proj.weight"));
        let bk = self.head.get(&format!("{prefix}.k_proj.bias"));
        let bv = self.head.get(&format!("{prefix}.v_proj.bias"));
        let w_kv = Tensor::cat(&[wk, wv], 0);
        let b_kv = Tensor::cat(&[bk, bv], 0);
        let kv_a = if self.cfg.bf16 {
            self.cast(kv_in_a).linear(
                &w_kv.to_kind(Kind::BFloat16),
                Some(&b_kv.to_kind(Kind::BFloat16)),
            )
        } else {
            kv_in_a.linear(&w_kv, Some(&b_kv))
        };
        let kv_chunks = kv_a.chunk(2, -1);
        let k_a = kv_chunks[0].reshape([a, nk, nh, hd]).transpose(1, 2);
        let v_a = kv_chunks[1].reshape([a, nk, nh, hd]).transpose(1, 2);
        let (k, v) = if poses_per_asset > 1 {
            (
                k_a.unsqueeze(1)
                    .expand([a, poses_per_asset, nh, nk, hd], false)
                    .reshape([b, nh, nk, hd]),
                v_a.unsqueeze(1)
                    .expand([a, poses_per_asset, nh, nk, hd], false)
                    .reshape([b, nh, nk, hd]),
            )
        } else {
            (k_a, v_a)
        };

        let attn = if self.cfg.bf16 && self.cfg.fused_kernels && q_in.device().is_cuda() {
            kernels::fast_attention(&q, &k, &v, scale)?
        } else {
            Tensor::scaled_dot_product_attention::<Tensor>(
                &q,
                &k,
                &v,
                None,
                0.0,
                false,
                Some(scale),
                false,
            )
        };
        let flat = attn.transpose(1, 2).contiguous().reshape([b, nq, c]);
        Ok(self
            .head
            .linear(&flat, &format!("{prefix}.o_proj"), self.cfg.bf16))
    }
}
