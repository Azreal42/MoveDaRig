//! Frozen V-JEPA 2.1 ViT-B/16 (`384x384`, 3D-RoPE, multi-modal image/video tokenizer) in pure Rust + CUDA.
//!
//! Mirrors `DinoBackbone` (`backbone.rs`): loads `config.json` + `model.safetensors` directly from
//! `models/vjepa21-vitb16` with zero Python runtime, strict frozen weights
//! (`requires_grad = false`), cached 3D-RoPE frequencies, and exact hierarchical `norms_block` taps.

use super::weights::Weights;
use crate::kernels;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Mutex};
use tch::{Device, Kind, Tensor};

pub const DEFAULT_VJEPA_DIR: &str = r"models/vjepa21-vitb16";

#[derive(Clone, Debug, Deserialize)]
pub struct VjepaConfig {
    pub model_type: String,
    pub img_size: i64,
    pub patch_size: i64,
    pub tubelet_size: i64,
    pub in_chans: i64,
    pub embed_dim: i64,
    pub depth: usize,
    pub num_heads: i64,
    pub mlp_ratio: f64,
    pub qkv_bias: bool,
    pub layer_norm_eps: f64,
    pub use_rope: bool,
    pub interpolate_rope: bool,
    pub img_temporal_dim_size: Option<i64>,
    pub modality_embedding: bool,
    pub hierarchical_layers: Vec<usize>,
}

/// Cached 3D-RoPE `(cos, sin)` tables for `(T_tok, H_tok, W_tok)`, each `[1, 1, N, 60]` FP32.
/// In V-JEPA 2.1 ViT-B/16 (`head_dim = 64`), `d_dim = h_dim = w_dim = 2 * ((64 / 3) / 2) = 20`,
/// and the trailing 4 dims (`60..64`) remain unrotated.
type Rope3DCache = BTreeMap<(i64, i64, i64), (Tensor, Tensor)>;

pub struct VjepaBackbone {
    pub weights: Weights,
    pub config: VjepaConfig,
    pub device: Device,
    pub bf16: bool,
    pub fast_attention: bool,
    rope_cache: Mutex<Rope3DCache>,
}

impl VjepaBackbone {
    pub fn load(root: &Path, device: Device, bf16: bool) -> Result<Self, String> {
        let cfg_bytes = std::fs::read(root.join("config.json"))
            .map_err(|e| format!("read V-JEPA config.json: {e}"))?;
        let config: VjepaConfig =
            serde_json::from_slice(&cfg_bytes).map_err(|e| format!("parse V-JEPA config: {e}"))?;
        let weights = Weights::load(&root.join("model.safetensors"), "", device)?;
        Self::new(weights, config, device, bf16)
    }

    pub fn new(
        weights: Weights,
        config: VjepaConfig,
        device: Device,
        bf16: bool,
    ) -> Result<Self, String> {
        if config.model_type != "vjepa2_1_vit" {
            return Err(format!(
                "Unsupported V-JEPA model_type: {}",
                config.model_type
            ));
        }
        let d = config.embed_dim;
        let mlp_hidden = (d as f64 * config.mlp_ratio).round() as i64;
        weights.check(
            "patch_embed.proj.weight",
            &[
                d,
                config.in_chans,
                config.tubelet_size,
                config.patch_size,
                config.patch_size,
            ],
        )?;
        weights.check("patch_embed.proj.bias", &[d])?;
        if config.img_temporal_dim_size.is_some() {
            weights.check(
                "patch_embed_img.proj.weight",
                &[d, config.in_chans, 1, config.patch_size, config.patch_size],
            )?;
            weights.check("patch_embed_img.proj.bias", &[d])?;
        }
        if config.modality_embedding {
            weights.check("img_mod_embed", &[1, 1, d])?;
            weights.check("video_mod_embed", &[1, 1, d])?;
        }
        for i in 0..config.depth {
            let p = format!("blocks.{i}");
            weights.check_norm(&format!("{p}.norm1"), d)?;
            weights.check_linear(&format!("{p}.attn.qkv"), d, d * 3, config.qkv_bias)?;
            weights.check_linear(&format!("{p}.attn.proj"), d, d, true)?;
            weights.check_norm(&format!("{p}.norm2"), d)?;
            weights.check_linear(&format!("{p}.mlp.fc1"), d, mlp_hidden, true)?;
            weights.check_linear(&format!("{p}.mlp.fc2"), mlp_hidden, d, true)?;
        }
        for idx in 0..config.hierarchical_layers.len() {
            weights.check_norm(&format!("norms_block.{idx}"), d)?;
        }
        // Strictly frozen backbone (zero gradients, zero optimizer state).
        for t in weights.0.values() {
            let _ = t.set_requires_grad(false);
        }
        Ok(Self {
            weights,
            config,
            device,
            bf16: bf16 && device.is_cuda(),
            fast_attention: device.is_cuda(),
            rope_cache: Mutex::new(BTreeMap::new()),
        })
    }

    pub fn head_dim(&self) -> i64 {
        self.config.embed_dim / self.config.num_heads
    }

    /// Exact V-JEPA 2.1 axis dimension (`2 * ((head_dim / 3) / 2)` = `20` for `head_dim = 64`).
    fn rope_axis_dim(&self) -> i64 {
        2 * ((self.head_dim() / 3) / 2)
    }

    fn pretrained_grid_size(&self) -> f64 {
        match self.config.patch_size {
            14 => (252 / 14) as f64,
            16 => (256 / 16) as f64,
            p => (self.config.img_size / p) as f64,
        }
    }

    /// Build or fetch cached 3D-RoPE `(cos, sin)` of shape `[1, 1, N, 3*axis_dim]` (FP32).
    fn rope_3d(&self, t_tok: i64, h_tok: i64, w_tok: i64) -> (Tensor, Tensor) {
        let key = (t_tok, h_tok, w_tok);
        if let Some((c, s)) = self.rope_cache.lock().expect("vjepa rope_cache").get(&key) {
            return (c.shallow_clone(), s.shallow_clone());
        }
        let axis_dim = self.rope_axis_dim();
        let half = axis_dim / 2;
        let opts = (Kind::Float, self.device);
        let n = t_tok * h_tok * w_tok;
        let ids = Tensor::arange(n, (Kind::Int64, self.device));
        let per_frame = h_tok * w_tok;
        let d_ids = ids.floor_divide_scalar(per_frame).to_kind(Kind::Float);
        let rem = &ids - ids.floor_divide_scalar(per_frame) * per_frame;
        let mut h_ids = rem.floor_divide_scalar(w_tok).to_kind(Kind::Float);
        let mut w_ids = (&rem - rem.floor_divide_scalar(w_tok) * w_tok).to_kind(Kind::Float);

        if self.config.interpolate_rope {
            let p_grid = self.pretrained_grid_size();
            if h_tok > 1 {
                h_ids = h_ids * ((p_grid - 1.0) / ((h_tok - 1) as f64));
            }
            if w_tok > 1 {
                w_ids = w_ids * ((p_grid - 1.0) / ((w_tok - 1) as f64));
            }
        }

        let omega_idx = Tensor::arange(half, opts) / (half as f64);
        let inv_freq = Tensor::pow_scalar(10000.0f64, &-omega_idx); // [half]

        let axis_cos_sin = |pos: &Tensor| -> (Tensor, Tensor) {
            let freq = pos.unsqueeze(-1) * &inv_freq; // [N, half]
            let cos = freq.cos().repeat_interleave_self_int(2, -1, None); // [N, axis_dim]
            let sin = freq.sin().repeat_interleave_self_int(2, -1, None);
            (cos, sin)
        };
        let (cd, sd) = axis_cos_sin(&d_ids);
        let (ch, sh) = axis_cos_sin(&h_ids);
        let (cw, sw) = axis_cos_sin(&w_ids);

        let cos = Tensor::cat(&[&cd, &ch, &cw], -1)
            .unsqueeze(0)
            .unsqueeze(0)
            .contiguous();
        let sin = Tensor::cat(&[&sd, &sh, &sw], -1)
            .unsqueeze(0)
            .unsqueeze(0)
            .contiguous();
        self.rope_cache
            .lock()
            .expect("vjepa rope_cache")
            .insert(key, (cos.shallow_clone(), sin.shallow_clone()));
        (cos, sin)
    }

    fn apply_rope_3d(x: &Tensor, cos: &Tensor, sin: &Tensor, rot_dim: i64) -> Tensor {
        let head_dim = x.size()[3];
        let x_rot = x.narrow(-1, 0, rot_dim);
        let s = x_rot.size();
        let pairs = x_rot.reshape([s[0], s[1], s[2], rot_dim / 2, 2]);
        let y1 = pairs.select(-1, 0);
        let y2 = pairs.select(-1, 1);
        let rot90 = Tensor::stack(&[-&y2, y1], -1).reshape(&s);
        let c = if cos.kind() == x_rot.kind() {
            cos.shallow_clone()
        } else {
            cos.to_kind(x_rot.kind())
        };
        let sn = if sin.kind() == x_rot.kind() {
            sin.shallow_clone()
        } else {
            sin.to_kind(x_rot.kind())
        };
        let out_rot = &x_rot * c + rot90 * sn;
        if rot_dim < head_dim {
            let x_rem = x.narrow(-1, rot_dim, head_dim - rot_dim);
            Tensor::cat(&[&out_rot, &x_rem], -1)
        } else {
            out_rot
        }
    }

    fn layer_norm(&self, x: &Tensor, prefix: &str) -> Tensor {
        let w = self.weights.get(&format!("{prefix}.weight"));
        let b = self.weights.get(&format!("{prefix}.bias"));
        let d = self.config.embed_dim;
        if self.bf16 {
            x.to_kind(Kind::Float)
                .layer_norm([d], Some(w), Some(b), self.config.layer_norm_eps, true)
                .to_kind(Kind::BFloat16)
        } else {
            x.to_kind(Kind::Float).layer_norm(
                [d],
                Some(w),
                Some(b),
                self.config.layer_norm_eps,
                true,
            )
        }
    }

    /// Forward pass accepting `[B, 3, T, H, W]` (if `T == 1` uses `patch_embed_img` + `img_mod_embed`,
    /// otherwise uses `patch_embed` with `tubelet_size = 2` + `video_mod_embed`).
    /// Returns `[B, T_tok, H_tok, W_tok, D]` in FP32 (`no_grad`, strictly frozen!).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor, String> {
        let last = self.config.hierarchical_layers.len().saturating_sub(1);
        let taps = self.forward_taps(x, &[last])?;
        Ok(taps.into_iter().next().unwrap())
    }

    /// Forward pass returning either just the final normalized output (`all_taps = false`)
    /// or all 4 deep-self-supervision hierarchical layers `[2, 5, 8, 11]` (`all_taps = true`),
    /// each shaped `[B, T_tok, H_tok, W_tok, D]` in FP32.
    pub fn forward_hierarchical(&self, x: &Tensor, all_taps: bool) -> Result<Vec<Tensor>, String> {
        if all_taps {
            let all_pos: Vec<usize> = (0..self.config.hierarchical_layers.len()).collect();
            self.forward_taps(x, &all_pos)
        } else {
            let last = self.config.hierarchical_layers.len().saturating_sub(1);
            self.forward_taps(x, &[last])
        }
    }

    /// Early-exit hierarchical forward returning the requested tap positions (indices into
    /// `config.hierarchical_layers`, e.g. `&[0, 1, 2]` -> blocks `[2, 5, 8]`, skipping blocks
    /// `9..11` for 25% faster frozen encoding!). Each output is `[B, T_tok, H_tok, W_tok, D]` FP32.
    pub fn forward_taps(&self, x: &Tensor, tap_positions: &[usize]) -> Result<Vec<Tensor>, String> {
        let _ng = tch::no_grad_guard();
        if tap_positions.is_empty() {
            return Err("V-JEPA forward_taps requires at least one tap position".into());
        }
        let n_hier = self.config.hierarchical_layers.len();
        let mut max_layer = 0usize;
        for &pos in tap_positions {
            if pos >= n_hier {
                return Err(format!(
                    "V-JEPA tap position {pos} out of bounds for hierarchical_layers len {n_hier}"
                ));
            }
            max_layer = max_layer.max(self.config.hierarchical_layers[pos]);
        }
        if max_layer >= self.config.depth {
            return Err(format!(
                "V-JEPA tap layer {max_layer} exceeds depth {}",
                self.config.depth
            ));
        }

        let x5 = if x.dim() == 4 {
            x.unsqueeze(2) // [B, 3, 1, H, W]
        } else if x.dim() == 5 {
            x.shallow_clone()
        } else {
            return Err(format!(
                "V-JEPA expects 4D or 5D input, got dim={}",
                x.dim()
            ));
        };
        let s = x5.size();
        let (b, t_in, h_in, w_in) = (s[0], s[2], s[3], s[4]);
        let p = self.config.patch_size;
        let is_img = self.config.img_temporal_dim_size == Some(t_in);
        let t_tok = if is_img {
            t_in
        } else {
            if t_in % self.config.tubelet_size != 0 {
                return Err(format!(
                    "V-JEPA video T={t_in} must be divisible by tubelet_size={}",
                    self.config.tubelet_size
                ));
            }
            t_in / self.config.tubelet_size
        };
        let h_tok = h_in / p;
        let w_tok = w_in / p;
        let n_tok = t_tok * h_tok * w_tok;

        let compute_kind = if self.bf16 {
            Kind::BFloat16
        } else {
            Kind::Float
        };
        let x_cast = x5.to_kind(compute_kind).contiguous();

        let (pe_prefix, stride_t, mod_name) = if is_img {
            ("patch_embed_img.proj", 1i64, "img_mod_embed")
        } else {
            (
                "patch_embed.proj",
                self.config.tubelet_size,
                "video_mod_embed",
            )
        };
        let pe_w = self
            .weights
            .get(&format!("{pe_prefix}.weight"))
            .to_kind(compute_kind);
        let pe_b = self
            .weights
            .get(&format!("{pe_prefix}.bias"))
            .to_kind(compute_kind);
        let mut hidden = x_cast
            .conv3d(
                &pe_w,
                Some(&pe_b),
                [stride_t, p, p],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )
            .flatten(2, -1)
            .transpose(1, 2)
            .contiguous(); // [B, N, D]

        if self.config.modality_embedding {
            let mod_e = self.weights.get(mod_name).to_kind(compute_kind);
            hidden = hidden + mod_e;
        }

        let nh = self.config.num_heads;
        let hd = self.head_dim();
        let rot_dim = 3 * self.rope_axis_dim();
        let scale = 1.0 / (hd as f64).sqrt();
        let (cos, sin) = if self.config.use_rope {
            self.rope_3d(t_tok, h_tok, w_tok)
        } else {
            (Tensor::new(), Tensor::new())
        };

        let mut captured: Vec<Option<Tensor>> = (0..n_hier).map(|_| None).collect();

        for i in 0..=max_layer {
            let blk = format!("blocks.{i}");
            let h1 = self.layer_norm(&hidden, &format!("{blk}.norm1"));
            let qkv = self
                .weights
                .linear(&h1, &format!("{blk}.attn.qkv"), self.bf16);
            let qkv_u = qkv.reshape([b, n_tok, 3, nh, hd]).permute([2, 0, 3, 1, 4]);
            let mut q = qkv_u.select(0, 0);
            let mut k = qkv_u.select(0, 1);
            let v = qkv_u.select(0, 2);
            if self.config.use_rope {
                q = Self::apply_rope_3d(&q, &cos, &sin, rot_dim);
                k = Self::apply_rope_3d(&k, &cos, &sin, rot_dim);
            }
            let attn = if self.bf16 && self.fast_attention && self.device.is_cuda() {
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
            let attn_flat =
                attn.transpose(1, 2)
                    .contiguous()
                    .reshape([b, n_tok, self.config.embed_dim]);
            let y = self
                .weights
                .linear(&attn_flat, &format!("{blk}.attn.proj"), self.bf16);
            hidden = &hidden + y;

            let h2 = self.layer_norm(&hidden, &format!("{blk}.norm2"));
            let m = self
                .weights
                .linear(&h2, &format!("{blk}.mlp.fc1"), self.bf16)
                .gelu("none");
            let m = self
                .weights
                .linear(&m, &format!("{blk}.mlp.fc2"), self.bf16);
            hidden = &hidden + m;

            if let Some(pos) = self.config.hierarchical_layers.iter().position(|&l| l == i) {
                if tap_positions.contains(&pos) {
                    let norm_h = self
                        .layer_norm(&hidden, &format!("norms_block.{pos}"))
                        .to_kind(Kind::Float)
                        .reshape([b, t_tok, h_tok, w_tok, self.config.embed_dim]);
                    captured[pos] = Some(norm_h);
                }
            }
        }

        let mut taps_out = Vec::with_capacity(tap_positions.len());
        for &pos in tap_positions {
            let t = captured[pos]
                .as_ref()
                .ok_or_else(|| format!("V-JEPA tap position {pos} was not captured"))?
                .shallow_clone();
            taps_out.push(t);
        }
        Ok(taps_out)
    }

    /// Concatenate requested early-exit hierarchical taps along the feature dimension:
    /// returns `[B, T_tok, H_tok, W_tok, D * tap_positions.len()]` in FP32.
    pub fn forward_taps_concat(
        &self,
        x: &Tensor,
        tap_positions: &[usize],
    ) -> Result<Tensor, String> {
        let taps = self.forward_taps(x, tap_positions)?;
        if taps.len() == 1 {
            Ok(taps.into_iter().next().unwrap())
        } else {
            Ok(Tensor::cat(&taps, -1))
        }
    }

    /// Encode an arbitrary-length clip `[V, T, 3, H, W]` into dense concatenated early-exit tap
    /// tokens `[T, V, H_tok, W_tok, D * tap_positions.len()]`.
    pub fn encode_clip_taps_per_frame(
        &self,
        clip_v_t_c_h_w: &Tensor,
        tap_positions: &[usize],
        window: i64,
        stride: i64,
    ) -> Result<Tensor, String> {
        let _ng = tch::no_grad_guard();
        let s = clip_v_t_c_h_w.size();
        let (v, t_orig, _c, h, w) = (s[0], s[1], s[2], s[3], s[4]);
        let h_tok = h / self.config.patch_size;
        let w_tok = w / self.config.patch_size;
        let d_cat = self.config.embed_dim * (tap_positions.len() as i64);

        if t_orig == 1 {
            let x_img = clip_v_t_c_h_w.select(1, 0); // [V, 3, H, W]
            let out = self.forward_taps_concat(&x_img, tap_positions)?; // [V, 1, H_tok, W_tok, D_cat]
            return Ok(out.transpose(0, 1).contiguous()); // [1, V, H_tok, W_tok, D_cat]
        }

        let tube = self.config.tubelet_size;
        let win = (window.max(tube) / tube) * tube;
        let st = (stride.max(tube) / tube) * tube;

        let acc = Tensor::zeros([t_orig, v, h_tok, w_tok, d_cat], (Kind::Float, self.device));
        let counts = Tensor::zeros([t_orig, 1, 1, 1, 1], (Kind::Float, self.device));

        let mut start = 0i64;
        while start < t_orig {
            let end = (start + win).min(t_orig);
            let mut chunk = clip_v_t_c_h_w.narrow(1, start, end - start); // [V, L, 3, H, W]
            let valid_len = end - start;
            let pad = if valid_len % tube != 0 {
                tube - (valid_len % tube)
            } else {
                0
            };
            if pad > 0 {
                let last_f = chunk.narrow(1, valid_len - 1, 1).repeat([1, pad, 1, 1, 1]);
                chunk = Tensor::cat(&[&chunk, &last_f], 1);
            }
            let x5 = chunk.permute([0, 2, 1, 3, 4]).contiguous();
            let feats = self.forward_taps_concat(&x5, tap_positions)?; // [V, T_tok, H_tok, W_tok, D_cat]
            let t_pad = valid_len + pad;
            let flat =
                feats
                    .permute([0, 2, 3, 4, 1])
                    .reshape([v * h_tok * w_tok, d_cat, feats.size()[1]]);
            let up = flat
                .upsample_linear1d([t_pad], false, None)
                .narrow(2, 0, valid_len)
                .reshape([v, h_tok, w_tok, d_cat, valid_len])
                .permute([4, 0, 1, 2, 3]);

            let _ = acc.narrow(0, start, valid_len).g_add_(&up);
            let _ = counts.narrow(0, start, valid_len).g_add_scalar_(1.0);

            if end >= t_orig {
                break;
            }
            start += st;
        }
        Ok(acc / counts.clamp_min(1.0))
    }

    /// Encode an arbitrary-length clip `[V, T, 3, H, W]` into dense per-frame tokens `[T, V, H_tok, W_tok, D]`
    /// using overlapping sliding windows (default `window = 16`, `stride = 8`) and linear temporal alignment
    /// from `tubelet = 2` tokens back to every input frame.
    pub fn encode_clip_per_frame(
        &self,
        clip_v_t_c_h_w: &Tensor,
        window: i64,
        stride: i64,
    ) -> Result<Tensor, String> {
        let last = self.config.hierarchical_layers.len().saturating_sub(1);
        self.encode_clip_taps_per_frame(clip_v_t_c_h_w, &[last], window, stride)
    }
}
