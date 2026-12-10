//! Forward execution, patch embedding, RoPE cache, and CUDA Graph paths for `DinoBackbone`.

use super::{DinoBackbone, FrozenGraphState, FrozenTapsGraphState};
use crate::kernels;
use std::collections::BTreeMap;
use tch::{Device, Kind, Tensor};

impl DinoBackbone {
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        hidden: Tensor,
        pre_norm1: Option<Tensor>,
        index: usize,
        next_norm: Option<&str>,
        cos: &Tensor,
        sin: &Tensor,
        batch: i64,
        tokens: i64,
        fast_sdpa: bool,
        cuda: bool,
    ) -> Result<(Tensor, Option<Tensor>), String> {
        let w = &self.weights;
        let p = format!("layer.{index}");
        let fused = self.fused_model_kernels && cuda;
        let norm = match pre_norm1 {
            Some(n) => n,
            None => w.norm(&hidden, &format!("{p}.norm1"), self.config.layer_norm_eps),
        };
        let attention =
            if self.fused_model_kernels && fast_sdpa && self.bf16 && cuda && self.fused_rope {
                let qkv = w.qkv_raw(&norm, &format!("{p}.attention"), true);
                let (q, k, v) = kernels::qkv_rotary_bf16(&qkv, cos, sin, 6)?;
                kernels::fast_attention(&q, &k, &v, 0.125)?
            } else {
                let (q_raw, k_raw, v_raw) = if self.fused_model_kernels {
                    let (q, k, v) = w.qkv(&norm, &format!("{p}.attention"), self.bf16);
                    (
                        q.reshape([batch, tokens, 6, 64]).transpose(1, 2),
                        k.reshape([batch, tokens, 6, 64]).transpose(1, 2),
                        v.reshape([batch, tokens, 6, 64]).transpose(1, 2),
                    )
                } else {
                    let project = |name: &str| {
                        w.linear(&norm, &format!("{p}.attention.{name}"), self.bf16)
                            .view([batch, tokens, 6, 64])
                            .transpose(1, 2)
                    };
                    (project("q_proj"), project("k_proj"), project("v_proj"))
                };
                if fast_sdpa && self.bf16 && cuda {
                    let (q, k) = kernels::rotary_bf16(&q_raw, &k_raw, cos, sin, self.fused_rope)?;
                    kernels::fast_attention(&q, &k, &v_raw, 0.125)?
                } else {
                    let as_f32 = |t: Tensor| {
                        if t.kind() == Kind::Float {
                            t
                        } else {
                            t.to_kind(Kind::Float)
                        }
                    };
                    let (q, k) =
                        kernels::rotary(&q_raw, &k_raw, cos, sin, self.fused_rope && cuda)?;
                    kernels::stable_attention(&as_f32(q), &as_f32(k), &as_f32(v_raw), 0.125)?
                }
            }
            .transpose(1, 2)
            .contiguous()
            .reshape([batch, tokens, 384]);
        let o_out = w.linear(&attention, &format!("{p}.attention.o_proj"), self.bf16);
        let (hidden, norm2) = if fused {
            if self.bf16 {
                kernels::layerscale_add_layernorm_bf16_out(
                    &o_out,
                    &hidden,
                    w.get(&format!("{p}.layer_scale1.lambda1")),
                    w.get(&format!("{p}.norm2.weight")),
                    w.get(&format!("{p}.norm2.bias")),
                    self.config.layer_norm_eps,
                )?
            } else {
                kernels::layerscale_add_layernorm(
                    &o_out,
                    &hidden,
                    w.get(&format!("{p}.layer_scale1.lambda1")),
                    w.get(&format!("{p}.norm2.weight")),
                    w.get(&format!("{p}.norm2.bias")),
                    self.config.layer_norm_eps,
                )?
            }
        } else {
            let h = o_out * w.get(&format!("{p}.layer_scale1.lambda1")) + hidden;
            let n = w.norm(&h, &format!("{p}.norm2"), self.config.layer_norm_eps);
            (h, n)
        };
        let mlp = w
            .linear(&norm2, &format!("{p}.mlp.up_proj"), self.bf16)
            .gelu("none");
        let mlp = w.linear(&mlp, &format!("{p}.mlp.down_proj"), self.bf16);
        if fused {
            if let Some(next_name) = next_norm {
                let (h, next_n) = if self.bf16 && next_name != "norm" {
                    kernels::layerscale_add_layernorm_bf16_out(
                        &mlp,
                        &hidden,
                        w.get(&format!("{p}.layer_scale2.lambda1")),
                        w.get(&format!("{next_name}.weight")),
                        w.get(&format!("{next_name}.bias")),
                        self.config.layer_norm_eps,
                    )?
                } else {
                    kernels::layerscale_add_layernorm(
                        &mlp,
                        &hidden,
                        w.get(&format!("{p}.layer_scale2.lambda1")),
                        w.get(&format!("{next_name}.weight")),
                        w.get(&format!("{next_name}.bias")),
                        self.config.layer_norm_eps,
                    )?
                };
                return Ok((h, Some(next_n)));
            }
        }
        let mlp = if self.bf16 && index == 11 {
            mlp.to_kind(Kind::Float)
        } else {
            mlp
        };
        Ok((
            mlp * w.get(&format!("{p}.layer_scale2.lambda1")) + hidden,
            None,
        ))
    }

    fn validate_pixels(&self, pixels: &Tensor) -> Result<(i64, i64, i64), String> {
        const MAX_IMAGES: i64 = 544;
        let s = pixels.size();
        if s.len() != 4
            || s[0] < 1
            || s[0] > MAX_IMAGES
            || s[1] != 3
            || s[2] < 32
            || s[3] < 32
            || s[2] % 16 != 0
            || s[3] % 16 != 0
            || pixels.kind() != Kind::Float
            || self.bf16 && !pixels.device().is_cuda()
        {
            return Err(format!(
                "Backbone requires 1..={MAX_IMAGES} FP32 NCHW images, patch-aligned size and CUDA for BF16"
            ));
        }
        Ok((s[0], s[2], s[3]))
    }

    fn embed_tokens(&self, pixels: &Tensor, cuda: bool) -> Tensor {
        let s = pixels.size();
        let w = &self.weights;
        let patches = if self.bf16 && self.fused_model_kernels && cuda {
            let ph = s[2] / 16;
            let pw = s[3] / 16;
            let patch_in = pixels
                .to_kind(Kind::BFloat16)
                .reshape([s[0], 3, ph, 16, pw, 16])
                .permute([0, 2, 4, 1, 3, 5])
                .reshape([s[0], ph * pw, 768]);
            let w_lin = w
                .bf16_cached("embeddings.patch_embeddings.weight")
                .reshape([384, 768]);
            patch_in.linear(
                &w_lin,
                Some(&w.bf16_cached("embeddings.patch_embeddings.bias")),
            )
        } else if self.bf16 {
            pixels
                .to_kind(Kind::BFloat16)
                .conv2d(
                    &w.bf16_cached("embeddings.patch_embeddings.weight"),
                    Some(&w.bf16_cached("embeddings.patch_embeddings.bias")),
                    [16, 16],
                    [0, 0],
                    [1, 1],
                    1,
                )
                .flatten(2, 3)
                .transpose(1, 2)
        } else {
            pixels
                .conv2d(
                    w.get("embeddings.patch_embeddings.weight"),
                    Some(w.get("embeddings.patch_embeddings.bias")),
                    [16, 16],
                    [0, 0],
                    [1, 1],
                    1,
                )
                .flatten(2, 3)
                .transpose(1, 2)
        };
        // Keep cls_token and register_tokens FP32 so Tensor::cat promotes `hidden`
        // to the FP32 residual stream (matching `LayerScaleAddLayerNorm` / `w.norm`).
        Tensor::cat(
            &[
                w.get("embeddings.cls_token").expand([s[0], -1, -1], true),
                w.get("embeddings.register_tokens")
                    .expand([s[0], -1, -1], true),
                patches,
            ],
            1,
        )
    }

    fn forward_frozen_eager(&self, pixels: &Tensor) -> Result<Tensor, String> {
        let s = pixels.size();
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(s[2] / 16, s[3] / 16, pixels.device());
        let mut hidden = self.embed_tokens(pixels, cuda);
        let tokens = hidden.size()[1];
        let fast_sdpa = self.fast_frozen_attention && !pixels.requires_grad();
        let mut next_norm = None;
        for index in 0..10 {
            let fuse_next = (index < 9).then(|| format!("layer.{}.norm1", index + 1));
            let (h, n) = self.run_block(
                hidden,
                next_norm,
                index,
                fuse_next.as_deref(),
                &cos,
                &sin,
                s[0],
                tokens,
                fast_sdpa,
                cuda,
            )?;
            hidden = h;
            next_norm = n;
        }
        Ok(hidden)
    }

    fn forward_frozen_graphed(&self, pixels: &Tensor) -> Result<Tensor, String> {
        let shape = pixels.size();
        let fast_sdpa = self.fast_frozen_attention;
        let mut slot = self.frozen_graph.lock().expect("frozen CUDA graph");
        if let Some(state) = slot.as_mut() {
            if !state.matches(&shape, fast_sdpa, self.fused_model_kernels, self.fused_rope) {
                return tch::no_grad(|| self.forward_frozen_eager(pixels));
            }
            if state.captured {
                let _guard = tch::no_grad_guard();
                let _ = state.static_in.as_mut().unwrap().copy_(pixels);
                state.runner.replay()?;
                return Ok(state.static_out.as_ref().unwrap().copy());
            }
            if state.warmups < 2 {
                state.warmups += 1;
                return state
                    .runner
                    .warmup(|| tch::no_grad(|| self.forward_frozen_eager(pixels)));
            }
            let static_in = tch::no_grad(|| pixels.copy());
            let static_out = state
                .runner
                .capture(|| tch::no_grad(|| self.forward_frozen_eager(&static_in)))?;
            state.runner.replay()?;
            let out = tch::no_grad(|| static_out.copy());
            state.static_in = Some(static_in);
            state.static_out = Some(static_out);
            state.captured = true;
            return Ok(out);
        }
        if let Some(runner) = kernels::CudaGraph::new(pixels.device())? {
            let out = runner.warmup(|| tch::no_grad(|| self.forward_frozen_eager(pixels)))?;
            *slot = Some(FrozenGraphState {
                shape,
                fast_sdpa,
                fused_model: self.fused_model_kernels,
                fused_rope: self.fused_rope,
                warmups: 1,
                captured: false,
                static_in: None,
                static_out: None,
                runner,
            });
            return Ok(out);
        }
        tch::no_grad(|| self.forward_frozen_eager(pixels))
    }

    /// Execute frozen embeddings + layers 0..10 under no_grad, using CUDA Graphs when enabled.
    pub fn forward_frozen(&self, pixels: &Tensor) -> Result<Tensor, String> {
        let _ = self.validate_pixels(pixels)?;
        if pixels.requires_grad() {
            return self.forward_frozen_eager(pixels);
        }
        if self.use_cuda_graph && pixels.device().is_cuda() {
            return self.forward_frozen_graphed(pixels);
        }
        tch::no_grad(|| self.forward_frozen_eager(pixels))
    }

    /// Execute trainable layers 10..12 + final LayerNorm and reshape to `[N, 384, H/16, W/16]`.
    pub fn forward_tail(
        &self,
        mut hidden: Tensor,
        height: i64,
        width: i64,
    ) -> Result<Tensor, String> {
        let w = &self.weights;
        let cuda = hidden.device().is_cuda();
        let batch = hidden.size()[0];
        let tokens = hidden.size()[1];
        let (cos, sin) = self.rope(height / 16, width / 16, hidden.device());
        let fast_tail_sdpa = self.fast_trainable_attention;
        let (h10, norm11) = self.run_block(
            hidden,
            None,
            10,
            Some("layer.11.norm1"),
            &cos,
            &sin,
            batch,
            tokens,
            fast_tail_sdpa,
            cuda,
        )?;
        let (h11, final_norm) = self.run_block(
            h10,
            norm11,
            11,
            Some("norm"),
            &cos,
            &sin,
            batch,
            tokens,
            fast_tail_sdpa,
            cuda,
        )?;
        hidden = match final_norm {
            Some(n) => n,
            None => w.norm(&h11, "norm", self.config.layer_norm_eps),
        };
        Ok(hidden
            .narrow(1, 5, tokens - 5)
            .transpose(1, 2)
            .reshape([batch, 384, height / 16, width / 16])
            .contiguous())
    }

    /// Zero-dropout inference forward pass returning spatial feature maps `[N, 384, H/16, W/16]`.
    pub fn forward(&self, pixels: &Tensor) -> Result<Tensor, String> {
        let (_, height, width) = self.validate_pixels(pixels)?;
        let hidden = self.forward_frozen(pixels)?;
        self.forward_tail(hidden, height, width)
    }

    fn run_embed_and_prefix(
        &self,
        pixels: &Tensor,
        freeze_below: usize,
        tap_layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), String> {
        let s = pixels.size();
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(s[2] / 16, s[3] / 16, pixels.device());
        let mut hidden = self.embed_tokens(pixels, cuda);
        let tokens = hidden.size()[1];
        let fast_sdpa = self.fast_frozen_attention;
        let mut next_norm = None;
        let mut captured_taps = Vec::new();
        for index in 0..freeze_below {
            let fuse_next =
                (index + 1 < freeze_below).then(|| format!("layer.{}.norm1", index + 1));
            let (h, n) = self.run_block(
                hidden,
                next_norm,
                index,
                fuse_next.as_deref(),
                &cos,
                &sin,
                s[0],
                tokens,
                fast_sdpa,
                cuda,
            )?;
            hidden = h;
            next_norm = n;
            let layer_num = index + 1;
            if tap_layers.contains(&layer_num) {
                captured_taps.push(hidden.narrow(1, 5, tokens - 5).contiguous());
            }
        }
        Ok((hidden, captured_taps))
    }

    fn forward_taps_frozen_graphed(
        &self,
        pixels: &Tensor,
        s: &[i64],
        freeze_below: usize,
        frozen_taps_idx: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), String> {
        let mut graphs = self.taps_graphs.lock().expect("taps CUDA graphs");
        if let Some(st) = graphs.get_mut(s) {
            let ok = st.freeze_below == freeze_below
                && st.tap_layers == frozen_taps_idx
                && st.fast_sdpa == self.fast_frozen_attention
                && st.fused_model == self.fused_model_kernels
                && st.fused_rope == self.fused_rope;
            if !ok {
                drop(graphs);
                return tch::no_grad(|| {
                    self.run_embed_and_prefix(pixels, freeze_below, frozen_taps_idx)
                });
            }
            if st.captured {
                let _g = tch::no_grad_guard();
                let _ = st.static_in.as_mut().unwrap().copy_(pixels);
                st.runner.replay()?;
                let out_h = st.static_hidden.as_ref().unwrap().copy();
                let out_t = st.static_taps.iter().map(|t| t.copy()).collect();
                return Ok((out_h, out_t));
            }
            if st.warmups < 2 {
                st.warmups += 1;
                return st.runner.warmup(|| {
                    tch::no_grad(|| {
                        self.run_embed_and_prefix(pixels, freeze_below, frozen_taps_idx)
                    })
                });
            }
            let static_in = tch::no_grad(|| pixels.copy());
            let (sh, staps) = st.runner.capture(|| {
                tch::no_grad(|| {
                    self.run_embed_and_prefix(&static_in, freeze_below, frozen_taps_idx)
                })
            })?;
            st.runner.replay()?;
            let out_h = tch::no_grad(|| sh.copy());
            let out_t = tch::no_grad(|| staps.iter().map(|t| t.copy()).collect());
            st.static_in = Some(static_in);
            st.static_hidden = Some(sh);
            st.static_taps = staps;
            st.captured = true;
            return Ok((out_h, out_t));
        }
        if graphs.len() < 4 {
            if let Some(runner) = kernels::CudaGraph::new(pixels.device())? {
                let res = runner.warmup(|| {
                    tch::no_grad(|| {
                        self.run_embed_and_prefix(pixels, freeze_below, frozen_taps_idx)
                    })
                })?;
                graphs.insert(
                    s.to_vec(),
                    FrozenTapsGraphState {
                        freeze_below,
                        tap_layers: frozen_taps_idx.to_vec(),
                        fast_sdpa: self.fast_frozen_attention,
                        fused_model: self.fused_model_kernels,
                        fused_rope: self.fused_rope,
                        warmups: 1,
                        captured: false,
                        static_in: None,
                        static_hidden: None,
                        static_taps: Vec::new(),
                        runner,
                    },
                );
                return Ok(res);
            }
        }
        drop(graphs);
        tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, frozen_taps_idx))
    }

    /// Multi-scale DINOv3 forward returning `[N, G*G, 384]` spatial taps at `tap_layers` (1-based).
    pub fn forward_taps(
        &self,
        pixels: &Tensor,
        freeze_below: usize,
        tap_layers: &[usize],
    ) -> Result<Vec<Tensor>, String> {
        let s = pixels.size();
        if s.len() != 4 || s[1] != 3 || s[2] % 16 != 0 || s[3] % 16 != 0 {
            return Err(format!(
                "forward_taps requires NCHW multiple-of-16 input, got {s:?}"
            ));
        }
        let (batch, height, width) = (s[0], s[2], s[3]);
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(height / 16, width / 16, pixels.device());

        let (mut hidden, mut tap_map): (Tensor, BTreeMap<usize, Tensor>) = if freeze_below > 0 {
            let frozen_taps_idx: Vec<usize> = tap_layers
                .iter()
                .copied()
                .filter(|&k| k <= freeze_below)
                .collect();
            let (h, taps_vec) = if self.use_cuda_graph && cuda && !pixels.requires_grad() {
                self.forward_taps_frozen_graphed(pixels, &s, freeze_below, &frozen_taps_idx)?
            } else {
                tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))?
            };
            let mut map = BTreeMap::new();
            for (k, t) in frozen_taps_idx.into_iter().zip(taps_vec) {
                map.insert(k, t);
            }
            (h.detach(), map)
        } else {
            let (h, _) = self.run_embed_and_prefix(pixels, 0, &[])?;
            (h, BTreeMap::new())
        };

        let tokens = hidden.size()[1];
        let fast_sdpa = self.fast_trainable_attention;
        let mut next_norm = None;
        for index in freeze_below..12 {
            let fuse_next = (index < 11).then(|| format!("layer.{}.norm1", index + 1));
            let (h, n) = self.run_block(
                hidden,
                next_norm,
                index,
                fuse_next.as_deref(),
                &cos,
                &sin,
                batch,
                tokens,
                fast_sdpa,
                cuda,
            )?;
            hidden = h;
            next_norm = n;
            let layer_num = index + 1;
            if tap_layers.contains(&layer_num) {
                tap_map.insert(layer_num, hidden.narrow(1, 5, tokens - 5));
            }
        }
        let mut out = Vec::with_capacity(tap_layers.len());
        for &k in tap_layers {
            out.push(
                tap_map
                    .remove(&k)
                    .ok_or_else(|| format!("Missing DINOv3 tap layer {k}"))?,
            );
        }
        Ok(out)
    }

    fn rope(&self, height: i64, width: i64, device: Device) -> (Tensor, Tensor) {
        let mut cache = self.rope_cache.lock().expect("RoPE cache");
        if let Some((c, s)) = cache.get(&(height, width)) {
            return (c.shallow_clone(), s.shallow_clone());
        }
        let h = (Tensor::arange(height, (Kind::Float, device)) + 0.5) / height as f64;
        let w = (Tensor::arange(width, (Kind::Float, device)) + 0.5) / width as f64;
        let coordinates =
            Tensor::stack(&Tensor::meshgrid_indexing(&[h, w], "ij"), -1).flatten(0, 1) * 2. - 1.;
        let exponent = Tensor::arange(16, (Kind::Float, Device::Cpu)) * 0.0625;
        let frequency = Tensor::pow_scalar(self.config.rope_theta, &exponent)
            .reciprocal()
            .to_device(device);
        let angles =
            (coordinates.unsqueeze(-1) * (2. * std::f64::consts::PI) * frequency.view([1, 1, 16]))
                .flatten(1, 2)
                .repeat([1, 2]);
        let (c, s) = (angles.cos(), angles.sin());
        if cache.len() >= 32 {
            cache.clear();
        }
        cache.insert((height, width), (c.shallow_clone(), s.shallow_clone()));
        (c, s)
    }
}
