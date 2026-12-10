use super::weights::Weights;
use crate::kernels;
use serde::Deserialize;
use std::path::Path;
use std::{collections::BTreeMap, sync::Mutex};
use tch::{Device, Kind, Tensor};

#[derive(Clone, Debug, Deserialize)]
pub struct BackboneConfig {
    pub model_type: String,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub num_register_tokens: i64,
    pub patch_size: i64,
    pub layer_norm_eps: f64,
    pub rope_theta: f64,
    pub attention_dropout: f64,
    pub drop_path_rate: f64,
    pub use_gated_mlp: bool,
    pub hidden_act: String,
    pub num_channels: i64,
    pub key_bias: bool,
    pub query_bias: bool,
    pub value_bias: bool,
    pub proj_bias: bool,
    pub mlp_bias: bool,
}

impl BackboneConfig {
    /// Embedded DINOv3 ViT-S/16 architecture specification (matches MoveDaRig checkpoints).
    pub fn dinov3_vits16() -> Self {
        Self {
            model_type: "dinov3_vit".to_owned(),
            hidden_size: 384,
            intermediate_size: 1536,
            num_hidden_layers: 12,
            num_attention_heads: 6,
            num_register_tokens: 4,
            patch_size: 16,
            layer_norm_eps: 1e-5,
            rope_theta: 100.0,
            attention_dropout: 0.0,
            drop_path_rate: 0.0,
            use_gated_mlp: false,
            hidden_act: "gelu".to_owned(),
            num_channels: 3,
            key_bias: false,
            query_bias: true,
            value_bias: true,
            proj_bias: true,
            mlp_bias: true,
        }
    }
}

struct FrozenGraphState {
    shape: Vec<i64>,
    fast_sdpa: bool,
    fused_model: bool,
    fused_rope: bool,
    warmups: usize,
    captured: bool,
    static_in: Option<Tensor>,
    static_out: Option<Tensor>,
    runner: kernels::CudaGraph,
}
impl FrozenGraphState {
    fn matches(&self, shape: &[i64], fast_sdpa: bool, fused_model: bool, fused_rope: bool) -> bool {
        self.shape == shape
            && self.fast_sdpa == fast_sdpa
            && self.fused_model == fused_model
            && self.fused_rope == fused_rope
    }
}

struct FrozenTapsGraphState {
    freeze_below: usize,
    tap_layers: Vec<usize>,
    fast_sdpa: bool,
    fused_model: bool,
    fused_rope: bool,
    warmups: usize,
    captured: bool,
    static_in: Option<Tensor>,
    static_hidden: Option<Tensor>,
    static_taps: Vec<Tensor>,
    runner: kernels::CudaGraph,
}

pub struct DinoBackbone {
    pub weights: Weights,
    pub config: BackboneConfig,
    pub bf16: bool,
    pub fused_rope: bool,
    pub fast_frozen_attention: bool,
    pub fast_trainable_attention: bool,
    pub fused_model_kernels: bool,
    pub use_cuda_graph: bool,
    rope_cache: Mutex<BTreeMap<(i64, i64), (Tensor, Tensor)>>,
    frozen_graph: Mutex<Option<FrozenGraphState>>,
    taps_graphs: Mutex<BTreeMap<Vec<i64>, FrozenTapsGraphState>>,
}

impl DinoBackbone {
    pub fn parameter_order(&self) -> Vec<String> {
        use super::weights::linear_names;
        let mut names = [
            "embeddings.cls_token",
            "embeddings.mask_token",
            "embeddings.register_tokens",
        ]
        .map(str::to_owned)
        .to_vec();
        linear_names(&mut names, "embeddings.patch_embeddings", true);
        for i in 0..12 {
            let p = format!("layer.{i}");
            linear_names(&mut names, &format!("{p}.norm1"), true);
            for projection in ["k_proj", "v_proj", "q_proj", "o_proj"] {
                linear_names(
                    &mut names,
                    &format!("{p}.attention.{projection}"),
                    projection != "k_proj",
                );
            }
            names.push(format!("{p}.layer_scale1.lambda1"));
            linear_names(&mut names, &format!("{p}.norm2"), true);
            for projection in ["up_proj", "down_proj"] {
                linear_names(&mut names, &format!("{p}.mlp.{projection}"), true);
            }
            names.push(format!("{p}.layer_scale2.lambda1"));
        }
        linear_names(&mut names, "norm", true);
        names
    }
    pub fn load(root: &Path, device: Device, bf16: bool) -> Result<Self, String> {
        let config: BackboneConfig = serde_json::from_slice(
            &std::fs::read(root.join("config.json")).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let weights = Weights::load(&root.join("model.safetensors"), "", device)?;
        Self::new(weights, config, bf16)
    }

    pub fn new(weights: Weights, config: BackboneConfig, bf16: bool) -> Result<Self, String> {
        if config.model_type != "dinov3_vit"
            || config.hidden_size != 384
            || config.intermediate_size != 1536
            || config.num_hidden_layers != 12
            || config.num_attention_heads != 6
            || config.num_register_tokens != 4
            || config.patch_size != 16
            || config.attention_dropout != 0.
            || config.drop_path_rate != 0.
            || config.use_gated_mlp
            || config.hidden_act != "gelu"
            || config.num_channels != 3
            || config.key_bias
            || !config.query_bias
            || !config.value_bias
            || !config.proj_bias
            || !config.mlp_bias
        {
            return Err("Expected production DINOv3 ViT-S/16, zero dropout, ungated GELU".into());
        }
        for (name, t) in &weights.0 {
            let trainable = name.starts_with("layer.10.")
                || name.starts_with("layer.11.")
                || name.starts_with("norm.");
            let _ = t.set_requires_grad(trainable);
        }
        weights.check("embeddings.patch_embeddings.weight", &[384, 3, 16, 16])?;
        weights.check("embeddings.patch_embeddings.bias", &[384])?;
        weights.check("embeddings.cls_token", &[1, 1, 384])?;
        weights.check("embeddings.register_tokens", &[1, 4, 384])?;
        weights.check("embeddings.mask_token", &[1, 1, 384])?;
        weights.check_norm("norm", 384)?;
        for index in 0..12 {
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                weights.check_linear(
                    &format!("layer.{index}.attention.{name}"),
                    384,
                    384,
                    name != "k_proj",
                )?;
            }
            for name in ["norm1", "norm2"] {
                weights.check_norm(&format!("layer.{index}.{name}"), 384)?;
            }
            for name in ["layer_scale1", "layer_scale2"] {
                weights.check(&format!("layer.{index}.{name}.lambda1"), &[384])?;
            }
            weights.check_linear(&format!("layer.{index}.mlp.up_proj"), 384, 1536, true)?;
            weights.check_linear(&format!("layer.{index}.mlp.down_proj"), 1536, 384, true)?;
        }
        Ok(Self {
            weights,
            config,
            bf16,
            fused_rope: false,
            fast_frozen_attention: false,
            fast_trainable_attention: false,
            fused_model_kernels: false,
            use_cuda_graph: false,
            rope_cache: Mutex::new(BTreeMap::new()),
            frozen_graph: Mutex::new(None),
            taps_graphs: Mutex::new(BTreeMap::new()),
        })
    }

    /// Configure how many trailing transformer blocks are trainable (`0..=12`).
    pub fn set_unfreeze_blocks(&self, unfreeze_blocks: usize) {
        let freeze_below = 12usize.saturating_sub(unfreeze_blocks);
        for (name, t) in &self.weights.0 {
            let trainable = if unfreeze_blocks >= 12 {
                true
            } else if unfreeze_blocks == 0 {
                false
            } else if name.starts_with("norm.") {
                true
            } else if let Some(rest) = name.strip_prefix("layer.") {
                rest.split('.')
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|idx| idx >= freeze_below)
                    .unwrap_or(false)
            } else {
                false
            };
            let _ = t.set_requires_grad(trainable);
        }
        self.reset_runtime_caches();
    }

    /// Clear cached frozen projections, canonical hidden states, and captured
    /// CUDA Graphs (must be called after restoring weights from a checkpoint).
    pub fn reset_runtime_caches(&self) {
        self.weights.invalidate_caches();
        *self.frozen_graph.lock().expect("frozen CUDA graph") = None;
        self.taps_graphs.lock().expect("taps CUDA graphs").clear();
    }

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
        let attention = if self.fused_model_kernels
            && fast_sdpa
            && self.bf16
            && cuda
            && self.fused_rope
        {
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
        // Only the final LayerScale owns an explicit FP32 cast in Python.
        // Earlier scales promote in the multiply, preserving BF16 saved inputs.
        let mlp = if self.bf16 && index == 11 {
            mlp.to_kind(Kind::Float)
        } else {
            mlp
        };
        Ok((mlp * w.get(&format!("{p}.layer_scale2.lambda1")) + hidden, None))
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

    fn forward_frozen_eager(&self, pixels: &Tensor) -> Result<Tensor, String> {
        let s = pixels.size();
        let w = &self.weights;
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(s[2] / 16, s[3] / 16, pixels.device());
        let patches = if self.bf16 && self.fused_model_kernels && cuda {
            // Exact stride-16 patch embedding via BF16 GEMM (~3.2x faster than conv2d on Blackwell).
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
        let mut hidden = Tensor::cat(
            &[
                w.get("embeddings.cls_token").expand([s[0], -1, -1], true),
                w.get("embeddings.register_tokens")
                    .expand([s[0], -1, -1], true),
                patches,
            ],
            1,
        );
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
                // Non-matching shape (e.g. validation or epoch tail): run eager
                // without evicting the steady-state training CUDA Graph.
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
            // Capture records kernels without executing them; replay once now so
            // `static_out` holds the real output for the capture step itself.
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

    /// Execute frozen embeddings + layers 0..10 under no_grad, using a captured
    /// thread-local CUDA Graph on steady-state fixed shapes when enabled.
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
    pub fn forward_tail(&self, mut hidden: Tensor, height: i64, width: i64) -> Result<Tensor, String> {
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
        let w = &self.weights;
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(s[2] / 16, s[3] / 16, pixels.device());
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
        // to the FP32 residual stream (matching `forward_frozen_eager` and the
        // FP32 hidden contract of `LayerScaleAddLayerNorm` / `w.norm`).
        let mut hidden = Tensor::cat(
            &[
                w.get("embeddings.cls_token").expand([s[0], -1, -1], true),
                w.get("embeddings.register_tokens")
                    .expand([s[0], -1, -1], true),
                patches,
            ],
            1,
        );
        let tokens = hidden.size()[1];
        let fast_sdpa = self.fast_frozen_attention;
        let mut next_norm = None;
        let mut captured_taps = Vec::new();
        for index in 0..freeze_below {
            let fuse_next = (index + 1 < freeze_below).then(|| format!("layer.{}.norm1", index + 1));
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

    /// Multi-scale DINOv3 forward returning `[N, G*G, 384]` spatial taps at `tap_layers` (1-based,
    /// matching HuggingFace `output_hidden_states=True`, i.e., pre-`norm` outputs of `layer[k-1]`).
    /// Blocks `0..freeze_below` run under `no_grad` (with per-shape CUDA Graph capture when enabled),
    /// while blocks `freeze_below..12` run with live autograd and fused Blackwell CUDA kernels.
    pub fn forward_taps(
        &self,
        pixels: &Tensor,
        freeze_below: usize,
        tap_layers: &[usize],
    ) -> Result<Vec<Tensor>, String> {
        let s = pixels.size();
        if s.len() != 4 || s[1] != 3 || s[2] % 16 != 0 || s[3] % 16 != 0 {
            return Err(format!("forward_taps requires NCHW multiple-of-16 input, got {s:?}"));
        }
        let batch = s[0];
        let height = s[2];
        let width = s[3];
        let cuda = pixels.device().is_cuda();
        let (cos, sin) = self.rope(height / 16, width / 16, pixels.device());

        let (mut hidden, mut tap_map): (Tensor, BTreeMap<usize, Tensor>) = if freeze_below > 0 {
            let frozen_taps_idx: Vec<usize> = tap_layers
                .iter()
                .copied()
                .filter(|&k| k <= freeze_below)
                .collect();
            let (h, taps_vec) = if self.use_cuda_graph && cuda && !pixels.requires_grad() {
                let mut graphs = self.taps_graphs.lock().expect("taps CUDA graphs");
                if let Some(st) = graphs.get_mut(&s) {
                    let ok = st.freeze_below == freeze_below
                        && st.tap_layers == frozen_taps_idx
                        && st.fast_sdpa == self.fast_frozen_attention
                        && st.fused_model == self.fused_model_kernels
                        && st.fused_rope == self.fused_rope;
                    if !ok {
                        drop(graphs);
                        tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))?
                    } else if st.captured {
                        let _g = tch::no_grad_guard();
                        let _ = st.static_in.as_mut().unwrap().copy_(pixels);
                        st.runner.replay()?;
                        let out_h = st.static_hidden.as_ref().unwrap().copy();
                        let out_t = st.static_taps.iter().map(|t| t.copy()).collect();
                        (out_h, out_t)
                    } else if st.warmups < 2 {
                        st.warmups += 1;
                        st.runner.warmup(|| {
                            tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))
                        })?
                    } else {
                        let static_in = tch::no_grad(|| pixels.copy());
                        let (sh, staps) = st.runner.capture(|| {
                            tch::no_grad(|| self.run_embed_and_prefix(&static_in, freeze_below, &frozen_taps_idx))
                        })?;
                        st.runner.replay()?;
                        let out_h = tch::no_grad(|| sh.copy());
                        let out_t = tch::no_grad(|| staps.iter().map(|t| t.copy()).collect());
                        st.static_in = Some(static_in);
                        st.static_hidden = Some(sh);
                        st.static_taps = staps;
                        st.captured = true;
                        (out_h, out_t)
                    }
                } else if graphs.len() < 4 {
                    if let Some(runner) = kernels::CudaGraph::new(pixels.device())? {
                        let res = runner.warmup(|| {
                            tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))
                        })?;
                        graphs.insert(
                            s.clone(),
                            FrozenTapsGraphState {
                                freeze_below,
                                tap_layers: frozen_taps_idx.clone(),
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
                        res
                    } else {
                        drop(graphs);
                        tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))?
                    }
                } else {
                    drop(graphs);
                    tch::no_grad(|| self.run_embed_and_prefix(pixels, freeze_below, &frozen_taps_idx))?
                }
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
        // HF initializes this nonpersistent buffer on CPU before model.to(cuda).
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
