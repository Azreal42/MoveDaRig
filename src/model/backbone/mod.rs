//! Native Rust + CUDA DINOv3 ViT-S/16 backbone with optional CUDA Graph capture.

mod forward;

use super::weights::Weights;
use crate::kernels;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path, sync::Mutex};
use tch::{Device, Tensor};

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

pub(super) struct FrozenGraphState {
    pub(super) shape: Vec<i64>,
    pub(super) fast_sdpa: bool,
    pub(super) fused_model: bool,
    pub(super) fused_rope: bool,
    pub(super) warmups: usize,
    pub(super) captured: bool,
    pub(super) static_in: Option<Tensor>,
    pub(super) static_out: Option<Tensor>,
    pub(super) runner: kernels::CudaGraph,
}

impl FrozenGraphState {
    pub(super) fn matches(
        &self,
        shape: &[i64],
        fast_sdpa: bool,
        fused_model: bool,
        fused_rope: bool,
    ) -> bool {
        self.shape == shape
            && self.fast_sdpa == fast_sdpa
            && self.fused_model == fused_model
            && self.fused_rope == fused_rope
    }
}

pub(super) struct FrozenTapsGraphState {
    pub(super) freeze_below: usize,
    pub(super) tap_layers: Vec<usize>,
    pub(super) fast_sdpa: bool,
    pub(super) fused_model: bool,
    pub(super) fused_rope: bool,
    pub(super) warmups: usize,
    pub(super) captured: bool,
    pub(super) static_in: Option<Tensor>,
    pub(super) static_hidden: Option<Tensor>,
    pub(super) static_taps: Vec<Tensor>,
    pub(super) runner: kernels::CudaGraph,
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
    pub(super) rope_cache: Mutex<BTreeMap<(i64, i64), (Tensor, Tensor)>>,
    pub(super) frozen_graph: Mutex<Option<FrozenGraphState>>,
    pub(super) taps_graphs: Mutex<BTreeMap<Vec<i64>, FrozenTapsGraphState>>,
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

    /// Clear cached frozen projections and captured CUDA Graphs.
    pub fn reset_runtime_caches(&self) {
        self.weights.invalidate_caches();
        *self.frozen_graph.lock().expect("frozen CUDA graph") = None;
        self.taps_graphs.lock().expect("taps CUDA graphs").clear();
    }
}
