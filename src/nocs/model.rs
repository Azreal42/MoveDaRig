//! Native Rust + CUDA `NocsPoseNet` (v3/v4 39.69M & v5 DINOv3 + Frozen V-JEPA 2.1 `[b2,b5,b8]`
//! golden-path dual-backbone, exact Python `state_dict` compatibility).

use super::joint_prior::{JointPriorConfig, RigAgnosticJointPrior};
use super::io as ckpt_io;
use crate::{
    kernels,
    model::{
        backbone::{BackboneConfig, DinoBackbone},
        vjepa::{DEFAULT_VJEPA_DIR, VjepaBackbone},
        weights::Weights,
    },
};
use std::{collections::BTreeMap, f64::consts::PI, path::Path, sync::Arc};
use tch::{Device, Kind, Tensor};

pub const DEFAULT_CHECKPOINT_PATH: &str = "models/model_p4_mono.safetensors";

#[derive(Clone, Debug)]
pub struct NocsModelConfig {
    pub backbone_dir: Option<String>,
    pub img_size: i64,
    pub out_size: i64,
    pub hidden_dim: i64,
    pub num_transformer_layers: usize,
    pub num_heads: i64,
    pub mlp_ratio: f64,
    pub fourier_freqs: i64,
    pub unfreeze_backbone_blocks: usize,
    pub tap_layers: [usize; 4],
    pub bf16: bool,
    pub fused_kernels: bool,
    pub use_cuda_graph: bool,
    pub use_vjepa_adapter: bool,
    pub vjepa_dim: i64,
    /// Dual-backbone DINOv3 + frozen V-JEPA 2.1 (`[b2, b5, b8]`) feature fusion.
    pub use_vjepa_v5: bool,
    pub vjepa_dir: String,
    pub vjepa_taps: Vec<usize>,
    pub vjepa_gate_init: f64,
    /// Built-in 1D-RoPE factorized temporal attention across ordered video frames.
    pub use_temporal: bool,
    pub num_temporal_layers: usize,
    /// High-resolution post-`up_96` occlusion-safe refinement head.
    pub use_hi_refine: bool,
    /// P3/P4 rig-agnostic root-relative kinematic completion prior (`12.33M` params).
    pub use_joint_prior: bool,
}

impl Default for NocsModelConfig {
    fn default() -> Self {
        Self {
            backbone_dir: None,
            img_size: 512,
            out_size: 128,
            hidden_dim: 384,
            num_transformer_layers: 6,
            num_heads: 6,
            mlp_ratio: 4.0,
            fourier_freqs: 6,
            unfreeze_backbone_blocks: 0,
            tap_layers: [3, 6, 9, 12],
            bf16: true,
            fused_kernels: true,
            use_cuda_graph: false,
            use_vjepa_adapter: false,
            vjepa_dim: 768,
            use_vjepa_v5: false,
            vjepa_dir: DEFAULT_VJEPA_DIR.to_owned(),
            vjepa_taps: vec![0, 1, 2],
            vjepa_gate_init: 0.1,
            use_temporal: false,
            num_temporal_layers: 2,
            use_hi_refine: false,
            use_joint_prior: false,
        }
    }
}

pub struct NocsOutput {
    pub nocs: Tensor,
    pub nocs_attn: Tensor,
    pub z_rel: Tensor,
    pub log_sigma_nocs: Tensor,
    pub log_sigma_z: Tensor,
    pub conf_nocs: Tensor,
    pub conf_z: Tensor,
    pub fg_logit: Tensor,
    pub fg_prob: Tensor,
    /// Optional post-`ViewBlocks` + V-JEPA + temporal query tokens `[B, Cq*G*G, D]` (`return_tokens=true`).
    pub q_tokens: Option<Tensor>,
}

pub struct ParamGroupSpec {
    pub name: String,
    pub tensor: Tensor,
    pub lr_scale: f64,
    pub weight_decay: f64,
}

pub fn fourier_encode_3d(x: &Tensor, num_freqs: i64) -> Tensor {
    let freqs = Tensor::pow_scalar(2.0f64, &Tensor::arange(num_freqs, (x.kind(), x.device()))) * PI;
    let angles = x.unsqueeze(-1) * freqs;
    let mut flat_shape = x.size();
    let last = flat_shape.len() - 1;
    flat_shape[last] = 3 * num_freqs;
    let sin_v = angles.sin().reshape(&flat_shape);
    let cos_v = angles.cos().reshape(&flat_shape);
    Tensor::cat(&[x, &sin_v, &cos_v], -1)
}

pub struct NocsPoseNet {
    pub cfg: NocsModelConfig,
    pub backbone: DinoBackbone,
    /// Shared frozen V-JEPA 2.1 ViT-B/16 backbone (`Arc`-shared across raw & EMA, zero extra VRAM).
    pub vjepa: Option<Arc<VjepaBackbone>>,
    pub head: Weights,
    /// Optional P3/P4 `RigAgnosticJointPrior` (`joint_prior.*` in unified `.safetensors`).
    pub joint_prior: Option<RigAgnosticJointPrior>,
    pub device: Device,
    freq_cache: Tensor,
}

fn insert_trainable_param(
    map: &mut BTreeMap<String, Tensor>,
    name: String,
    t: Tensor,
    device: Device,
) {
    let t = t.to_kind(Kind::Float).to_device(device).contiguous();
    let _ = t.set_requires_grad(true);
    map.insert(name, t);
}

fn add_linear_param(
    map: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    in_f: i64,
    out_f: i64,
    device: Device,
) {
    let bound = 1.0 / (in_f as f64).sqrt();
    let w = Tensor::empty([out_f, in_f], (Kind::Float, device)).uniform_(-bound, bound);
    let b = Tensor::empty([out_f], (Kind::Float, device)).uniform_(-bound, bound);
    insert_trainable_param(map, format!("{prefix}.weight"), w, device);
    insert_trainable_param(map, format!("{prefix}.bias"), b, device);
}

fn add_norm_param(map: &mut BTreeMap<String, Tensor>, prefix: &str, d: i64, device: Device) {
    insert_trainable_param(
        map,
        format!("{prefix}.weight"),
        Tensor::ones([d], (Kind::Float, device)),
        device,
    );
    insert_trainable_param(
        map,
        format!("{prefix}.bias"),
        Tensor::zeros([d], (Kind::Float, device)),
        device,
    );
}

#[allow(clippy::too_many_arguments)]
fn add_conv2d_grouped_param(
    map: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    in_c: i64,
    out_c: i64,
    k: i64,
    groups: i64,
    bias: bool,
    zero_init: bool,
    device: Device,
) {
    let in_per_grp = in_c / groups;
    let fan_in = (in_per_grp * k * k) as f64;
    let bound = 1.0 / fan_in.sqrt();
    let w = if zero_init {
        Tensor::zeros([out_c, in_per_grp, k, k], (Kind::Float, device))
    } else {
        Tensor::empty([out_c, in_per_grp, k, k], (Kind::Float, device)).uniform_(-bound, bound)
    };
    insert_trainable_param(map, format!("{prefix}.weight"), w, device);
    if bias {
        let b = if zero_init {
            Tensor::zeros([out_c], (Kind::Float, device))
        } else {
            Tensor::empty([out_c], (Kind::Float, device)).uniform_(-bound, bound)
        };
        insert_trainable_param(map, format!("{prefix}.bias"), b, device);
    }
}

fn init_v5_missing_params(
    head_map: &mut BTreeMap<String, Tensor>,
    cfg: &NocsModelConfig,
    gate_init: f64,
    device: Device,
) {
    let d = cfg.hidden_dim;
    let vj_dim = cfg.vjepa_dim;
    tch::no_grad(|| {
        if cfg.use_vjepa_v5 && !head_map.contains_key("vjepa_pre.gate") {
            add_norm_param(head_map, "vjepa_pre.norm", vj_dim, device);
            add_linear_param(head_map, "vjepa_pre.proj.0", vj_dim, d, device);
            add_linear_param(head_map, "vjepa_pre.proj.2", d, d, device);
            insert_trainable_param(
                head_map,
                "vjepa_pre.gate".into(),
                Tensor::full([d], gate_init, (Kind::Float, device)),
                device,
            );
        }
        if cfg.use_vjepa_v5 && !head_map.contains_key("vjepa_post.gate") {
            add_norm_param(head_map, "vjepa_post.norm_vj", vj_dim, device);
            add_norm_param(head_map, "vjepa_post.norm_q", d, device);
            add_linear_param(head_map, "vjepa_post.fc1", vj_dim + d, d, device);
            add_conv2d_grouped_param(head_map, "vjepa_post.dwconv", d, d, 3, d, true, false, device);
            add_linear_param(head_map, "vjepa_post.fc2", d, d, device);
            insert_trainable_param(
                head_map,
                "vjepa_post.gate".into(),
                Tensor::full([d], gate_init, (Kind::Float, device)),
                device,
            );
        }
        if (cfg.use_hi_refine || cfg.use_vjepa_v5) && !head_map.contains_key("hi_refine.conv2.weight")
        {
            add_conv2d_grouped_param(head_map, "hi_refine.tok_proj", d, 64, 1, 1, true, false, device);
            add_conv2d_grouped_param(head_map, "hi_refine.conv1", 96 + 64, 64, 3, 1, true, false, device);
            add_conv2d_grouped_param(head_map, "hi_refine.conv2", 64, 7, 1, 1, true, true, device);
        }
        if cfg.use_temporal && !head_map.contains_key("temporal_blocks.gate") {
            for li in 0..cfg.num_temporal_layers {
                let lp = format!("temporal_blocks.layers.{li}");
                add_norm_param(head_map, &format!("{lp}.norm_t"), d, device);
                add_linear_param(head_map, &format!("{lp}.qkv"), d, d * 3, device);
                add_linear_param(head_map, &format!("{lp}.proj"), d, d, device);
                add_norm_param(head_map, &format!("{lp}.norm_s"), d, device);
                add_conv2d_grouped_param(head_map, &format!("{lp}.dwconv"), d, d, 3, d, true, false, device);
                add_linear_param(head_map, &format!("{lp}.pw1"), d, d * 2, device);
                add_linear_param(head_map, &format!("{lp}.pw2"), d * 2, d, device);
            }
            add_norm_param(head_map, "temporal_blocks.out_norm", d, device);
            add_linear_param(head_map, "temporal_blocks.out_proj", d, d, device);
            insert_trainable_param(
                head_map,
                "temporal_blocks.gate".into(),
                Tensor::zeros([d], (Kind::Float, device)),
                device,
            );
        }
    });
}

impl NocsPoseNet {
    /// Initialize a fresh `NocsPoseNet` from pretrained DINOv3 (and optional frozen V-JEPA 2.1 v5).
    pub fn from_backbone(mut cfg: NocsModelConfig, device: Device) -> Result<Self, String> {
        let bb_dir = cfg
            .backbone_dir
            .as_deref()
            .ok_or("from_backbone requires backbone_dir to be set")?;
        let mut backbone = DinoBackbone::load(Path::new(bb_dir), device, cfg.bf16)?;
        backbone.fused_rope = cfg.fused_kernels;
        backbone.fast_frozen_attention = cfg.fused_kernels;
        backbone.fast_trainable_attention = cfg.fused_kernels;
        backbone.fused_model_kernels = cfg.fused_kernels;
        backbone.use_cuda_graph = cfg.use_cuda_graph;
        backbone.set_unfreeze_blocks(cfg.unfreeze_backbone_blocks);

        let vjepa = if cfg.use_vjepa_v5 {
            let enc = VjepaBackbone::load(Path::new(&cfg.vjepa_dir), device, cfg.bf16)?;
            if cfg.vjepa_taps.is_empty() {
                cfg.vjepa_taps = vec![0, 1, 2];
            }
            cfg.vjepa_dim = enc.config.embed_dim * (cfg.vjepa_taps.len() as i64);
            cfg.use_hi_refine = true;
            Some(Arc::new(enc))
        } else {
            None
        };

        let mut head_map = BTreeMap::new();
        let insert_param = |map: &mut BTreeMap<String, Tensor>, name: String, t: Tensor| {
            insert_trainable_param(map, name, t, device);
        };
        let add_linear = |map: &mut BTreeMap<String, Tensor>, prefix: &str, in_f: i64, out_f: i64| {
            add_linear_param(map, prefix, in_f, out_f, device);
        };
        let add_norm = |map: &mut BTreeMap<String, Tensor>, prefix: &str, d: i64| {
            add_norm_param(map, prefix, d, device);
        };
        let add_conv2d = |map: &mut BTreeMap<String, Tensor>,
                          prefix: &str,
                          in_c: i64,
                          out_c: i64,
                          k: i64,
                          bias: bool,
                          zero_init: bool| {
            add_conv2d_grouped_param(map, prefix, in_c, out_c, k, 1, bias, zero_init, device);
        };
        let add_res_conv = |map: &mut BTreeMap<String, Tensor>, prefix: &str, in_c: i64, out_c: i64| {
            add_conv2d(map, &format!("{prefix}.conv1"), in_c, out_c, 3, false, false);
            add_norm(map, &format!("{prefix}.gn1"), out_c);
            add_conv2d(map, &format!("{prefix}.conv2"), out_c, out_c, 3, false, false);
            add_norm(map, &format!("{prefix}.gn2"), out_c);
            if in_c != out_c {
                add_conv2d(map, &format!("{prefix}.skip"), in_c, out_c, 1, false, false);
            }
        };

        let d = cfg.hidden_dim;
        let mlp_hidden = (d as f64 * cfg.mlp_ratio) as i64;
        let canon_in_dim = 3 * (1 + 2 * cfg.fourier_freqs) + 1 + 1 + 6;
        tch::no_grad(|| {
            add_linear(&mut head_map, "canon_geo_mlp.0", canon_in_dim, d);
            add_norm(&mut head_map, "canon_geo_mlp.1", d);
            add_linear(&mut head_map, "canon_geo_mlp.3", d, d);

            add_linear(&mut head_map, "query_ray_mlp.0", 6, d);
            add_norm(&mut head_map, "query_ray_mlp.1", d);
            add_linear(&mut head_map, "query_ray_mlp.3", d, d);

            insert_param(
                &mut head_map,
                "canon_type_embed".into(),
                Tensor::randn([1, 1, d], (Kind::Float, device)) * 0.02,
            );
            insert_param(
                &mut head_map,
                "query_type_embed".into(),
                Tensor::randn([1, 1, d], (Kind::Float, device)) * 0.02,
            );
            if cfg.use_vjepa_adapter {
                add_norm(&mut head_map, "vjepa_adapter.norm", cfg.vjepa_dim);
                add_linear(&mut head_map, "vjepa_adapter.proj.0", cfg.vjepa_dim, d);
                add_linear(&mut head_map, "vjepa_adapter.proj.2", d, d);
                insert_param(
                    &mut head_map,
                    "vjepa_adapter.gate".into(),
                    Tensor::zeros([d], (Kind::Float, device)),
                );
            }

            for blk_i in 0..cfg.num_transformer_layers {
                let p = format!("view_blocks.{blk_i}");
                add_norm(&mut head_map, &format!("{p}.norm1"), d);
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    add_linear(&mut head_map, &format!("{p}.self_attn.{proj}"), d, d);
                }
                insert_param(
                    &mut head_map,
                    format!("{p}.ls1"),
                    Tensor::full([d], 0.1, (Kind::Float, device)),
                );
                add_norm(&mut head_map, &format!("{p}.norm2_q"), d);
                add_norm(&mut head_map, &format!("{p}.norm2_kv"), d);
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    add_linear(&mut head_map, &format!("{p}.cross_attn.{proj}"), d, d);
                }
                insert_param(
                    &mut head_map,
                    format!("{p}.ls2"),
                    Tensor::full([d], 0.1, (Kind::Float, device)),
                );
                add_norm(&mut head_map, &format!("{p}.norm3"), d);
                add_linear(&mut head_map, &format!("{p}.mlp.0"), d, mlp_hidden);
                add_linear(&mut head_map, &format!("{p}.mlp.2"), mlp_hidden, d);
                insert_param(
                    &mut head_map,
                    format!("{p}.ls3"),
                    Tensor::full([d], 0.1, (Kind::Float, device)),
                );
            }
            add_norm(&mut head_map, "post_norm", d);
            add_linear(&mut head_map, "corr_q", d, 128);
            add_linear(&mut head_map, "corr_k", d, 128);
            insert_param(
                &mut head_map,
                "corr_log_temp".into(),
                Tensor::full([], (0.1f64).ln(), (Kind::Float, device)),
            );
            for i in 0..cfg.tap_layers.len() {
                add_conv2d(&mut head_map, &format!("tap_projs.{i}"), d, 128, 1, true, false);
            }
            add_conv2d(&mut head_map, "fused_proj", d, 256, 1, true, false);
            add_res_conv(&mut head_map, "fuse_24", 256 + 128 * 2, 256);
            add_res_conv(&mut head_map, "up_48", 256 + 128, 160);
            add_res_conv(&mut head_map, "up_96", 160 + 128 + 3, 96);
            add_conv2d(&mut head_map, "out_head.0", 96, 64, 3, true, false);
            add_conv2d(&mut head_map, "out_head.2", 64, 7, 1, true, true);
        });
        init_v5_missing_params(&mut head_map, &cfg, cfg.vjepa_gate_init, device);

        let freq_cache = Tensor::pow_scalar(
            2.0f64,
            &Tensor::arange(cfg.fourier_freqs, (Kind::Float, device)),
        ) * PI;
        let joint_prior = if cfg.use_joint_prior {
            Some(RigAgnosticJointPrior::new(
                JointPriorConfig {
                    hidden_dim: cfg.hidden_dim,
                    num_heads: cfg.num_heads,
                    ..JointPriorConfig::default()
                },
                cfg.bf16,
                device,
            ))
        } else {
            None
        };

        Ok(Self {
            cfg,
            backbone,
            vjepa,
            head: Weights::new(head_map),
            joint_prior,
            device,
            freq_cache,
        })
    }

    /// Load full `NocsPoseNet` directly from a `.safetensors` checkpoint (auto-detecting all modules).
    pub fn from_safetensors(
        checkpoint: &Path,
        mut cfg: NocsModelConfig,
        device: Device,
    ) -> Result<Self, String> {
        let all = ckpt_io::read_safetensors(checkpoint)?;
        let bb_cfg: BackboneConfig = if let Some(ref dir) = cfg.backbone_dir {
            serde_json::from_slice(
                &std::fs::read(Path::new(dir).join("config.json"))
                    .map_err(|e| format!("read backbone config: {e}"))?,
            )
            .map_err(|e| format!("parse backbone config: {e}"))?
        } else {
            BackboneConfig::dinov3_vits16()
        };

        let mut bb_map = BTreeMap::new();
        let mut head_map = BTreeMap::new();
        let mut jp_map = BTreeMap::new();
        for (name, tensor) in all {
            let t = tensor.to_kind(Kind::Float).to_device(device).contiguous();
            if let Some(sub) = name.strip_prefix("backbone.") {
                bb_map.insert(sub.to_owned(), t);
            } else if let Some(sub) = name.strip_prefix("joint_prior.") {
                let _ = t.set_requires_grad(true);
                jp_map.insert(sub.to_owned(), t);
            } else {
                let _ = t.set_requires_grad(true);
                head_map.insert(name, t);
            }
        }
        let mut backbone = DinoBackbone::new(Weights::new(bb_map), bb_cfg, cfg.bf16)?;
        backbone.fused_rope = cfg.fused_kernels;
        backbone.fast_frozen_attention = cfg.fused_kernels;
        backbone.fast_trainable_attention = cfg.fused_kernels;
        backbone.fused_model_kernels = cfg.fused_kernels;
        backbone.use_cuda_graph = cfg.use_cuda_graph;
        backbone.set_unfreeze_blocks(cfg.unfreeze_backbone_blocks);

        // Auto-detect v5 architecture components from checkpoint keys
        if let Some(w_pre) = head_map.get("vjepa_pre.norm.weight") {
            let vj_dim = w_pre.size()[0];
            cfg.use_vjepa_v5 = true;
            cfg.vjepa_dim = vj_dim;
            cfg.vjepa_taps = match vj_dim {
                2304 => vec![0, 1, 2],
                1536 => vec![1, 2],
                3072 => vec![0, 1, 2, 3],
                768 => vec![3],
                _ => cfg.vjepa_taps.clone(),
            };
        }
        if head_map.contains_key("hi_refine.conv2.weight") {
            cfg.use_hi_refine = true;
        }
        if head_map.contains_key("temporal_blocks.gate") {
            cfg.use_temporal = true;
            let mut n_tl = 0usize;
            while head_map.contains_key(&format!("temporal_blocks.layers.{n_tl}.qkv.weight")) {
                n_tl += 1;
            }
            if n_tl > 0 {
                cfg.num_temporal_layers = n_tl;
            }
        }

        let vjepa = if cfg.use_vjepa_v5 {
            let enc = VjepaBackbone::load(Path::new(&cfg.vjepa_dir), device, cfg.bf16)?;
            if cfg.vjepa_taps.is_empty() {
                cfg.vjepa_taps = vec![0, 1, 2];
            }
            cfg.vjepa_dim = enc.config.embed_dim * (cfg.vjepa_taps.len() as i64);
            Some(Arc::new(enc))
        } else {
            None
        };
        // Warm-starting a non-v5 checkpoint into v5/temporal uses gate_init = 0.0 (exact identity!)
        init_v5_missing_params(&mut head_map, &cfg, 0.0, device);

        let freq_cache = Tensor::pow_scalar(
            2.0f64,
            &Tensor::arange(cfg.fourier_freqs, (Kind::Float, device)),
        ) * PI;
        let joint_prior = if !jp_map.is_empty() {
            cfg.use_joint_prior = true;
            Some(RigAgnosticJointPrior::from_weights(jp_map, cfg.bf16, device)?)
        } else if cfg.use_joint_prior {
            Some(RigAgnosticJointPrior::new(
                JointPriorConfig {
                    hidden_dim: cfg.hidden_dim,
                    num_heads: cfg.num_heads,
                    ..JointPriorConfig::default()
                },
                cfg.bf16,
                device,
            ))
        } else {
            None
        };

        Ok(Self {
            cfg,
            backbone,
            vjepa,
            head: Weights::new(head_map),
            joint_prior,
            device,
            freq_cache,
        })
    }

    /// Clone all weights as a detached eval EMA copy sharing no trainable storage (shares frozen V-JEPA via Arc).
    pub fn clone_detached_for_ema(&self) -> Result<Self, String> {
        self.clone_detached()
    }

    /// Clone all weights as a detached eval EMA copy sharing no trainable storage (shares frozen V-JEPA via Arc).
    pub fn clone_detached(&self) -> Result<Self, String> {
        let bb_cfg = self.backbone.config.clone();
        let mut bb_map = BTreeMap::new();
        let mut head_map = BTreeMap::new();
        tch::no_grad(|| {
            for (k, v) in &self.backbone.weights.0 {
                let c = v.detach().copy();
                let _ = c.set_requires_grad(false);
                bb_map.insert(k.clone(), c);
            }
            for (k, v) in &self.head.0 {
                let c = v.detach().copy();
                let _ = c.set_requires_grad(false);
                head_map.insert(k.clone(), c);
            }
        });
        let mut backbone = DinoBackbone::new(Weights::new(bb_map), bb_cfg, self.cfg.bf16)?;
        backbone.fused_rope = self.cfg.fused_kernels;
        backbone.fast_frozen_attention = self.cfg.fused_kernels;
        backbone.fast_trainable_attention = self.cfg.fused_kernels;
        backbone.fused_model_kernels = self.cfg.fused_kernels;
        backbone.use_cuda_graph = false; // eval runs variable shapes
        backbone.set_unfreeze_blocks(0);

        Ok(Self {
            cfg: self.cfg.clone(),
            backbone,
            vjepa: self.vjepa.as_ref().map(Arc::clone),
            head: Weights::new(head_map),
            joint_prior: self.joint_prior.as_ref().map(RigAgnosticJointPrior::clone_detached),
            device: self.device,
            freq_cache: self.freq_cache.copy(),
        })
    }

    /// Collect all parameters in deterministic sorted key order (exact Python `state_dict` names).
    pub fn state_dict(&self) -> BTreeMap<String, Tensor> {
        let mut out = BTreeMap::new();
        for (k, v) in &self.backbone.weights.0 {
            out.insert(format!("backbone.{k}"), v.shallow_clone());
        }
        for (k, v) in &self.head.0 {
            out.insert(k.clone(), v.shallow_clone());
        }
        if let Some(jp) = &self.joint_prior {
            for (k, v) in &jp.weights.0 {
                out.insert(format!("joint_prior.{k}"), v.shallow_clone());
            }
        }
        out
    }

    pub fn eval(&mut self) {
        self.backbone.use_cuda_graph = false;
    }

    pub fn train(&mut self) {
        self.backbone.use_cuda_graph = self.cfg.use_cuda_graph;
    }

    pub fn set_unfreeze_blocks(&mut self, unfreeze_blocks: usize) {
        self.cfg.unfreeze_backbone_blocks = unfreeze_blocks;
        self.backbone.set_unfreeze_blocks(unfreeze_blocks);
    }

    pub fn invalidate_caches(&self) {
        self.backbone.reset_runtime_caches();
        self.head.invalidate_caches();
        if let Some(jp) = &self.joint_prior {
            jp.invalidate_caches();
        }
    }

    pub fn set_resolution(&mut self, img_size: i64, out_size: i64) {
        self.cfg.img_size = img_size;
        self.cfg.out_size = out_size;
        self.invalidate_caches();
    }

    /// Copy parameters in-place from a loaded safetensors map (optionally prefixed, e.g. `"model."` or `"ema."`).
    pub fn load_state_dict_from_map(
        &mut self,
        map: &BTreeMap<String, Tensor>,
        prefix: &str,
    ) -> Result<(), String> {
        tch::no_grad(|| -> Result<(), String> {
            for (k, dst) in self.backbone.weights.0.iter_mut() {
                let full_k = format!("{prefix}backbone.{k}");
                let src = map
                    .get(&full_k)
                    .ok_or_else(|| format!("missing checkpoint parameter: {full_k}"))?;
                dst.f_copy_(&src.to_kind(dst.kind()).to_device(dst.device()))
                    .map_err(|e| format!("copy {full_k}: {e}"))?;
            }
            for (k, dst) in self.head.0.iter_mut() {
                let full_k = format!("{prefix}{k}");
                let src = map
                    .get(&full_k)
                    .ok_or_else(|| format!("missing checkpoint parameter: {full_k}"))?;
                dst.f_copy_(&src.to_kind(dst.kind()).to_device(dst.device()))
                    .map_err(|e| format!("copy {full_k}: {e}"))?;
            }
            if let Some(jp) = &mut self.joint_prior {
                for (k, dst) in jp.weights.0.iter_mut() {
                    let full_k = format!("{prefix}joint_prior.{k}");
                    let src = map
                        .get(&full_k)
                        .ok_or_else(|| format!("missing checkpoint parameter: {full_k}"))?;
                    dst.f_copy_(&src.to_kind(dst.kind()).to_device(dst.device()))
                        .map_err(|e| format!("copy {full_k}: {e}"))?;
                }
            }
            Ok(())
        })?;
        self.invalidate_caches();
        Ok(())
    }

    pub fn save_safetensors(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create dir: {e}"))?;
        }
        let map = self.state_dict();
        let tmp = path.with_extension("safetensors.tmp");
        ckpt_io::write_safetensors(&tmp, &map)?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename safetensors: {e}"))
    }

    pub fn all_params(&self) -> Vec<Tensor> {
        let jp_len = self.joint_prior.as_ref().map_or(0, |jp| jp.weights.0.len());
        let mut out =
            Vec::with_capacity(self.backbone.weights.0.len() + self.head.0.len() + jp_len);
        for v in self.backbone.weights.0.values() {
            out.push(v.shallow_clone());
        }
        for v in self.head.0.values() {
            out.push(v.shallow_clone());
        }
        if let Some(jp) = &self.joint_prior {
            for v in jp.weights.0.values() {
                out.push(v.shallow_clone());
            }
        }
        out
    }

    pub fn trainable_params(&self) -> Vec<(String, Tensor)> {
        self.state_dict()
            .into_iter()
            .filter(|(_, t)| t.requires_grad())
            .collect()
    }

    pub fn param_counts(&self) -> (usize, usize) {
        let mut total = 0usize;
        let mut trainable = 0usize;
        for (_, t) in self.state_dict() {
            let n = t.numel();
            total += n;
            if t.requires_grad() {
                trainable += n;
            }
        }
        (total, trainable)
    }

    /// Collect all parameters in deterministic order for fast vectorized EMA updates.
    pub fn all_param_tensors_mut(&mut self) -> Vec<Tensor> {
        let jp_len = self.joint_prior.as_ref().map_or(0, |jp| jp.weights.0.len());
        let mut out =
            Vec::with_capacity(self.backbone.weights.0.len() + self.head.0.len() + jp_len);
        for v in self.backbone.weights.0.values() {
            out.push(v.shallow_clone());
        }
        for v in self.head.0.values() {
            out.push(v.shallow_clone());
        }
        if let Some(jp) = &self.joint_prior {
            for v in jp.weights.0.values() {
                out.push(v.shallow_clone());
            }
        }
        out
    }

    pub fn parameter_groups(&self, weight_decay: f64) -> Vec<ParamGroupSpec> {
        let mut out = Vec::new();
        for (name, tensor) in self.state_dict() {
            if !tensor.requires_grad() {
                continue;
            }
            let no_decay = tensor.dim() <= 1
                || name.ends_with(".bias")
                || name.contains("norm")
                || name.contains("embed")
                || name.contains("ls");
            let wd = if no_decay { 0.0 } else { weight_decay };
            let lr_scale = if let Some(rest) = name.strip_prefix("backbone.") {
                if rest.starts_with("norm.") {
                    0.35
                } else if let Some(lrest) = rest.strip_prefix("layer.") {
                    let idx = lrest
                        .split('.')
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0);
                    if idx >= 6 { 0.35 } else { 0.15 }
                } else {
                    0.15
                }
            } else {
                1.0
            };
            out.push(ParamGroupSpec {
                name,
                tensor,
                lr_scale,
                weight_decay: wd,
            });
        }
        out
    }

    fn fourier_3d(&self, x: &Tensor) -> Tensor {
        let f = if self.freq_cache.kind() == x.kind() {
            self.freq_cache.shallow_clone()
        } else {
            self.freq_cache.to_kind(x.kind())
        };
        let angles = x.unsqueeze(-1) * f;
        let mut flat = x.size();
        let last = flat.len() - 1;
        flat[last] = 3 * self.cfg.fourier_freqs;
        Tensor::cat(&[x, &angles.sin().reshape(&flat), &angles.cos().reshape(&flat)], -1)
    }

    fn cast(&self, t: &Tensor) -> Tensor {
        if self.cfg.bf16 && t.kind() != Kind::BFloat16 {
            t.to_kind(Kind::BFloat16)
        } else if !self.cfg.bf16 && t.kind() != Kind::Float {
            t.to_kind(Kind::Float)
        } else {
            t.shallow_clone()
        }
    }

    fn layer_norm(&self, x: &Tensor, name: &str) -> Tensor {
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

    fn bilinear2d(&self, x: &Tensor, size: i64) -> Result<Tensor, String> {
        if self.cfg.fused_kernels && x.device().is_cuda() {
            kernels::nocs_bilinear2d(x, size, size)
        } else {
            Ok(x.upsample_bilinear2d([size, size], false, None, None))
        }
    }

    fn conv2d(&self, x: &Tensor, name: &str, padding: i64) -> Tensor {
        self.conv2d_grouped(x, name, padding, 1)
    }

    fn conv2d_grouped(&self, x: &Tensor, name: &str, padding: i64, groups: i64) -> Tensor {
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

    /// Return `(mean |tanh(vjepa_pre.gate)|, mean |tanh(vjepa_post.gate)|)` when v5 fusion is active.
    pub fn vjepa_gate_stats(&self) -> Option<(f64, f64)> {
        let g_pre = self.head.0.get("vjepa_pre.gate")?;
        let g_post = self.head.0.get("vjepa_post.gate")?;
        let (p1, p2) = tch::no_grad(|| {
            (
                g_pre.detach().to_kind(Kind::Float).tanh().abs().mean(Kind::Float).double_value(&[]),
                g_post.detach().to_kind(Kind::Float).tanh().abs().mean(Kind::Float).double_value(&[]),
            )
        });
        Some((p1, p2))
    }

    fn apply_1d_rope(x: &Tensor) -> Tensor {
        apply_1d_rope(x)
    }

    fn apply_vjepa_pre_delta(&self, vj_flat: &Tensor) -> Tensor {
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

    fn apply_vjepa_post(&self, q_tokens: &Tensor, vj_q: &Tensor, b: i64, cq: i64, g: i64) -> Tensor {
        let d = self.cfg.hidden_dim;
        let n_tok = g * g;
        let vn = self.layer_norm(vj_q, "vjepa_post.norm_vj");
        let qn = self.layer_norm(q_tokens, "vjepa_post.norm_q");
        let h = self
            .head
            .linear(&Tensor::cat(&[&vn, &qn], -1), "vjepa_post.fc1", self.cfg.bf16)
            .gelu("none");
        let h2d = self.conv2d_grouped(
            &h.reshape([b * cq, g, g, d]).permute([0, 3, 1, 2]).contiguous(),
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

    fn apply_temporal_blocks(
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
        let n_layers = self.cfg.num_temporal_layers;
        for li in 0..n_layers {
            let lp = format!("temporal_blocks.layers.{li}");
            let ht = self
                .layer_norm(&h, &format!("{lp}.norm_t"))
                .permute([1, 2, 0, 3])
                .contiguous()
                .reshape([cq * n_tok, t, d]);
            let qkv = self.head.linear(&ht, &format!("{lp}.qkv"), self.cfg.bf16);
            let qkv_u = qkv.reshape([cq * n_tok, t, 3, nh, hd]).permute([2, 0, 3, 1, 4]);
            let q = Self::apply_1d_rope(&qkv_u.select(0, 0));
            let k = Self::apply_1d_rope(&qkv_u.select(0, 1));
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
            let attn_flat = attn.transpose(1, 2).contiguous().reshape([cq * n_tok, t, d]);
            let attn_out = self
                .head
                .linear(&attn_flat, &format!("{lp}.proj"), self.cfg.bf16)
                .reshape([cq, n_tok, t, d])
                .permute([2, 0, 1, 3]);
            h = h + attn_out;

            let hs = self.layer_norm(&h, &format!("{lp}.norm_s"));
            let hs_2d = self.conv2d_grouped(
                &hs.reshape([t * cq, g, g, d]).permute([0, 3, 1, 2]).contiguous(),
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

    fn group_norm_gelu(&self, x: &Tensor, skip: Option<&Tensor>, name: &str) -> Result<Tensor, String> {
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

    fn res_conv_block(&self, x: &Tensor, name: &str) -> Result<Tensor, String> {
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

    fn mha_self(&self, x: &Tensor, prefix: &str) -> Result<Tensor, String> {
        let s = x.size();
        let (b, n, c) = (s[0], s[1], s[2]);
        let nh = self.cfg.num_heads;
        let hd = c / nh;
        let scale = 1.0 / (hd as f64).sqrt();

        // Fused single QKV GEMM [B, N, 3*C] preserving separate parameter gradients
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
                Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, false, Some(scale), false)
            }
        } else {
            let chunks = qkv.chunk(3, -1);
            let q = chunks[0].reshape([b, n, nh, hd]).transpose(1, 2);
            let k = chunks[1].reshape([b, n, nh, hd]).transpose(1, 2);
            let v = chunks[2].reshape([b, n, nh, hd]).transpose(1, 2);
            Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, false, Some(scale), false)
        };
        let flat = attn.transpose(1, 2).contiguous().reshape([b, n, c]);
        Ok(self.head.linear(&flat, &format!("{prefix}.o_proj"), self.cfg.bf16))
    }

    /// Shared-canonical Cross-Attention: `kv_in_a` has shape `[A, Nk, D]` (computed once per asset
    /// instead of `B = A*P` times -> `P x` less norm2_kv & k/v GEMM work, 100% mathematically exact!).
    fn mha_cross_shared(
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
        // Fused KV GEMM on unique assets [A, Nk, 2*C]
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
            Tensor::scaled_dot_product_attention::<Tensor>(&q, &k, &v, None, 0.0, false, Some(scale), false)
        };
        let flat = attn.transpose(1, 2).contiguous().reshape([b, nq, c]);
        Ok(self.head.linear(&flat, &format!("{prefix}.o_proj"), self.cfg.bf16))
    }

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
        query_rgb: &Tensor,           // [B, Cq, 3, H, W]
        canon_rgb: &Tensor,           // [A, Cc, 3, H, W]
        canon_nocs: &Tensor,          // [A, Cc, 3, G, G]
        canon_z_rel: &Tensor,         // [A, Cc, 1, G, G]
        canon_mask: &Tensor,          // [A, Cc, 1, G, G]
        query_plucker: &Tensor,       // [B, Cq, 6, G, G]
        canon_plucker: &Tensor,       // [A, Cc, 6, G, G]
        poses_per_asset: i64,
        vjepa_tokens: Option<&Tensor>, // Optional frozen V-JEPA 2.1 [B, Cq*G*G, D_v]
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

    /// Unified v3/v4/v5 forward pass supporting:
    /// - Frozen V-JEPA 2.1 early-exit `[b2, b5, b8]` (`2304`-dim) on BOTH canonical (`T=1`) & query
    /// - Zero-cost dual-modality static training (`vjepa_video_tubelet=true` -> duplicated `T=2`
    ///   tubelet activating `video_mod_embed` with identical `T_tok=1` attention FLOPs!)
    /// - Optional precomputed spatiotemporal video `vjepa_q_tokens` (`[B, Cq, G, G, D_v]` or `[B, Cq*N, D_v]`)
    /// - Optional `temporal_clip=true` enabling 1D-RoPE `temporal_blocks` across `B=T` ordered frames
    /// - High-res post-`up_96` occlusion-safe `hi_refine` residual head.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_v5(
        &self,
        query_rgb: &Tensor,              // [B, Cq, 3, H, W]
        canon_rgb: &Tensor,              // [A, Cc, 3, H, W]
        canon_nocs: &Tensor,             // [A, Cc, 3, G, G]
        canon_z_rel: &Tensor,            // [A, Cc, 1, G, G]
        canon_mask: &Tensor,             // [A, Cc, 1, G, G]
        query_plucker: &Tensor,          // [B, Cq, 6, G, G]
        canon_plucker: &Tensor,          // [A, Cc, 6, G, G]
        poses_per_asset: i64,
        vjepa_q_tokens: Option<&Tensor>, // Optional precomputed query V-JEPA tokens
        vjepa_c_tokens: Option<&Tensor>, // Optional precomputed canonical V-JEPA tokens
        vjepa_video_tubelet: bool,       // Encode static query RGB as T=2 tubelet (`video_mod_embed`)
        temporal_clip: bool,             // True only when dim 0 is an ordered video sequence [T]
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
    pub fn forward_v5_full(
        &self,
        query_rgb: &Tensor,              // [B, Cq, 3, H, W]
        canon_rgb: &Tensor,              // [A, Cc, 3, H, W]
        canon_nocs: &Tensor,             // [A, Cc, 3, G, G]
        canon_z_rel: &Tensor,            // [A, Cc, 1, G, G]
        canon_mask: &Tensor,             // [A, Cc, 1, G, G]
        query_plucker: &Tensor,          // [B, Cq, 6, G, G]
        canon_plucker: &Tensor,          // [A, Cc, 6, G, G]
        poses_per_asset: i64,
        vjepa_q_tokens: Option<&Tensor>, // Optional precomputed query V-JEPA tokens
        vjepa_c_tokens: Option<&Tensor>, // Optional precomputed canonical V-JEPA tokens
        vjepa_video_tubelet: bool,       // Encode static query RGB as T=2 tubelet (`video_mod_embed`)
        temporal_clip: bool,             // True only when dim 0 is an ordered video sequence [T]
        return_tokens: bool,             // Return post-ViewBlocks/V-JEPA/temporal query tokens for P3 prior
    ) -> Result<NocsOutput, String> {
        let qs = query_rgb.size();
        let cs = canon_rgb.size();
        let (b, cq, h, w) = (qs[0], qs[1], qs[3], qs[4]);
        let (a, cc) = (cs[0], cs[1]);
        let g = h / 16;
        let n_tok = g * g;
        let d = self.cfg.hidden_dim;
        let out_sz = self.cfg.out_size;

        let q_rgb_flat = query_rgb.reshape([b * cq, 3, h, w]);
        let c_rgb_flat = canon_rgb.reshape([a * cc, 3, h, w]);
        let all_rgb = Tensor::cat(&[&q_rgb_flat, &c_rgb_flat], 0);
        let freeze_below = 12usize.saturating_sub(self.cfg.unfreeze_backbone_blocks);
        let taps_all = self
            .backbone
            .forward_taps(&all_rgb, freeze_below, &self.cfg.tap_layers)?;

        let q_taps: Vec<Tensor> = taps_all
            .iter()
            .map(|t| t.narrow(0, 0, b * cq))
            .collect();
        let c_last = taps_all[3].narrow(0, b * cq, a * cc);

        // Frozen V-JEPA 2.1 early-exit [b2, b5, b8] dual-backbone features (no_grad)
        let mut vj_q_owned: Option<Tensor> = None;
        let mut vj_c_owned: Option<Tensor> = None;
        if self.cfg.use_vjepa_v5 {
            let vj_dim = self.cfg.vjepa_dim;
            let taps = &self.cfg.vjepa_taps;
            if vjepa_q_tokens.is_none() && vjepa_c_tokens.is_none() && !vjepa_video_tubelet {
                let enc = self
                    .vjepa
                    .as_ref()
                    .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
                let vj_all = enc.forward_taps_concat(&all_rgb, taps)?; // [B*Cq + A*Cc, 1, G, G, D_v]
                vj_q_owned = Some(vj_all.narrow(0, 0, b * cq).reshape([b, cq * n_tok, vj_dim]));
                vj_c_owned = Some(vj_all.narrow(0, b * cq, a * cc).reshape([a, cc * n_tok, vj_dim]));
            } else {
                if let Some(vq) = vjepa_q_tokens {
                    vj_q_owned = Some(vq.reshape([b, cq * n_tok, vj_dim]));
                } else {
                    let enc = self
                        .vjepa
                        .as_ref()
                        .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
                    let vq_raw = if vjepa_video_tubelet {
                        // Zero extra attention FLOPs: [N, 3, T=2, H, W] -> tubelet=2 -> T_tok=1!
                        let q_t2 = q_rgb_flat.unsqueeze(2).expand([b * cq, 3, 2, h, w], false);
                        enc.forward_taps_concat(&q_t2, taps)?
                    } else {
                        enc.forward_taps_concat(&q_rgb_flat, taps)?
                    };
                    vj_q_owned = Some(vq_raw.reshape([b, cq * n_tok, vj_dim]));
                }
                if let Some(vc) = vjepa_c_tokens {
                    vj_c_owned = Some(vc.reshape([a, cc * n_tok, vj_dim]));
                } else {
                    let enc = self
                        .vjepa
                        .as_ref()
                        .ok_or("use_vjepa_v5=true requires loaded VjepaBackbone")?;
                    let vc_raw = enc.forward_taps_concat(&c_rgb_flat, taps)?; // canonical always T=1
                    vj_c_owned = Some(vc_raw.reshape([a, cc * n_tok, vj_dim]));
                }
            }
        }

        // Canonical geometry tagging (computed once per unique asset A, then broadcast to B = A*P)
        let c_nocs_tok = canon_nocs.permute([0, 1, 3, 4, 2]).reshape([a * cc, n_tok, 3]);
        let c_z_tok = canon_z_rel.permute([0, 1, 3, 4, 2]).reshape([a * cc, n_tok, 1]);
        let c_m_tok = canon_mask.permute([0, 1, 3, 4, 2]).reshape([a * cc, n_tok, 1]);
        let c_plk_tok = canon_plucker.permute([0, 1, 3, 4, 2]).reshape([a * cc, n_tok, 6]);
        let c_geo = Tensor::cat(
            &[&self.fourier_3d(&c_nocs_tok), &c_z_tok, &c_m_tok, &c_plk_tok],
            -1,
        );
        let c_geo_h = self.head.linear(&c_geo, "canon_geo_mlp.0", self.cfg.bf16);
        let c_geo_h = self.layer_norm(&c_geo_h, "canon_geo_mlp.1").gelu("none");
        let c_geo_h = self.head.linear(&c_geo_h, "canon_geo_mlp.3", self.cfg.bf16);
        let c_type = self.cast(self.head.get("canon_type_embed"));
        // Keep canonical tokens un-expanded at [A, Cc*N, D] for P x faster CrossAttn & corr_k!
        let mut c_tokens_a = (self.cast(&c_last) + c_geo_h + c_type).reshape([a, cc * n_tok, d]);
        if let (Some(vc), true) = (vj_c_owned.as_ref(), self.head.0.contains_key("vjepa_pre.gate")) {
            c_tokens_a = c_tokens_a + self.apply_vjepa_pre_delta(vc);
        }
        let c_nocs_a = c_nocs_tok.reshape([a, cc * n_tok, 3]);
        let c_fg_a = canon_mask.reshape([a, cc * n_tok]).gt(0.5);

        // Query Plücker ray conditioning
        let q_plk_tok = query_plucker.permute([0, 1, 3, 4, 2]).reshape([b * cq, n_tok, 6]);
        let q_ray_h = self.head.linear(&q_plk_tok, "query_ray_mlp.0", self.cfg.bf16);
        let q_ray_h = self.layer_norm(&q_ray_h, "query_ray_mlp.1").gelu("none");
        let q_ray_h = self.head.linear(&q_ray_h, "query_ray_mlp.3", self.cfg.bf16);
        let fused_ln = self.cfg.fused_kernels && self.device.is_cuda();
        let mut q_tokens = if fused_ln && self.cfg.bf16 {
            // `layerscale_add_layernorm_bf16_out` requires FP32 `hidden` residual stream
            // and BF16 `residual` branch outputs, producing `(h_new [FP32], norm_out [BF16])`.
            (q_taps[3].to_kind(Kind::Float)
                + q_ray_h.to_kind(Kind::Float)
                + self.head.get("query_type_embed"))
            .reshape([b, cq * n_tok, d])
        } else {
            let q_type = self.cast(self.head.get("query_type_embed"));
            (self.cast(&q_taps[3]) + q_ray_h + q_type).reshape([b, cq * n_tok, d])
        };

        // Symmetric v5 pre-view_blocks V-JEPA fusion on query tokens (or legacy vjepa_adapter)
        if let (Some(vq), true) = (vj_q_owned.as_ref(), self.head.0.contains_key("vjepa_pre.gate")) {
            let vj_delta = self.apply_vjepa_pre_delta(vq);
            if q_tokens.kind() == Kind::Float {
                q_tokens = q_tokens + vj_delta.to_kind(Kind::Float);
            } else {
                q_tokens = q_tokens + vj_delta;
            }
        } else if let (Some(vj_tok), true) =
            (vjepa_q_tokens, self.head.0.contains_key("vjepa_adapter.gate"))
        {
            let vj_flat = vj_tok.reshape([b, cq * n_tok, self.cfg.vjepa_dim]);
            let vj_n = self.layer_norm(&vj_flat, "vjepa_adapter.norm");
            let vj_h = self
                .head
                .linear(&vj_n, "vjepa_adapter.proj.0", self.cfg.bf16)
                .gelu("none");
            let vj_delta = self.head.linear(&vj_h, "vjepa_adapter.proj.2", self.cfg.bf16);
            let gate = self.head.get("vjepa_adapter.gate").tanh();
            if q_tokens.kind() == Kind::Float {
                q_tokens = q_tokens + gate * vj_delta.to_kind(Kind::Float);
            } else {
                q_tokens = q_tokens + self.cast(&gate) * vj_delta;
            }
        }

        // 6 Alternating Cross-View Self-Attention + Shared-Canonical Cross-Attention + FFN blocks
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
            let c_n2_a = self.layer_norm(&c_tokens_a, &format!("{p}.norm2_kv"));
            let ca = self.mha_cross_shared(&q_n2, &c_n2_a, poses_per_asset, &format!("{p}.cross_attn"))?;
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
        let mut q_tokens = match pre_norm1 {
            Some(n) => n,
            None => self.layer_norm(&q_tokens, "post_norm"),
        };

        // v5 Post-view_blocks context-aware V-JEPA fusion (before corr_q & DPT!)
        if let (Some(vq), true) = (vj_q_owned.as_ref(), self.head.0.contains_key("vjepa_post.gate")) {
            q_tokens = self.apply_vjepa_post(&q_tokens, vq, b, cq, g);
        }

        // Optional built-in 1D-RoPE temporal attention across ordered video frames (`temporal_clip=true`)
        if temporal_clip && b > 1 && self.head.0.contains_key("temporal_blocks.gate") {
            q_tokens = self.apply_temporal_blocks(&q_tokens, cq, g)?;
        }
        let saved_q_tokens = if return_tokens {
            Some(q_tokens.shallow_clone())
        } else {
            None
        };

        // Shared-canonical differentiable correspondence readout X_attn:
        // [A, P*Cq*N, 128] @ [A, 128, Cc*N] -> [A, P*Cq*N, Cc*N] @ [A, Cc*N, 3]
        let p_eff = poses_per_asset.max(1);
        let q_corr_raw = self
            .head
            .linear(&q_tokens, "corr_q", self.cfg.bf16)
            .to_kind(Kind::Float)
            .reshape([a, p_eff * cq * n_tok, 128]);
        let k_corr_raw = self
            .head
            .linear(&c_tokens_a, "corr_k", self.cfg.bf16)
            .to_kind(Kind::Float);
        let q_corr = &q_corr_raw / q_corr_raw.linalg_norm(2.0, [-1i64].as_slice(), true, None).clamp_min(1e-12);
        let k_corr = &k_corr_raw / k_corr_raw.linalg_norm(2.0, [-1i64].as_slice(), true, None).clamp_min(1e-12);
        let temp = self.head.get("corr_log_temp").exp().clamp(0.02, 1.0);
        let logits = q_corr.bmm(&k_corr.transpose(1, 2)) / temp;
        let has_any_fg = c_fg_a.any_dim(-1, true);
        let valid_k = Tensor::ones_like(&c_fg_a).where_self(&has_any_fg.logical_not(), &c_fg_a);
        let logits = logits.masked_fill(&valid_k.unsqueeze(1).logical_not(), -1e4);
        let attn_w = logits.softmax(-1, Kind::Float);
        let x_attn = attn_w.bmm(&c_nocs_a.to_kind(Kind::Float));
        let x_attn_grid = x_attn.reshape([b * cq, g, g, 3]).permute([0, 3, 1, 2]).contiguous();
        let x_attn_up = self.bilinear2d(&x_attn_grid, out_sz)?;

        // Multi-scale DPT/FPN decoding (direct 1x1 Linear + fused bilinear2d + fused GroupNorm+GELU!)
        let proj_1x1 = |tokens: &Tensor, name: &str| -> Tensor {
            let w = self.head.get(&format!("{name}.weight")).squeeze_dim(-1).squeeze_dim(-1);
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
            y.reshape([b * cq, g, g, out_ch]).permute([0, 3, 1, 2]).contiguous()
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
            let hr_delta = self.conv2d(&hr_h, "hi_refine.conv2", 0).to_kind(Kind::Float);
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
}

/// Apply 1D rotary positional embedding along sequence axis `T` of `[B, H, T, D]`.
pub fn apply_1d_rope(x: &Tensor) -> Tensor {
    let s = x.size();
    let (b, h, t, d) = (s[0], s[1], s[2], s[3]);
    let half = d / 2;
    let opts = (Kind::Float, x.device());
    let pos = Tensor::arange(t, opts);
    let omega = Tensor::arange(half, opts) / (half as f64);
    let inv_freq = Tensor::pow_scalar(10000.0f64, &-omega);
    let freq = pos.unsqueeze(-1) * inv_freq.unsqueeze(0);
    let cos = freq
        .cos()
        .repeat_interleave_self_int(2, -1, None)
        .to_kind(x.kind())
        .unsqueeze(0)
        .unsqueeze(0);
    let sin = freq
        .sin()
        .repeat_interleave_self_int(2, -1, None)
        .to_kind(x.kind())
        .unsqueeze(0)
        .unsqueeze(0);
    let pairs = x.reshape([b, h, t, half, 2]);
    let y1 = pairs.select(-1, 0);
    let y2 = pairs.select(-1, 1);
    let rot90 = Tensor::stack(&[-&y2, y1], -1).reshape([b, h, t, d]);
    x * cos + rot90 * sin
}
