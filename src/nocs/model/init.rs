//! `NocsPoseNet` construction, safetensors checkpoint I/O, EMA cloning, and parameter groups.

use super::config::{NocsModelConfig, ParamGroupSpec};
use crate::{
    model::{
        backbone::{BackboneConfig, DinoBackbone},
        vjepa::VjepaBackbone,
        weights::Weights,
    },
    nocs::{
        io as ckpt_io,
        joint_prior::{JointPriorConfig, RigAgnosticJointPrior},
    },
};
use std::{collections::BTreeMap, f64::consts::PI, path::Path, sync::Arc};
use tch::{Device, Kind, Tensor};

pub struct NocsPoseNet {
    pub cfg: NocsModelConfig,
    pub backbone: DinoBackbone,
    /// Shared frozen V-JEPA 2.1 ViT-B/16 backbone (`Arc`-shared across raw & EMA, zero extra VRAM).
    pub vjepa: Option<Arc<VjepaBackbone>>,
    pub head: Weights,
    /// Optional P3/P4 `RigAgnosticJointPrior` (`joint_prior.*` in unified `.safetensors`).
    pub joint_prior: Option<RigAgnosticJointPrior>,
    pub device: Device,
    pub(super) freq_cache: Tensor,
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
            add_conv2d_grouped_param(
                head_map,
                "vjepa_post.dwconv",
                d,
                d,
                3,
                d,
                true,
                false,
                device,
            );
            add_linear_param(head_map, "vjepa_post.fc2", d, d, device);
            insert_trainable_param(
                head_map,
                "vjepa_post.gate".into(),
                Tensor::full([d], gate_init, (Kind::Float, device)),
                device,
            );
        }
        if (cfg.use_hi_refine || cfg.use_vjepa_v5)
            && !head_map.contains_key("hi_refine.conv2.weight")
        {
            add_conv2d_grouped_param(
                head_map,
                "hi_refine.tok_proj",
                d,
                64,
                1,
                1,
                true,
                false,
                device,
            );
            add_conv2d_grouped_param(
                head_map,
                "hi_refine.conv1",
                96 + 64,
                64,
                3,
                1,
                true,
                false,
                device,
            );
            add_conv2d_grouped_param(head_map, "hi_refine.conv2", 64, 7, 1, 1, true, true, device);
        }
        if cfg.use_temporal && !head_map.contains_key("temporal_blocks.gate") {
            for li in 0..cfg.num_temporal_layers {
                let lp = format!("temporal_blocks.layers.{li}");
                add_norm_param(head_map, &format!("{lp}.norm_t"), d, device);
                add_linear_param(head_map, &format!("{lp}.qkv"), d, d * 3, device);
                add_linear_param(head_map, &format!("{lp}.proj"), d, d, device);
                add_norm_param(head_map, &format!("{lp}.norm_s"), d, device);
                add_conv2d_grouped_param(
                    head_map,
                    &format!("{lp}.dwconv"),
                    d,
                    d,
                    3,
                    d,
                    true,
                    false,
                    device,
                );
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

fn configure_backbone(backbone: &mut DinoBackbone, cfg: &NocsModelConfig) {
    backbone.fused_rope = cfg.fused_kernels;
    backbone.fast_frozen_attention = cfg.fused_kernels;
    backbone.fast_trainable_attention = cfg.fused_kernels;
    backbone.fused_model_kernels = cfg.fused_kernels;
    backbone.use_cuda_graph = cfg.use_cuda_graph;
    backbone.set_unfreeze_blocks(cfg.unfreeze_backbone_blocks);
}

fn init_base_head_params(cfg: &NocsModelConfig, device: Device) -> BTreeMap<String, Tensor> {
    let mut head_map = BTreeMap::new();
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
        add_conv2d(
            map,
            &format!("{prefix}.conv1"),
            in_c,
            out_c,
            3,
            false,
            false,
        );
        add_norm_param(map, &format!("{prefix}.gn1"), out_c, device);
        add_conv2d(
            map,
            &format!("{prefix}.conv2"),
            out_c,
            out_c,
            3,
            false,
            false,
        );
        add_norm_param(map, &format!("{prefix}.gn2"), out_c, device);
        if in_c != out_c {
            add_conv2d(map, &format!("{prefix}.skip"), in_c, out_c, 1, false, false);
        }
    };

    let d = cfg.hidden_dim;
    let mlp_hidden = (d as f64 * cfg.mlp_ratio) as i64;
    let canon_in_dim = 3 * (1 + 2 * cfg.fourier_freqs) + 1 + 1 + 6;
    tch::no_grad(|| {
        add_linear_param(&mut head_map, "canon_geo_mlp.0", canon_in_dim, d, device);
        add_norm_param(&mut head_map, "canon_geo_mlp.1", d, device);
        add_linear_param(&mut head_map, "canon_geo_mlp.3", d, d, device);

        add_linear_param(&mut head_map, "query_ray_mlp.0", 6, d, device);
        add_norm_param(&mut head_map, "query_ray_mlp.1", d, device);
        add_linear_param(&mut head_map, "query_ray_mlp.3", d, d, device);

        insert_trainable_param(
            &mut head_map,
            "canon_type_embed".into(),
            Tensor::randn([1, 1, d], (Kind::Float, device)) * 0.02,
            device,
        );
        insert_trainable_param(
            &mut head_map,
            "query_type_embed".into(),
            Tensor::randn([1, 1, d], (Kind::Float, device)) * 0.02,
            device,
        );
        if cfg.use_vjepa_adapter {
            add_norm_param(&mut head_map, "vjepa_adapter.norm", cfg.vjepa_dim, device);
            add_linear_param(
                &mut head_map,
                "vjepa_adapter.proj.0",
                cfg.vjepa_dim,
                d,
                device,
            );
            add_linear_param(&mut head_map, "vjepa_adapter.proj.2", d, d, device);
            insert_trainable_param(
                &mut head_map,
                "vjepa_adapter.gate".into(),
                Tensor::zeros([d], (Kind::Float, device)),
                device,
            );
        }

        for blk_i in 0..cfg.num_transformer_layers {
            let p = format!("view_blocks.{blk_i}");
            add_norm_param(&mut head_map, &format!("{p}.norm1"), d, device);
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                add_linear_param(
                    &mut head_map,
                    &format!("{p}.self_attn.{proj}"),
                    d,
                    d,
                    device,
                );
            }
            insert_trainable_param(
                &mut head_map,
                format!("{p}.ls1"),
                Tensor::full([d], 0.1, (Kind::Float, device)),
                device,
            );
            add_norm_param(&mut head_map, &format!("{p}.norm2_q"), d, device);
            add_norm_param(&mut head_map, &format!("{p}.norm2_kv"), d, device);
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                add_linear_param(
                    &mut head_map,
                    &format!("{p}.cross_attn.{proj}"),
                    d,
                    d,
                    device,
                );
            }
            insert_trainable_param(
                &mut head_map,
                format!("{p}.ls2"),
                Tensor::full([d], 0.1, (Kind::Float, device)),
                device,
            );
            add_norm_param(&mut head_map, &format!("{p}.norm3"), d, device);
            add_linear_param(&mut head_map, &format!("{p}.mlp.0"), d, mlp_hidden, device);
            add_linear_param(&mut head_map, &format!("{p}.mlp.2"), mlp_hidden, d, device);
            insert_trainable_param(
                &mut head_map,
                format!("{p}.ls3"),
                Tensor::full([d], 0.1, (Kind::Float, device)),
                device,
            );
        }
        add_norm_param(&mut head_map, "post_norm", d, device);
        add_linear_param(&mut head_map, "corr_q", d, 128, device);
        add_linear_param(&mut head_map, "corr_k", d, 128, device);
        insert_trainable_param(
            &mut head_map,
            "corr_log_temp".into(),
            Tensor::full([], (0.1f64).ln(), (Kind::Float, device)),
            device,
        );
        for i in 0..cfg.tap_layers.len() {
            add_conv2d(
                &mut head_map,
                &format!("tap_projs.{i}"),
                d,
                128,
                1,
                true,
                false,
            );
        }
        add_conv2d(&mut head_map, "fused_proj", d, 256, 1, true, false);
        add_res_conv(&mut head_map, "fuse_24", 256 + 128 * 2, 256);
        add_res_conv(&mut head_map, "up_48", 256 + 128, 160);
        add_res_conv(&mut head_map, "up_96", 160 + 128 + 3, 96);
        add_conv2d(&mut head_map, "out_head.0", 96, 64, 3, true, false);
        add_conv2d(&mut head_map, "out_head.2", 64, 7, 1, true, true);
    });
    head_map
}

impl NocsPoseNet {
    /// Initialize a fresh `NocsPoseNet` from pretrained DINOv3 (and optional frozen V-JEPA 2.1).
    pub fn from_backbone(mut cfg: NocsModelConfig, device: Device) -> Result<Self, String> {
        let bb_dir = cfg
            .backbone_dir
            .as_deref()
            .ok_or("from_backbone requires backbone_dir to be set")?;
        let mut backbone = DinoBackbone::load(Path::new(bb_dir), device, cfg.bf16)?;
        configure_backbone(&mut backbone, &cfg);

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

        let mut head_map = init_base_head_params(&cfg, device);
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
        configure_backbone(&mut backbone, &cfg);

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
        init_v5_missing_params(&mut head_map, &cfg, 0.0, device);

        let freq_cache = Tensor::pow_scalar(
            2.0f64,
            &Tensor::arange(cfg.fourier_freqs, (Kind::Float, device)),
        ) * PI;
        let joint_prior = if !jp_map.is_empty() {
            cfg.use_joint_prior = true;
            Some(RigAgnosticJointPrior::from_weights(
                jp_map, cfg.bf16, device,
            )?)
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
        backbone.use_cuda_graph = false;
        backbone.set_unfreeze_blocks(0);

        Ok(Self {
            cfg: self.cfg.clone(),
            backbone,
            vjepa: self.vjepa.as_ref().map(Arc::clone),
            head: Weights::new(head_map),
            joint_prior: self
                .joint_prior
                .as_ref()
                .map(RigAgnosticJointPrior::clone_detached),
            device: self.device,
            freq_cache: self.freq_cache.copy(),
        })
    }

    /// Collect all parameters in deterministic sorted key order.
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

    /// Copy parameters in-place from a loaded safetensors map (optionally prefixed).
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
        self.all_params()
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

    /// Return `(mean |tanh(vjepa_pre.gate)|, mean |tanh(vjepa_post.gate)|)` when V-JEPA fusion is active.
    pub fn vjepa_gate_stats(&self) -> Option<(f64, f64)> {
        let g_pre = self.head.0.get("vjepa_pre.gate")?;
        let g_post = self.head.0.get("vjepa_post.gate")?;
        let (p1, p2) = tch::no_grad(|| {
            (
                g_pre
                    .detach()
                    .to_kind(Kind::Float)
                    .tanh()
                    .abs()
                    .mean(Kind::Float)
                    .double_value(&[]),
                g_post
                    .detach()
                    .to_kind(Kind::Float)
                    .tanh()
                    .abs()
                    .mean(Kind::Float)
                    .double_value(&[]),
            )
        });
        Some((p1, p2))
    }
}
