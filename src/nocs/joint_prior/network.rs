//! `RigAgnosticJointPrior` graph-attention transformer and windowed SO(3)-averaged inference.

use super::descriptors::{
    JointPriorConfig, JointPriorOutput, RigGraphDescriptors, jw_to_root_rel_pose, matrix_to_rot6d,
    phys_rot_to_local_rot, rot6d_to_matrix,
};
use crate::{
    model::weights::Weights,
    nocs::{
        geometry::PreparedNocsRig,
        model::{apply_1d_rope, fourier_encode_3d},
    },
};
use std::collections::BTreeMap;
use tch::{Device, Kind, Tensor};

fn insert_param(map: &mut BTreeMap<String, Tensor>, name: String, t: Tensor, device: Device) {
    let t = t.to_kind(Kind::Float).to_device(device).contiguous();
    let _ = t.set_requires_grad(true);
    map.insert(name, t);
}

fn add_linear(
    map: &mut BTreeMap<String, Tensor>,
    prefix: &str,
    in_f: i64,
    out_f: i64,
    zero_init: bool,
    device: Device,
) {
    let (w, b) = if zero_init {
        (
            Tensor::zeros([out_f, in_f], (Kind::Float, device)),
            Tensor::zeros([out_f], (Kind::Float, device)),
        )
    } else {
        let bound = 1.0 / (in_f as f64).sqrt();
        (
            Tensor::empty([out_f, in_f], (Kind::Float, device)).uniform_(-bound, bound),
            Tensor::empty([out_f], (Kind::Float, device)).uniform_(-bound, bound),
        )
    };
    insert_param(map, format!("{prefix}.weight"), w, device);
    insert_param(map, format!("{prefix}.bias"), b, device);
}

fn add_norm(map: &mut BTreeMap<String, Tensor>, prefix: &str, d: i64, device: Device) {
    insert_param(
        map,
        format!("{prefix}.weight"),
        Tensor::ones([d], (Kind::Float, device)),
        device,
    );
    insert_param(
        map,
        format!("{prefix}.bias"),
        Tensor::zeros([d], (Kind::Float, device)),
        device,
    );
}

pub struct RigAgnosticJointPrior {
    pub cfg: JointPriorConfig,
    pub weights: Weights,
    pub bf16: bool,
    pub device: Device,
}

impl RigAgnosticJointPrior {
    pub fn new(cfg: JointPriorConfig, bf16: bool, device: Device) -> Self {
        let d = cfg.hidden_dim;
        let in_dim = 3 * (1 + 2 * cfg.pos_fourier_freqs) + 3 * (1 + 2 * cfg.off_fourier_freqs) + 8;
        let vis_geo_dim = 3 * (1 + 2 * 4) + 1 + 1 + 3; // 32
        let mlp_hidden = (d as f64 * cfg.mlp_ratio) as i64;
        let mut map = BTreeMap::new();

        tch::no_grad(|| {
            add_linear(&mut map, "query_mlp.0", in_dim, d, false, device);
            add_norm(&mut map, "query_mlp.2", d, device);
            add_linear(&mut map, "query_mlp.3", d, d, false, device);

            add_linear(&mut map, "init_pose_mlp.0", 11, d / 2, false, device);
            add_norm(&mut map, "init_pose_mlp.2", d / 2, device);
            add_linear(&mut map, "init_pose_mlp.3", d / 2, d, false, device);

            add_linear(&mut map, "vis_geo_mlp.0", vis_geo_dim, d / 2, false, device);
            add_norm(&mut map, "vis_geo_mlp.2", d / 2, device);
            add_linear(&mut map, "vis_geo_mlp.3", d / 2, d, false, device);

            for i in 0..cfg.num_layers {
                let p = format!("blocks.{i}");
                add_norm(&mut map, &format!("{p}.norm_q"), d, device);
                add_norm(&mut map, &format!("{p}.norm_kv"), d, device);
                for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                    add_linear(
                        &mut map,
                        &format!("{p}.cross_attn.{proj}"),
                        d,
                        d,
                        false,
                        device,
                    );
                }
                insert_param(
                    &mut map,
                    format!("{p}.ls_cross"),
                    Tensor::full([d], 0.2, (Kind::Float, device)),
                    device,
                );

                add_norm(&mut map, &format!("{p}.norm_g"), d, device);
                add_linear(
                    &mut map,
                    &format!("{p}.graph_attn.qkv"),
                    d,
                    3 * d,
                    false,
                    device,
                );
                add_linear(
                    &mut map,
                    &format!("{p}.graph_attn.o_proj"),
                    d,
                    d,
                    false,
                    device,
                );
                insert_param(
                    &mut map,
                    format!("{p}.graph_attn.dist_bias.weight"),
                    Tensor::zeros(
                        [cfg.max_graph_dist + 1, cfg.num_heads],
                        (Kind::Float, device),
                    ),
                    device,
                );
                insert_param(
                    &mut map,
                    format!("{p}.graph_attn.bilat_bias"),
                    Tensor::zeros([cfg.num_heads], (Kind::Float, device)),
                    device,
                );
                insert_param(
                    &mut map,
                    format!("{p}.ls_graph"),
                    Tensor::full([d], 0.2, (Kind::Float, device)),
                    device,
                );

                if cfg.use_temporal {
                    add_norm(&mut map, &format!("{p}.temporal.norm"), d, device);
                    add_linear(
                        &mut map,
                        &format!("{p}.temporal.qkv"),
                        d,
                        3 * d,
                        false,
                        device,
                    );
                    add_linear(
                        &mut map,
                        &format!("{p}.temporal.o_proj"),
                        d,
                        d,
                        false,
                        device,
                    );
                    insert_param(
                        &mut map,
                        format!("{p}.temporal.ls"),
                        Tensor::full([d], 0.1, (Kind::Float, device)),
                        device,
                    );
                }

                add_norm(&mut map, &format!("{p}.norm_ff"), d, device);
                add_linear(
                    &mut map,
                    &format!("{p}.mlp.0"),
                    d,
                    mlp_hidden,
                    false,
                    device,
                );
                add_linear(
                    &mut map,
                    &format!("{p}.mlp.2"),
                    mlp_hidden,
                    d,
                    false,
                    device,
                );
                insert_param(
                    &mut map,
                    format!("{p}.ls_ff"),
                    Tensor::full([d], 0.2, (Kind::Float, device)),
                    device,
                );
            }

            add_norm(&mut map, "out_norm", d, device);
            add_linear(&mut map, "out_head.0", d, d, false, device);
            add_linear(&mut map, "out_head.2", d, 11, true, device);
        });

        Self {
            cfg,
            weights: Weights::new(map),
            bf16,
            device,
        }
    }

    /// Construct from loaded `joint_prior.*` weights (prefix stripped), auto-inferring architecture.
    pub fn from_weights(
        map: BTreeMap<String, Tensor>,
        bf16: bool,
        device: Device,
    ) -> Result<Self, String> {
        let mut cfg = JointPriorConfig::default();
        if let Some(w) = map.get("out_norm.weight") {
            cfg.hidden_dim = w.size()[0];
        }
        let mut n_layers = 0usize;
        while map.contains_key(&format!("blocks.{n_layers}.norm_q.weight")) {
            n_layers += 1;
        }
        if n_layers > 0 {
            cfg.num_layers = n_layers;
        }
        if let Some(db) = map.get("blocks.0.graph_attn.dist_bias.weight") {
            let s = db.size();
            cfg.max_graph_dist = s[0] - 1;
            cfg.num_heads = s[1];
        }
        if let Some(mw) = map.get("blocks.0.mlp.0.weight") {
            cfg.mlp_ratio = (mw.size()[0] as f64) / (cfg.hidden_dim.max(1) as f64);
        }
        cfg.use_temporal = map.contains_key("blocks.0.temporal.qkv.weight");
        Ok(Self {
            cfg,
            weights: Weights::new(map),
            bf16,
            device,
        })
    }

    pub fn clone_detached(&self) -> Self {
        let mut map = BTreeMap::new();
        tch::no_grad(|| {
            for (k, v) in &self.weights.0 {
                let c = v.detach().copy();
                let _ = c.set_requires_grad(false);
                map.insert(k.clone(), c);
            }
        });
        Self {
            cfg: self.cfg.clone(),
            weights: Weights::new(map),
            bf16: self.bf16,
            device: self.device,
        }
    }

    pub fn invalidate_caches(&self) {
        self.weights.invalidate_caches();
    }

    fn cast(&self, t: &Tensor) -> Tensor {
        if self.bf16 && t.kind() != Kind::BFloat16 {
            t.to_kind(Kind::BFloat16)
        } else if !self.bf16 && t.kind() != Kind::Float {
            t.to_kind(Kind::Float)
        } else {
            t.shallow_clone()
        }
    }

    fn layer_norm(&self, x: &Tensor, name: &str) -> Tensor {
        let w = self.weights.get(&format!("{name}.weight"));
        let b = self.weights.get(&format!("{name}.bias"));
        let d = w.size()[0];
        if self.bf16 {
            x.to_kind(Kind::Float)
                .layer_norm([d], Some(w), Some(b), 1e-5, true)
                .to_kind(Kind::BFloat16)
        } else {
            x.layer_norm([d], Some(w), Some(b), 1e-5, true)
        }
    }

    fn cross_attn(&self, q_in: &Tensor, kv_in: &Tensor, prefix: &str) -> Tensor {
        let sq = q_in.size();
        let sk = kv_in.size();
        let (b, nq, c) = (sq[0], sq[1], sq[2]);
        let nk = sk[1];
        let nh = self.cfg.num_heads;
        let hd = c / nh;
        let scale = 1.0 / (hd as f64).sqrt();

        let q = self
            .weights
            .linear(q_in, &format!("{prefix}.q_proj"), self.bf16)
            .reshape([b, nq, nh, hd])
            .transpose(1, 2);
        let k = self
            .weights
            .linear(kv_in, &format!("{prefix}.k_proj"), self.bf16)
            .reshape([b, nk, nh, hd])
            .transpose(1, 2);
        let v = self
            .weights
            .linear(kv_in, &format!("{prefix}.v_proj"), self.bf16)
            .reshape([b, nk, nh, hd])
            .transpose(1, 2);
        let out = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            None,
            0.0,
            false,
            Some(scale),
            false,
        );
        let flat = out.transpose(1, 2).contiguous().reshape([b, nq, c]);
        self.weights
            .linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
    }

    fn gl_gmha(
        &self,
        x: &Tensor,          // [B, J, D]
        graph_dist: &Tensor, // [J, J] i64
        bilat_mask: &Tensor, // [J, J] bool
        attn_mask: Option<&Tensor>,
        prefix: &str,
    ) -> Tensor {
        let s = x.size();
        let (b, j, d) = (s[0], s[1], s[2]);
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let scale = 1.0 / (hd as f64).sqrt();

        let qkv = self
            .weights
            .linear(x, &format!("{prefix}.qkv"), self.bf16)
            .reshape([b, j, 3, nh, hd])
            .permute([2, 0, 3, 1, 4]);
        let q = qkv.select(0, 0);
        let k = qkv.select(0, 1);
        let v = qkv.select(0, 2);

        let dist_w = self.weights.get(&format!("{prefix}.dist_bias.weight")); // [M+1, H]
        let bilat_b = self.weights.get(&format!("{prefix}.bilat_bias")); // [H]
        let mut bias = Tensor::embedding(dist_w, graph_dist, -1, false, false)
            .permute([2, 0, 1])
            .unsqueeze(0); // [1, H, J, J]
        let bias_kind = bias.kind();
        bias = bias
            + bilat_mask.unsqueeze(0).unsqueeze(0).to_kind(bias_kind) * bilat_b.view([1, nh, 1, 1]);
        if let Some(m) = attn_mask {
            bias = bias.masked_fill(&m.unsqueeze(0).unsqueeze(0).logical_not(), -1e4);
        }
        let bias_c = bias.to_kind(q.kind());
        let out = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            Some(bias_c),
            0.0,
            false,
            Some(scale),
            false,
        );
        let flat = out.transpose(1, 2).contiguous().reshape([b, j, d]);
        self.weights
            .linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
    }

    fn temporal_rope_attn(&self, x: &Tensor, prefix: &str) -> Tensor {
        let s = x.size();
        let (t, j, d) = (s[0], s[1], s[2]);
        if t <= 1 {
            return x.shallow_clone();
        }
        let nh = self.cfg.num_heads;
        let hd = d / nh;
        let scale = 1.0 / (hd as f64).sqrt();
        let xn = self
            .layer_norm(x, &format!("{prefix}.norm"))
            .transpose(0, 1)
            .contiguous(); // [J, T, D]
        let qkv = self
            .weights
            .linear(&xn, &format!("{prefix}.qkv"), self.bf16)
            .reshape([j, t, 3, nh, hd])
            .permute([2, 0, 3, 1, 4]);
        let q = apply_1d_rope(&qkv.select(0, 0));
        let k = apply_1d_rope(&qkv.select(0, 1));
        let v = qkv.select(0, 2);
        let attn_mask = if self.cfg.temporal_window > 0 && t > 2 * self.cfg.temporal_window + 1 {
            let idx = Tensor::arange(t, (Kind::Int64, x.device()));
            Some(
                (idx.unsqueeze(1) - idx.unsqueeze(0))
                    .abs()
                    .le(self.cfg.temporal_window),
            )
        } else {
            None
        };
        let out = Tensor::scaled_dot_product_attention::<Tensor>(
            &q,
            &k,
            &v,
            attn_mask,
            0.0,
            false,
            Some(scale),
            false,
        );
        let flat = out.transpose(1, 2).contiguous().reshape([j, t, d]);
        let proj = self
            .weights
            .linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
            .transpose(0, 1);
        let ls = self.cast(self.weights.get(&format!("{prefix}.ls")));
        x + ls * proj
    }

    fn augment_vis_tokens(
        &self,
        vis_c: Tensor,
        pred_nocs: Option<&Tensor>,
        pred_z_rel: Option<&Tensor>,
        pred_fg: Option<&Tensor>,
        query_plucker: Option<&Tensor>,
    ) -> Tensor {
        let (Some(pn), Some(pz), Some(pf)) = (pred_nocs, pred_z_rel, pred_fg) else {
            return vis_c;
        };
        let vs = vis_c.size();
        let b = vs[0];
        let dev = vis_c.device();
        let pns = pn.size();
        let cq = pns[1];
        let n_per_view = vs[1] / cq.max(1);
        let g = (n_per_view as f64).sqrt().round() as i64;
        if g * g != n_per_view {
            return vis_c;
        }
        let (hs, ws) = (pns[3], pns[4]);
        let pn_g = pn
            .reshape([b * cq, 3, hs, ws])
            .to_kind(Kind::Float)
            .upsample_bilinear2d([g, g], false, None, None)
            .reshape([b, cq, 3, g, g]);
        let pz_g = pz
            .reshape([b * cq, 1, hs, ws])
            .to_kind(Kind::Float)
            .upsample_bilinear2d([g, g], false, None, None)
            .reshape([b, cq, 1, g, g]);
        let pf_g = pf
            .reshape([b * cq, 1, hs, ws])
            .to_kind(Kind::Float)
            .upsample_bilinear2d([g, g], false, None, None)
            .reshape([b, cq, 1, g, g]);
        let pf_w = pf_g.gt(0.35).to_kind(Kind::Float);
        let pz_mean = (&pz_g * &pf_w).sum_dim_intlist([-2i64, -1].as_slice(), true, None)
            / pf_w
                .sum_dim_intlist([-2i64, -1].as_slice(), true, None)
                .clamp_min(1.0);
        let pz_loc = (&pz_g - pz_mean) * &pf_w;
        let ray_d = match query_plucker {
            Some(plk) => {
                let rd = plk.narrow(2, 0, 3).to_kind(Kind::Float);
                let rds = rd.size();
                if rds[3] != g || rds[4] != g {
                    rd.reshape([b * cq, 3, rds[3], rds[4]])
                        .upsample_bilinear2d([g, g], false, None, None)
                        .reshape([b, cq, 3, g, g])
                } else {
                    rd
                }
            }
            None => Tensor::zeros([b, cq, 3, g, g], (Kind::Float, dev)),
        };
        let pn_tok = pn_g
            .permute([0, 1, 3, 4, 2])
            .reshape([b, cq * n_per_view, 3]);
        let pz_tok = pz_loc
            .permute([0, 1, 3, 4, 2])
            .reshape([b, cq * n_per_view, 1]);
        let pf_tok = pf_g
            .permute([0, 1, 3, 4, 2])
            .reshape([b, cq * n_per_view, 1]);
        let rd_tok = ray_d
            .permute([0, 1, 3, 4, 2])
            .reshape([b, cq * n_per_view, 3]);
        let v_geo = self.cast(&Tensor::cat(
            &[&fourier_encode_3d(&pn_tok, 4), &pz_tok, &pf_tok, &rd_tok],
            -1,
        ));
        let vh = self
            .weights
            .linear(&v_geo, "vis_geo_mlp.0", self.bf16)
            .gelu("none");
        let vh = self.layer_norm(&vh, "vis_geo_mlp.2");
        let vh = self.weights.linear(&vh, "vis_geo_mlp.3", self.bf16);
        &vis_c + vh
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        vis_tokens: &Tensor, // [B, Cq*N, D]
        desc: &RigGraphDescriptors,
        root_r_phys: Option<&Tensor>,     // [B, 3, 3]
        init_r_root_rel: Option<&Tensor>, // [B, J, 3, 3]
        init_p_root_rel: Option<&Tensor>, // [B, J, 3]
        obs_ratio: Option<&Tensor>,       // [B, J]
        pred_nocs: Option<&Tensor>,       // [B, Cq, 3, S, S]
        pred_z_rel: Option<&Tensor>,      // [B, Cq, 1, S, S]
        pred_fg: Option<&Tensor>,         // [B, Cq, 1, S, S]
        query_plucker: Option<&Tensor>,   // [B, Cq, 6, G, G]
        temporal_clip: bool,
    ) -> Result<JointPriorOutput, String> {
        let b = vis_tokens.size()[0];
        let dev = vis_tokens.device();
        let j = desc.joint_feats.size()[0];
        let vis_in = self.augment_vis_tokens(
            self.cast(vis_tokens),
            pred_nocs,
            pred_z_rel,
            pred_fg,
            query_plucker,
        );

        let jf = self.cast(&desc.joint_feats.to_device(dev));
        let qh = self
            .weights
            .linear(&jf, "query_mlp.0", self.bf16)
            .gelu("none");
        let qh = self.layer_norm(&qh, "query_mlp.2");
        let q_base = self.weights.linear(&qh, "query_mlp.3", self.bf16); // [J, D]
        let mut j_tok = q_base
            .unsqueeze(0)
            .expand([b, j, self.cfg.hidden_dim], false);

        let eye6 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0]).to_device(dev);
        let init_feat = if let (Some(ir), Some(ip)) = (init_r_root_rel, init_p_root_rel) {
            let r6_in = matrix_to_rot6d(&ir.to_kind(Kind::Float)) - eye6.view([1, 1, 6]);
            let p_in = ip.to_kind(Kind::Float) - desc.rest_pos_rel.to_device(dev).unsqueeze(0);
            let obs_in = match obs_ratio {
                Some(o) => o.to_kind(Kind::Float).clamp(0.0, 1.0).unsqueeze(-1),
                None => Tensor::ones([b, j, 1], (Kind::Float, dev)),
            };
            let has_in = Tensor::ones([b, j, 1], (Kind::Float, dev));
            self.cast(&Tensor::cat(&[&r6_in, &p_in, &obs_in, &has_in], -1))
        } else {
            self.cast(&Tensor::zeros([b, j, 11], (Kind::Float, dev)))
        };
        let ih = self
            .weights
            .linear(&init_feat, "init_pose_mlp.0", self.bf16)
            .gelu("none");
        let ih = self.layer_norm(&ih, "init_pose_mlp.2");
        let ih = self.weights.linear(&ih, "init_pose_mlp.3", self.bf16);
        j_tok = j_tok + ih;

        for li in 0..self.cfg.num_layers {
            let p = format!("blocks.{li}");
            let is_local = li % 2 == 0;
            let qn = self.layer_norm(&j_tok, &format!("{p}.norm_q"));
            let kvn = self.layer_norm(&vis_in, &format!("{p}.norm_kv"));
            let ca = self.cross_attn(&qn, &kvn, &format!("{p}.cross_attn"));
            let ls_c = self.cast(self.weights.get(&format!("{p}.ls_cross")));
            j_tok = j_tok + ls_c * ca;

            let gn = self.layer_norm(&j_tok, &format!("{p}.norm_g"));
            let ga = self.gl_gmha(
                &gn,
                &desc.graph_dist,
                &desc.bilat_mask,
                if is_local {
                    Some(&desc.local_mask)
                } else {
                    None
                },
                &format!("{p}.graph_attn"),
            );
            let ls_g = self.cast(self.weights.get(&format!("{p}.ls_graph")));
            j_tok = j_tok + ls_g * ga;

            if temporal_clip && self.cfg.use_temporal {
                j_tok = self.temporal_rope_attn(&j_tok, &format!("{p}.temporal"));
            }

            let fn_in = self.layer_norm(&j_tok, &format!("{p}.norm_ff"));
            let ff = self
                .weights
                .linear(&fn_in, &format!("{p}.mlp.0"), self.bf16)
                .gelu("none");
            let ff = self.weights.linear(&ff, &format!("{p}.mlp.2"), self.bf16);
            let ls_f = self.cast(self.weights.get(&format!("{p}.ls_ff")));
            j_tok = j_tok + ls_f * ff;
        }

        let h = self.layer_norm(&j_tok, "out_norm");
        let raw_h = self
            .weights
            .linear(&h, "out_head.0", self.bf16)
            .gelu("none");
        let raw = self
            .weights
            .linear(&raw_h, "out_head.2", self.bf16)
            .to_kind(Kind::Float); // [B, J, 11]

        let pos_raw = desc.rest_pos_rel.to_device(dev).unsqueeze(0) + raw.narrow(-1, 0, 3);
        let pos_root_rel = &pos_raw - pos_raw.narrow(1, desc.root_idx, 1);
        let rot_6d = eye6.view([1, 1, 6]) + raw.narrow(-1, 3, 6);
        let r_root_rel_raw = rot6d_to_matrix(&rot_6d);
        let eye3 = Tensor::eye(3, (Kind::Float, dev))
            .unsqueeze(0)
            .unsqueeze(0)
            .expand([b, j, 3, 3], false);
        let is_root = desc
            .nonroot_mask
            .logical_not()
            .unsqueeze(0)
            .unsqueeze(-1)
            .unsqueeze(-1);
        let r_root_rel = eye3.where_self(&is_root, &r_root_rel_raw);

        let r_local_prior = phys_rot_to_local_rot(desc, &r_root_rel);
        let (pos_world_rel, r_world_phys) = match root_r_phys {
            Some(rr) => {
                let rrf = rr.to_kind(Kind::Float);
                (
                    pos_root_rel.matmul(&rrf.transpose(-1, -2)),
                    rrf.unsqueeze(1).matmul(&r_root_rel),
                )
            }
            None => (pos_root_rel.shallow_clone(), r_root_rel.shallow_clone()),
        };

        let log_sigma_pos = raw.select(-1, 9).clamp(-2.5, 1.5);
        let log_sigma_rot = raw.select(-1, 10).clamp(-2.5, 1.5);
        let conf_pos = (-&log_sigma_pos).exp();
        let conf_rot = (-&log_sigma_rot).exp();

        Ok(JointPriorOutput {
            pos_root_rel,
            pos_world_rel,
            r_root_rel,
            r_world_phys,
            r_local_prior,
            log_sigma_pos,
            log_sigma_rot,
            conf_pos,
            conf_rot,
        })
    }

    /// Overlapping temporal-window (`win=16, stride=8`) inference with polar-SVD rotation averaging.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_windowed(
        &self,
        rig: &PreparedNocsRig,
        desc: &RigGraphDescriptors,
        vis_tokens: &Tensor,    // [T, Cq*N, D]
        stage1_jw: &Tensor,     // [T, J, 4, 4]
        obs_ratio: &Tensor,     // [T, J]
        pred_nocs: &Tensor,     // [T, Cq, 3, S, S]
        pred_z_rel: &Tensor,    // [T, Cq, 1, S, S]
        pred_fg: &Tensor,       // [T, Cq, 1, S, S]
        query_plucker: &Tensor, // [T, Cq, 6, G, G]
        temporal: bool,
        win: i64,
        stride: i64,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor), String> {
        let _ng = tch::no_grad_guard();
        let t_len = vis_tokens.size()[0];
        let j = desc.joint_feats.size()[0];
        let dev = vis_tokens.device();
        let (init_r_rel, init_p_rel, root_r_phys) = jw_to_root_rel_pose(rig, desc, stage1_jw);

        let r_acc = Tensor::zeros([t_len, j, 3, 3], (Kind::Float, dev));
        let p_acc = Tensor::zeros([t_len, j, 3], (Kind::Float, dev));
        let lsr_acc = Tensor::zeros([t_len, j], (Kind::Float, dev));
        let lsp_acc = Tensor::zeros([t_len, j], (Kind::Float, dev));
        let counts = Tensor::zeros([t_len], (Kind::Float, dev));

        let mut s = 0i64;
        while s < t_len {
            let mut e = (s + win).min(t_len);
            if e - s < 4 && s > 0 && t_len >= win {
                s = (t_len - win).max(0);
                e = t_len;
            }
            let len = e - s;
            let out = self.forward(
                &vis_tokens.narrow(0, s, len),
                desc,
                Some(&root_r_phys.narrow(0, s, len)),
                Some(&init_r_rel.narrow(0, s, len)),
                Some(&init_p_rel.narrow(0, s, len)),
                Some(&obs_ratio.narrow(0, s, len)),
                Some(&pred_nocs.narrow(0, s, len)),
                Some(&pred_z_rel.narrow(0, s, len)),
                Some(&pred_fg.narrow(0, s, len)),
                Some(&query_plucker.narrow(0, s, len)),
                temporal && len > 1,
            )?;
            let mut r_sl = r_acc.narrow(0, s, len);
            let _ = r_sl.copy_(&(&r_sl + &out.r_root_rel));
            let mut p_sl = p_acc.narrow(0, s, len);
            let _ = p_sl.copy_(&(&p_sl + &out.pos_root_rel));
            let mut lsr_sl = lsr_acc.narrow(0, s, len);
            let _ = lsr_sl.copy_(&(&lsr_sl + &out.log_sigma_rot));
            let mut lsp_sl = lsp_acc.narrow(0, s, len);
            let _ = lsp_sl.copy_(&(&lsp_sl + &out.log_sigma_pos));
            let mut cnt_sl = counts.narrow(0, s, len);
            let _ = cnt_sl.copy_(&(&cnt_sl + 1.0));
            if e >= t_len {
                break;
            }
            s += stride;
        }
        let denom = counts.clamp_min(1.0);
        let r_mean = r_acc / denom.view([t_len, 1, 1, 1]);
        let (u, _, v) = r_mean.svd(false, true);
        let vt = v.transpose(-1, -2);
        let det = Tensor::linalg_det(&u.matmul(&vt));
        let sign = Tensor::cat(
            &[
                Tensor::ones([t_len, j, 2], (Kind::Float, dev)),
                Tensor::full_like(&det, -1.0)
                    .where_self(&det.lt(0.0), &Tensor::ones_like(&det))
                    .unsqueeze(-1),
            ],
            -1,
        );
        let r_root_avg = (&u * sign.unsqueeze(-2)).matmul(&vt);
        let r_local = phys_rot_to_local_rot(desc, &r_root_avg);
        let pos_rel_mean = p_acc / denom.view([t_len, 1, 1]);
        let p_world_rel = pos_rel_mean.matmul(&root_r_phys.to_kind(Kind::Float).transpose(-1, -2))
            * rig.mesh_scale;
        let conf_r = (-(lsr_acc / denom.view([t_len, 1]))).sigmoid();
        let conf_p = (-(lsp_acc / denom.view([t_len, 1]))).sigmoid();
        Ok((r_local, conf_r, p_world_rel, conf_p))
    }
}
