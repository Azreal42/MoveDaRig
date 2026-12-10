//! P3/P4: Rig-Agnostic Root-Relative Stage-1-Conditioned Kinematic Completion Prior (`12.33M` params).
//!
//! Pure Rust + CUDA implementation for monocular and occluded-joint completion.
//!
//! Predicts full-skeleton root-relative 3D joint positions and bone-axis-invariant physical bone
//! rotations relative to the root frame:
//! - `R_root_rel[j] = R_world_phys[root]^T @ R_world_phys[j]` in `SO(3)`
//! - `p_root_rel[j] = R_world_phys[root]^T @ (p_world[j] - p_world[root]) / mesh_scale`
//!
//! Analytic inversion `R_local[j] = A0[j]^T (R_root_rel[parent]^T R_root_rel[j]) A0[j]` recovers
//! exact local `SO(3)` rotations on any unseen rig (including `det = -1` reflected limbs) with zero
//! joint names, zero species IDs, and zero animated reference frames.

use super::{
    geometry::{PreparedNocsRig, fk_from_matrices, geodesic_degrees, so3_log},
    model::{apply_1d_rope, fourier_encode_3d},
    solver::{Correspondences, SolverConfig, detect_bilateral_pairs},
};
use crate::model::weights::Weights;
use std::collections::BTreeMap;
use tch::{Device, Kind, Tensor};

#[derive(Clone, Debug)]
pub struct JointPriorConfig {
    pub hidden_dim: i64,
    pub num_heads: i64,
    pub num_layers: usize,
    pub mlp_ratio: f64,
    pub max_graph_dist: i64,
    pub pos_fourier_freqs: i64,
    pub off_fourier_freqs: i64,
    pub temporal_window: i64,
    pub use_temporal: bool,
}

impl Default for JointPriorConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 384,
            num_heads: 6,
            num_layers: 4,
            mlp_ratio: 4.0,
            max_graph_dist: 12,
            pos_fourier_freqs: 6,
            off_fourier_freqs: 4,
            temporal_window: 0,
            use_temporal: true,
        }
    }
}

/// Purely geometric, bone-name-free skeletal descriptors for any `PreparedNocsRig`.
pub struct RigGraphDescriptors {
    pub joint_feats: Tensor,      // [J, F_geo] (74 dims)
    pub rest_pos_rel: Tensor,     // [J, 3] root-relative rest joint positions in mesh_scale units
    pub graph_dist: Tensor,       // [J, J] i64 shortest-path distance clamped to [0, max_graph_dist]
    pub local_mask: Tensor,       // [J, J] bool (ancestor/descendant chains + bilateral partners)
    pub bilat_mask: Tensor,       // [J, J] bool (symmetric left/right joint pairs)
    pub root_idx: i64,            // primary root joint index
    pub nonroot_mask: Tensor,     // [J] bool
    pub rest_frame_ortho: Tensor, // [J, 3, 3] pre-scale orthonormalized rest frame A0
    pub rest_world_ortho: Tensor, // [J, 3, 3] post-scale orthonormalized rest frame M0 (cancels det=-1!)
    pub parent_idx: Tensor,       // [J] i64 parent joint index (-1 for root)
}

pub struct JointPriorOutput {
    pub pos_root_rel: Tensor,  // [B, J, 3]
    pub pos_world_rel: Tensor, // [B, J, 3]
    pub r_root_rel: Tensor,    // [B, J, 3, 3]
    pub r_world_phys: Tensor,  // [B, J, 3, 3]
    pub r_local_prior: Tensor, // [B, J, 3, 3]
    pub log_sigma_pos: Tensor, // [B, J]
    pub log_sigma_rot: Tensor, // [B, J]
    pub conf_pos: Tensor,      // [B, J]
    pub conf_rot: Tensor,      // [B, J]
}

pub struct JointPriorLossMetrics {
    pub jp_loss: f64,
    pub jp_pos_norm: f64,
    pub jp_rot_deg: f64,
    pub jp_occ_rot_deg: f64,
    pub jp_vel: f64,
}

/// Differentiable Zhou et al. 6D continuous rotation -> exact `SO(3)` matrix `[..., 3, 3]`.
pub fn rot6d_to_matrix(r6: &Tensor) -> Tensor {
    let a1 = r6.narrow(-1, 0, 3);
    let a2 = r6.narrow(-1, 3, 3);
    let b1 = &a1
        / a1.linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-6);
    let dot = (&b1 * &a2).sum_dim_intlist([-1i64].as_slice(), true, None);
    let b2_raw = &a2 - &dot * &b1;
    let b2 = &b2_raw
        / b2_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-6);
    let b3 = b1.linalg_cross(&b2, -1);
    Tensor::stack(&[&b1, &b2, &b3], -1)
}

/// Extract first two columns of `[..., 3, 3]` rotation matrix -> `[..., 6]`.
pub fn matrix_to_rot6d(r: &Tensor) -> Tensor {
    Tensor::cat(&[&r.select(-1, 0), &r.select(-1, 1)], -1)
}

/// Polar projection of `[..., 3, 3]` linear frame onto nearest orthogonal matrix `O(3)`.
pub fn orthonormal_frame(m: &Tensor) -> Tensor {
    let (u, _, v) = m.to_kind(Kind::Float).svd(false, true);
    u.matmul(&v.transpose(-1, -2)).to_kind(m.kind())
}

/// Compute morphology-agnostic geometric & graph descriptors from rest-pose rig alone.
pub fn extract_rig_graph_descriptors(
    rig: &PreparedNocsRig,
    cfg: &JointPriorConfig,
) -> RigGraphDescriptors {
    let _ng = tch::no_grad_guard();
    let dev = rig.rest_joints.device();
    let j_cnt = rig.joint_nodes.size()[0] as usize;
    let j_i64 = j_cnt as i64;
    let inv_scale = 1.0 / rig.mesh_scale.max(1e-4);

    let rest_j_f = rig.rest_joints.to_kind(Kind::Float);
    let rest_nocs_j = (&rest_j_f - rig.mesh_center.to_kind(Kind::Float).unsqueeze(0)) * inv_scale;

    let parents = &rig.joint_parents;
    let parent_t = Tensor::from_slice(parents).to_device(dev);
    let root_idx = rig.root_joints.first().copied().unwrap_or(0) as i64;
    let rest_pos_rel = (&rest_j_f - rest_j_f.narrow(0, root_idx, 1)) * inv_scale;

    let mut nonroot_vec = vec![true; j_cnt];
    for &r in &rig.root_joints {
        if r < j_cnt {
            nonroot_vec[r] = false;
        }
    }
    let nonroot_mask = Tensor::from_slice(&nonroot_vec).to_device(dev);

    let p_gather_idx: Vec<i64> = parents
        .iter()
        .enumerate()
        .map(|(j, &p)| if p >= 0 { p } else { j as i64 })
        .collect();
    let parent_pos = rest_nocs_j.index_select(0, &Tensor::from_slice(&p_gather_idx).to_device(dev));
    let rest_off = &rest_nocs_j - &parent_pos;
    let bone_len = rest_off.linalg_norm(2.0, [-1i64].as_slice(), true, None);

    let mut depths = vec![0usize; j_cnt];
    let mut children_count = vec![0usize; j_cnt];
    for &p in parents {
        if p >= 0 && (p as usize) < j_cnt {
            children_count[p as usize] += 1;
        }
    }
    for j in 0..j_cnt {
        let mut d = 0usize;
        let mut cur = parents[j];
        while cur >= 0 && d <= j_cnt {
            d += 1;
            cur = parents[cur as usize];
        }
        depths[j] = d;
    }
    let max_d = depths.iter().copied().max().unwrap_or(1).max(1) as f32;
    let depth_v: Vec<f32> = depths.iter().map(|&d| (d as f32) / max_d).collect();
    let deg_v: Vec<f32> = children_count
        .iter()
        .map(|&c| (c.min(6) as f32) / 6.0)
        .collect();
    let is_root_v: Vec<f32> = parents
        .iter()
        .map(|&p| if p < 0 { 1.0 } else { 0.0 })
        .collect();
    let is_leaf_v: Vec<f32> = children_count
        .iter()
        .map(|&c| if c == 0 { 1.0 } else { 0.0 })
        .collect();

    let depth_f = Tensor::from_slice(&depth_v).to_device(dev).unsqueeze(-1);
    let deg_f = Tensor::from_slice(&deg_v).to_device(dev).unsqueeze(-1);
    let is_root = Tensor::from_slice(&is_root_v).to_device(dev).unsqueeze(-1);
    let is_leaf = Tensor::from_slice(&is_leaf_v).to_device(dev).unsqueeze(-1);
    let is_core = rig.core_mask.to_kind(Kind::Float).unsqueeze(-1);

    let v_mass = Tensor::zeros([j_i64], (Kind::Float, dev)).scatter_add(
        0,
        &rig.skin_indices.reshape([-1]),
        &rig.skin_weights.reshape([-1]).to_kind(Kind::Float),
    );
    let total_mass = v_mass.sum(Kind::Float).clamp_min(1e-6);
    let subtree_mass = (rig
        .joint_ancestors
        .to_kind(Kind::Float)
        .transpose(0, 1)
        .matmul(&v_mass.unsqueeze(-1))
        .squeeze_dim(-1)
        / total_mass)
        .clamp(0.0, 1.0)
        .unsqueeze(-1);

    let (b_pos, b_neg, _, _) = detect_bilateral_pairs(rig, 0.10, 0.16);
    let mut sym_sign_v = vec![0.0f32; j_cnt];
    let mut bilat_flat = vec![false; j_cnt * j_cnt];
    let n_bp = b_pos.size()[0] as usize;
    if n_bp > 0 {
        let bp_cpu: Vec<i64> = Vec::try_from(b_pos.to_device(Device::Cpu)).unwrap_or_default();
        let bn_cpu: Vec<i64> = Vec::try_from(b_neg.to_device(Device::Cpu)).unwrap_or_default();
        for (&pi, &ni) in bp_cpu.iter().zip(bn_cpu.iter()) {
            let (pu, nu) = (pi as usize, ni as usize);
            sym_sign_v[pu] = 1.0;
            sym_sign_v[nu] = -1.0;
            bilat_flat[pu * j_cnt + nu] = true;
            bilat_flat[nu * j_cnt + pu] = true;
        }
    }
    let sym_sign = Tensor::from_slice(&sym_sign_v).to_device(dev).unsqueeze(-1);
    let bilat_mask = Tensor::from_slice(&bilat_flat)
        .reshape([j_i64, j_i64])
        .to_device(dev);

    // Pairwise shortest-path graph distance matrix [J, J]
    let mut adj = vec![Vec::<usize>::new(); j_cnt];
    for (j, &p) in parents.iter().enumerate() {
        if p >= 0 && (p as usize) < j_cnt {
            adj[j].push(p as usize);
            adj[p as usize].push(j);
        }
    }
    let max_dist = cfg.max_graph_dist;
    let mut dist_flat = vec![max_dist; j_cnt * j_cnt];
    for src in 0..j_cnt {
        dist_flat[src * j_cnt + src] = 0;
        let mut queue = Vec::with_capacity(j_cnt);
        queue.push(src);
        let mut head = 0usize;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            let du = dist_flat[src * j_cnt + u];
            if du >= max_dist {
                continue;
            }
            for &v in &adj[u] {
                if dist_flat[src * j_cnt + v] > du + 1 {
                    dist_flat[src * j_cnt + v] = du + 1;
                    queue.push(v);
                }
            }
        }
    }
    let graph_dist = Tensor::from_slice(&dist_flat)
        .reshape([j_i64, j_i64])
        .to_device(dev);

    let anc = rig.joint_ancestors.gt(0.5);
    let local_mask = anc
        .logical_or(&anc.transpose(0, 1))
        .logical_or(&bilat_mask);

    let f_pos = fourier_encode_3d(&rest_nocs_j, cfg.pos_fourier_freqs);
    let f_off = fourier_encode_3d(&rest_off, cfg.off_fourier_freqs);
    let joint_feats = Tensor::cat(
        &[
            &f_pos,
            &f_off,
            &bone_len,
            &depth_f,
            &deg_f,
            &is_root,
            &is_leaf,
            &is_core,
            &subtree_mass,
            &sym_sign,
        ],
        -1,
    );

    let raw_m0 = rig
        .rest_world
        .index_select(0, &rig.joint_nodes)
        .narrow(1, 0, 3)
        .narrow(2, 0, 3)
        .to_kind(Kind::Float);
    let rest_world_ortho = orthonormal_frame(&raw_m0);
    let rs_f = rig.rest_scale.to_kind(Kind::Float);
    let s_safe = Tensor::ones_like(&rs_f).where_self(&rs_f.abs().lt(1e-6), &rs_f);
    let rest_frame_ortho = orthonormal_frame(&(&raw_m0 / s_safe.unsqueeze(1)));

    RigGraphDescriptors {
        joint_feats,
        rest_pos_rel,
        graph_dist,
        local_mask,
        bilat_mask,
        root_idx,
        nonroot_mask,
        rest_frame_ortho,
        rest_world_ortho,
        parent_idx: parent_t,
    }
}

/// Negate world-X coordinate (`M_x = diag(-1, 1, 1)`) of any `[..., 3]` tensor.
pub fn mirror_x_vec(v: &Tensor) -> Tensor {
    let out = v.copy();
    let neg_x = -out.select(-1, 0);
    let _ = out.select(-1, 0).copy_(&neg_x);
    out
}

/// Exact `O(3)` conjugation of proper rotation `[..., 3, 3]` by `M_x = diag(-1, 1, 1)`:
/// `R' = M_x R M_x` (preserves `det(R') = +1` in `SO(3)`).
pub fn mirror_x_mat(r: &Tensor) -> Tensor {
    let s = Tensor::from_slice(&[-1.0f32, 1.0, 1.0])
        .to_device(r.device())
        .to_kind(r.kind());
    let nd = r.dim();
    let mut sh_r = vec![1i64; nd];
    sh_r[nd - 2] = 3;
    let mut sh_c = vec![1i64; nd];
    sh_c[nd - 1] = 3;
    r * s.view(sh_r.as_slice()) * s.view(sh_c.as_slice())
}

/// Exact world-X reflection of `RigGraphDescriptors` matching `canonical.mirrored` (`do_x_mirror`).
pub fn mirror_rig_graph_descriptors_x(
    rig: &PreparedNocsRig,
    desc: &RigGraphDescriptors,
    cfg: &JointPriorConfig,
) -> RigGraphDescriptors {
    let _ng = tch::no_grad_guard();
    let dev = rig.rest_joints.device();
    let inv_scale = 1.0 / rig.mesh_scale.max(1e-4);
    let rest_j_f = rig.rest_joints.to_kind(Kind::Float);
    let rest_nocs_j = (&rest_j_f - rig.mesh_center.to_kind(Kind::Float).unsqueeze(0)) * inv_scale;
    let rest_nocs_m = mirror_x_vec(&rest_nocs_j);

    let p_gather_idx: Vec<i64> = rig
        .joint_parents
        .iter()
        .enumerate()
        .map(|(j, &p)| if p >= 0 { p } else { j as i64 })
        .collect();
    let parent_pos_m =
        rest_nocs_m.index_select(0, &Tensor::from_slice(&p_gather_idx).to_device(dev));
    let rest_off_m = &rest_nocs_m - &parent_pos_m;

    let f_pos_m = fourier_encode_3d(&rest_nocs_m, cfg.pos_fourier_freqs);
    let f_off_m = fourier_encode_3d(&rest_off_m, cfg.off_fourier_freqs);
    let prefix_w = f_pos_m.size()[1] + f_off_m.size()[1];
    let total_w = desc.joint_feats.size()[1];
    let tail = desc
        .joint_feats
        .narrow(1, prefix_w, total_w - prefix_w)
        .copy();
    let neg_sym = -tail.select(1, tail.size()[1] - 1);
    let _ = tail.select(1, tail.size()[1] - 1).copy_(&neg_sym);
    let joint_feats = Tensor::cat(&[&f_pos_m, &f_off_m, &tail], -1);

    RigGraphDescriptors {
        joint_feats,
        rest_pos_rel: mirror_x_vec(&desc.rest_pos_rel),
        graph_dist: desc.graph_dist.shallow_clone(),
        local_mask: desc.local_mask.shallow_clone(),
        bilat_mask: desc.bilat_mask.shallow_clone(),
        root_idx: desc.root_idx,
        nonroot_mask: desc.nonroot_mask.shallow_clone(),
        rest_frame_ortho: desc.rest_frame_ortho.shallow_clone(),
        rest_world_ortho: desc.rest_world_ortho.shallow_clone(),
        parent_idx: desc.parent_idx.shallow_clone(),
    }
}

/// Extract root-relative bone-axis-invariant `(R_root_rel [B,J,3,3], p_root_rel [B,J,3], R_root_phys [B,3,3])`.
pub fn jw_to_root_rel_pose(
    rig: &PreparedNocsRig,
    desc: &RigGraphDescriptors,
    jw: &Tensor, // [B, J, 4, 4]
) -> (Tensor, Tensor, Tensor) {
    let m_cur = orthonormal_frame(&jw.narrow(-2, 0, 3).narrow(-1, 0, 3).to_kind(Kind::Float));
    let r_phys = m_cur.matmul(&desc.rest_world_ortho.transpose(-1, -2).unsqueeze(0));
    let r_root_phys = r_phys.select(1, desc.root_idx); // [B, 3, 3]
    let r_root_t = r_root_phys.transpose(-1, -2); // [B, 3, 3]
    let r_root_rel = r_root_t.unsqueeze(1).matmul(&r_phys); // [B, J, 3, 3]

    let inv_scale = 1.0 / rig.mesh_scale.max(1e-4);
    let j3d = jw.narrow(-2, 0, 3).select(-1, 3).to_kind(Kind::Float); // [B, J, 3]
    let p_world_rel = (&j3d - j3d.narrow(1, desc.root_idx, 1)) * inv_scale;
    let p_root_rel = p_world_rel.matmul(&r_root_phys); // R_root^T @ p_world_rel
    (r_root_rel, p_root_rel, r_root_phys)
}

/// Compute bone-axis-invariant physical world rotation `R_phys [B, J, 3, 3]` & world joints `[B, J, 3]`.
pub fn local_rot_to_phys_rot(
    rig: &PreparedNocsRig,
    desc: &RigGraphDescriptors,
    joint_rot: &Tensor,
    global_rot: Option<&Tensor>,
) -> (Tensor, Tensor) {
    let (_, jw) = fk_from_matrices(rig, joint_rot, global_rot, None);
    let m_cur = orthonormal_frame(&jw.narrow(-2, 0, 3).narrow(-1, 0, 3).to_kind(Kind::Float));
    let r_phys = m_cur.matmul(&desc.rest_world_ortho.transpose(-1, -2).unsqueeze(0));
    let j3d = jw.narrow(-2, 0, 3).select(-1, 3).to_kind(Kind::Float);
    (r_phys, j3d)
}

/// Analytically invert `R_phys` or `R_root_rel` into exact local non-root `joint_rot [B, J, 3, 3]`.
pub fn phys_rot_to_local_rot(desc: &RigGraphDescriptors, r_phys_or_root_rel: &Tensor) -> Tensor {
    let s = r_phys_or_root_rel.size();
    let (b, j) = (s[0], s[1]);
    let dev = r_phys_or_root_rel.device();
    let kind = r_phys_or_root_rel.kind();
    let eye3 = Tensor::eye(3, (kind, dev))
        .unsqueeze(0)
        .unsqueeze(0)
        .expand([b, j, 3, 3], false);

    let p_idx = desc.parent_idx.clamp_min(0);
    let r_parent_raw = r_phys_or_root_rel.index_select(1, &p_idx);
    let is_root = desc.parent_idx.lt(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1);
    let r_parent = eye3.where_self(&is_root, &r_parent_raw);

    let r_rel_world = r_parent.transpose(-1, -2).matmul(r_phys_or_root_rel);
    let a0 = desc.rest_frame_ortho.to_kind(kind).to_device(dev).unsqueeze(0);
    a0.transpose(-1, -2).matmul(&r_rel_world).matmul(&a0)
}

/// Compute exact per-(frame, joint) correspondence visibility `obs_ratio [B, J]` in `[0, 1]`.
pub fn compute_joint_obs_ratio(
    rig: &PreparedNocsRig,
    corr: &Correspondences,
    cfg: SolverConfig,
) -> Tensor {
    let _ng = tch::no_grad_guard();
    let rs = corr.rest_points.size();
    let (b, m) = (rs[0], rs[1]);
    let j = rig.joint_nodes.size()[0];
    let k_skin = corr.skin_indices.size()[2];
    let anc_l = rig
        .joint_ancestors
        .index_select(0, &corr.skin_indices.reshape([-1]))
        .reshape([b, m, k_skin, j]);
    let eff_w = corr.skin_weights.unsqueeze(-1) * anc_l;
    let joint_obs = (eff_w.sum_dim_intlist([2i64].as_slice(), false, None)
        * corr.weight_2d.unsqueeze(-1))
    .sum_dim_intlist([1i64].as_slice(), false, None);
    (joint_obs / cfg.min_joint_obs.max(1e-3)).clamp(0.0, 1.0)
}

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
        let in_dim =
            3 * (1 + 2 * cfg.pos_fourier_freqs) + 3 * (1 + 2 * cfg.off_fourier_freqs) + 8;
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
                    add_linear(&mut map, &format!("{p}.cross_attn.{proj}"), d, d, false, device);
                }
                insert_param(
                    &mut map,
                    format!("{p}.ls_cross"),
                    Tensor::full([d], 0.2, (Kind::Float, device)),
                    device,
                );

                add_norm(&mut map, &format!("{p}.norm_g"), d, device);
                add_linear(&mut map, &format!("{p}.graph_attn.qkv"), d, 3 * d, false, device);
                add_linear(&mut map, &format!("{p}.graph_attn.o_proj"), d, d, false, device);
                insert_param(
                    &mut map,
                    format!("{p}.graph_attn.dist_bias.weight"),
                    Tensor::zeros([cfg.max_graph_dist + 1, cfg.num_heads], (Kind::Float, device)),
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
                    add_linear(&mut map, &format!("{p}.temporal.qkv"), d, 3 * d, false, device);
                    add_linear(&mut map, &format!("{p}.temporal.o_proj"), d, d, false, device);
                    insert_param(
                        &mut map,
                        format!("{p}.temporal.ls"),
                        Tensor::full([d], 0.1, (Kind::Float, device)),
                        device,
                    );
                }

                add_norm(&mut map, &format!("{p}.norm_ff"), d, device);
                add_linear(&mut map, &format!("{p}.mlp.0"), d, mlp_hidden, false, device);
                add_linear(&mut map, &format!("{p}.mlp.2"), mlp_hidden, d, false, device);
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
        self.weights.linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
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
            + bilat_mask
                .unsqueeze(0)
                .unsqueeze(0)
                .to_kind(bias_kind)
                * bilat_b.view([1, nh, 1, 1]);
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
        self.weights.linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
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
            Some((idx.unsqueeze(1) - idx.unsqueeze(0)).abs().le(self.cfg.temporal_window))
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
        let flat = out
            .transpose(1, 2)
            .contiguous()
            .reshape([j, t, d]);
        let proj = self
            .weights
            .linear(&flat, &format!("{prefix}.o_proj"), self.bf16)
            .transpose(0, 1);
        let ls = self.cast(self.weights.get(&format!("{prefix}.ls")));
        x + ls * proj
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        vis_tokens: &Tensor,            // [B, Cq*N, D]
        desc: &RigGraphDescriptors,
        root_r_phys: Option<&Tensor>,   // [B, 3, 3]
        init_r_root_rel: Option<&Tensor>, // [B, J, 3, 3]
        init_p_root_rel: Option<&Tensor>, // [B, J, 3]
        obs_ratio: Option<&Tensor>,     // [B, J]
        pred_nocs: Option<&Tensor>,     // [B, Cq, 3, S, S]
        pred_z_rel: Option<&Tensor>,    // [B, Cq, 1, S, S]
        pred_fg: Option<&Tensor>,       // [B, Cq, 1, S, S]
        query_plucker: Option<&Tensor>, // [B, Cq, 6, G, G]
        temporal_clip: bool,
    ) -> Result<JointPriorOutput, String> {
        let vs = vis_tokens.size();
        let b = vs[0];
        let dev = vis_tokens.device();
        let j = desc.joint_feats.size()[0];
        let vis_c = self.cast(vis_tokens);

        let vis_in = if let (Some(pn), Some(pz), Some(pf)) = (pred_nocs, pred_z_rel, pred_fg) {
            let pns = pn.size();
            let cq = pns[1];
            let n_per_view = vs[1] / cq.max(1);
            let g = (n_per_view as f64).sqrt().round() as i64;
            if g * g == n_per_view {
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
                let pn_tok = pn_g.permute([0, 1, 3, 4, 2]).reshape([b, cq * n_per_view, 3]);
                let pz_tok = pz_loc.permute([0, 1, 3, 4, 2]).reshape([b, cq * n_per_view, 1]);
                let pf_tok = pf_g.permute([0, 1, 3, 4, 2]).reshape([b, cq * n_per_view, 1]);
                let rd_tok = ray_d.permute([0, 1, 3, 4, 2]).reshape([b, cq * n_per_view, 3]);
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
            } else {
                vis_c
            }
        } else {
            vis_c
        };

        let jf = self.cast(&desc.joint_feats.to_device(dev));
        let qh = self
            .weights
            .linear(&jf, "query_mlp.0", self.bf16)
            .gelu("none");
        let qh = self.layer_norm(&qh, "query_mlp.2");
        let q_base = self.weights.linear(&qh, "query_mlp.3", self.bf16); // [J, D]
        let mut j_tok = q_base.unsqueeze(0).expand([b, j, self.cfg.hidden_dim], false);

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
                if is_local { Some(&desc.local_mask) } else { None },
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
    ///
    /// Exact match to Python `video.py` Stage-1 -> P3 -> Stage-2 inference path.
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
        // Project averaged rotation matrices onto exact SO(3) via polar SVD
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
        let p_world_rel =
            pos_rel_mean.matmul(&root_r_phys.to_kind(Kind::Float).transpose(-1, -2)) * rig.mesh_scale;
        let conf_r = (-(lsr_acc / denom.view([t_len, 1]))).sigmoid();
        let conf_p = (-(lsp_acc / denom.view([t_len, 1]))).sigmoid();
        Ok((r_local, conf_r, p_world_rel, conf_p))
    }
}

fn smooth_l1_none(pred: &Tensor, target: &Tensor, beta: f64) -> Tensor {
    let diff = (pred - target).abs();
    let quad = diff.square() * (0.5 / beta);
    let lin = &diff - 0.5 * beta;
    quad.where_self(&diff.lt(beta), &lin)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_joint_prior_loss(
    pred: &JointPriorOutput,
    desc: &RigGraphDescriptors,
    gt_r_root_rel: &Tensor, // [B, J, 3, 3]
    gt_p_root_rel: &Tensor, // [B, J, 3]
    obs_ratio: Option<&Tensor>,
    temporal_clip: bool,
    rot_weight: f64,
    vel_weight: f64,
) -> (Tensor, JointPriorLossMetrics) {
    let s = gt_r_root_rel.size();
    let (b, j) = (s[0], s[1]);
    let dev = gt_r_root_rel.device();
    let nr = desc.nonroot_mask.unsqueeze(0).to_kind(Kind::Float);
    let w_j = match obs_ratio {
        Some(o) => &nr * (1.0 + 1.5 * (-o.to_kind(Kind::Float).clamp(0.0, 1.0) + 1.0)),
        None => nr.expand([b, j], false),
    };
    let w_sum = w_j.sum(Kind::Float).clamp_min(1.0);

    let gt_pf = gt_p_root_rel.to_kind(Kind::Float);
    let e_pos = smooth_l1_none(&pred.pos_root_rel, &gt_pf, 0.04)
        .sum_dim_intlist([-1i64].as_slice(), false, None);
    let sp = &pred.log_sigma_pos;
    let l_pos_dir = (&e_pos * &w_j).sum(Kind::Float) / &w_sum;
    let l_pos_unc = ((&e_pos * (-sp).exp() + sp * 0.15) * &w_j).sum(Kind::Float) / &w_sum;
    let loss_pos = l_pos_dir * 0.75 + l_pos_unc * 0.25;

    let gt_rf = gt_r_root_rel.to_kind(Kind::Float);
    let r_err = gt_rf.transpose(-1, -2).matmul(&pred.r_root_rel);
    let ang_err = so3_log(&r_err).linalg_norm(2.0, [-1i64].as_slice(), false, None);
    let e_rot = smooth_l1_none(&ang_err, &Tensor::zeros_like(&ang_err), 0.12);
    let sr = &pred.log_sigma_rot;
    let l_rot_dir = (&e_rot * &w_j).sum(Kind::Float) / &w_sum;
    let l_rot_unc = ((&e_rot * (-sr).exp() + sr * 0.15) * &w_j).sum(Kind::Float) / &w_sum;
    let loss_rot = l_rot_dir * 0.75 + l_rot_unc * 0.25;

    let loss_vel = if temporal_clip && b > 1 {
        let pred_v = so3_log(
            &pred
                .r_root_rel
                .narrow(0, 0, b - 1)
                .transpose(-1, -2)
                .matmul(&pred.r_root_rel.narrow(0, 1, b - 1)),
        );
        let gt_v = so3_log(
            &gt_rf
                .narrow(0, 0, b - 1)
                .transpose(-1, -2)
                .matmul(&gt_rf.narrow(0, 1, b - 1)),
        );
        let lv_r = smooth_l1_none(&pred_v, &gt_v, 0.08).mean(Kind::Float);
        let lv_p = smooth_l1_none(
            &(pred.pos_root_rel.narrow(0, 1, b - 1) - pred.pos_root_rel.narrow(0, 0, b - 1)),
            &(gt_pf.narrow(0, 1, b - 1) - gt_pf.narrow(0, 0, b - 1)),
            0.03,
        )
        .mean(Kind::Float);
        lv_r + lv_p
    } else {
        Tensor::zeros([], (Kind::Float, dev))
    };

    let total = &loss_pos + &loss_rot * rot_weight + &loss_vel * vel_weight;
    let metrics = tch::no_grad(|| {
        let nr_sum = nr.expand([b, j], false).sum(Kind::Float).clamp_min(1.0);
        let pos_l2 = ((&pred.pos_root_rel - &gt_pf)
            .linalg_norm(2.0, [-1i64].as_slice(), false, None)
            * &nr)
            .sum(Kind::Float)
            / &nr_sum;
        let geo = geodesic_degrees(&pred.r_root_rel, &gt_rf);
        let rot_deg = (&geo * &nr).sum(Kind::Float) / &nr_sum;
        let occ_rot = match obs_ratio {
            Some(o) if o.lt(0.25).any().int64_value(&[]) != 0 => {
                let occ_m = o.lt(0.25).to_kind(Kind::Float) * &nr;
                (&geo * &occ_m).sum(Kind::Float) / occ_m.sum(Kind::Float).clamp_min(1.0)
            }
            _ => rot_deg.shallow_clone(),
        };
        JointPriorLossMetrics {
            jp_loss: total.double_value(&[]),
            jp_pos_norm: pos_l2.double_value(&[]),
            jp_rot_deg: rot_deg.double_value(&[]),
            jp_occ_rot_deg: occ_rot.double_value(&[]),
            jp_vel: loss_vel.double_value(&[]),
        }
    });
    (total, metrics)
}
