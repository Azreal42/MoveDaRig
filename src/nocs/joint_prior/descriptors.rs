//! Morphology-agnostic rig graph descriptors, 6D/ortho rotation helpers, and O(3) mirroring.

use crate::nocs::{
    geometry::{PreparedNocsRig, fk_from_matrices},
    model::fourier_encode_3d,
    solver::{Correspondences, SolverConfig, detect_bilateral_pairs},
};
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
    pub graph_dist: Tensor, // [J, J] i64 shortest-path distance clamped to [0, max_graph_dist]
    pub local_mask: Tensor, // [J, J] bool (ancestor/descendant chains + bilateral partners)
    pub bilat_mask: Tensor, // [J, J] bool (symmetric left/right joint pairs)
    pub root_idx: i64,      // primary root joint index
    pub nonroot_mask: Tensor, // [J] bool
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

fn pairwise_graph_distances(parents: &[i64], max_dist: i64, device: Device) -> Tensor {
    let j_cnt = parents.len();
    let mut adj = vec![Vec::<usize>::new(); j_cnt];
    for (j, &p) in parents.iter().enumerate() {
        if p >= 0 && (p as usize) < j_cnt {
            adj[j].push(p as usize);
            adj[p as usize].push(j);
        }
    }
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
    Tensor::from_slice(&dist_flat)
        .reshape([j_cnt as i64, j_cnt as i64])
        .to_device(device)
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
    if b_pos.size()[0] > 0 {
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

    let graph_dist = pairwise_graph_distances(parents, cfg.max_graph_dist, dev);
    let anc = rig.joint_ancestors.gt(0.5);
    let local_mask = anc.logical_or(&anc.transpose(0, 1)).logical_or(&bilat_mask);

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
    let is_root = desc
        .parent_idx
        .lt(0)
        .unsqueeze(0)
        .unsqueeze(-1)
        .unsqueeze(-1);
    let r_parent = eye3.where_self(&is_root, &r_parent_raw);

    let r_rel_world = r_parent.transpose(-1, -2).matmul(r_phys_or_root_rel);
    let a0 = desc
        .rest_frame_ortho
        .to_kind(kind)
        .to_device(dev)
        .unsqueeze(0);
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
