//! Exact GPU FK/LBS, native CUDA front-surface NOCS/depth rasterization, Plücker rays, and R8 metrics.

use crate::kernels;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use tch::{Device, Kind, Tensor};

pub fn skew_symmetric(v: &Tensor) -> Tensor {
    let mut s = v.size();
    let x = v.select(-1, 0);
    let y = v.select(-1, 1);
    let z = v.select(-1, 2);
    let zero = Tensor::zeros_like(&x);
    let flat = Tensor::stack(&[&zero, &(-&z), &y, &z, &zero, &(-&x), &(-&y), &x, &zero], -1);
    let last = s.len() - 1;
    s[last] = 3;
    s.push(3);
    flat.reshape(&s)
}

pub fn rodrigues_exp(omega: &Tensor) -> Tensor {
    let skew = skew_symmetric(omega);
    let sq = omega.square().sum_dim_intlist([-1i64].as_slice(), false, None);
    let theta = sq.clamp_min(1e-8).sqrt();
    let a_series: Tensor =
        &sq * (&sq * (-&sq / 5040.0 + 1.0 / 120.0) - 1.0 / 6.0) + 1.0;
    let b_series: Tensor =
        &sq * (&sq * (-&sq / 40320.0 + 1.0 / 720.0) - 1.0 / 24.0) + 0.5;
    let small = sq.lt(1e-4);
    let a = a_series.where_self(&small, &(theta.sin() / &theta));
    let b = b_series.where_self(&small, &((-theta.cos() + 1.0) / sq.clamp_min(1e-8)));
    let eye = Tensor::eye(3, (omega.kind(), omega.device()));
    eye + a.unsqueeze(-1).unsqueeze(-1) * &skew
        + b.unsqueeze(-1).unsqueeze(-1) * skew.matmul(&skew)
}

pub fn so3_log(r: &Tensor) -> Tensor {
    let trace = r.select(-2, 0).select(-1, 0)
        + r.select(-2, 1).select(-1, 1)
        + r.select(-2, 2).select(-1, 2);
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7);
    let theta = cos_t.acos();
    let vee = Tensor::stack(
        &[
            r.select(-2, 2).select(-1, 1) - r.select(-2, 1).select(-1, 2),
            r.select(-2, 0).select(-1, 2) - r.select(-2, 2).select(-1, 0),
            r.select(-2, 1).select(-1, 0) - r.select(-2, 0).select(-1, 1),
        ],
        -1,
    );
    let small = theta.lt(1e-3);
    let scale = (theta.square() / 12.0 + 0.5)
        .where_self(&small, &(&theta / (theta.sin().clamp_min(1e-7) * 2.0)));
    vee * scale.unsqueeze(-1)
}

pub fn geodesic_degrees(r_pred: &Tensor, r_gt: &Tensor) -> Tensor {
    let rel = r_pred.transpose(-1, -2).matmul(r_gt);
    let trace = rel.select(-2, 0).select(-1, 0)
        + rel.select(-2, 1).select(-1, 1)
        + rel.select(-2, 2).select(-1, 2);
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_t.acos() * (180.0 / PI)
}

#[derive(Clone)]
pub struct RigMeta {
    pub asset_id: String,
    pub node_parents: Vec<i64>,
    pub joint_nodes: Vec<i64>,
}

#[derive(Clone)]
pub struct CanonicalCpuData {
    pub vertices: Vec<f32>,         // [V, 3]
    pub num_verts: i64,
    pub faces: Vec<i32>,            // [F, 3]
    pub num_faces: i64,
    pub rest_local: Vec<f32>,       // [N, 4, 4]
    pub num_nodes: i64,
    pub inverse_bind: Vec<f32>,     // [J, 4, 4]
    pub num_joints: i64,
    pub skin_indices: Vec<i64>,     // [V, K]
    pub skin_weights: Vec<f32>,     // [V, K]
    pub skin_k: i64,
    pub geometry_faces: Vec<i64>,   // [S]
    pub geometry_bary: Vec<f32>,    // [S, 3]
    pub num_anchors: i64,
    pub geometry_scale: f32,
    pub c_w2c: Vec<f32>,            // [2, 4, 4]
    pub c_k: Vec<f32>,              // [2, 3, 3]
    pub c_res: Vec<f32>,            // [2, 2]
    pub c_near: Vec<f32>,           // [2]
    pub c_far: Vec<f32>,            // [2]
}

pub struct PreparedNocsRig {
    pub asset_id: String,
    pub vertices: Tensor,          // [V, 3]
    pub faces: Tensor,             // [F, 3] i32
    pub rest_local: Tensor,        // [N, 4, 4]
    pub rest_rotation: Tensor,     // [J, 3, 3]
    pub rest_scale: Tensor,        // [J, 3]
    pub rest_translation: Tensor,  // [J, 3]
    pub inverse_bind: Tensor,      // [J, 4, 4]
    pub skin_indices: Tensor,      // [V, K] i64
    pub skin_weights: Tensor,      // [V, K] f32
    pub joint_nodes: Tensor,       // [J] i64
    pub joint_parents: Vec<i64>,
    pub root_joints: Vec<usize>,
    pub level_nodes: Vec<Tensor>,
    pub level_parent_pos: Vec<Tensor>,
    pub original_node_order: Tensor,
    pub joint_ancestors: Tensor,   // [J, J] f32
    pub rest_world: Tensor,        // [N, 4, 4]
    pub rest_joints: Tensor,       // [J, 3]
    pub mesh_center: Tensor,       // [3]
    pub mesh_scale: f64,
    pub rest_nocs: Tensor,         // [V, 3]
    pub geometry_scale: f64,
    pub geometry_faces: Tensor,    // [S] i64
    pub geometry_bary: Tensor,     // [S, 3]
    pub core_mask: Tensor,         // [J] bool
}

impl PreparedNocsRig {
    pub fn from_canonical(
        can: &CanonicalCpuData,
        meta: &RigMeta,
        device: Device,
    ) -> Result<Self, String> {
        let _ng = tch::no_grad_guard();
        let vertices = Tensor::from_slice(&can.vertices)
            .reshape([can.num_verts, 3])
            .to_device(device);
        let mut faces = Tensor::from_slice(&can.faces)
            .reshape([can.num_faces, 3])
            .to_device(device);
        let rest_local = Tensor::from_slice(&can.rest_local)
            .reshape([can.num_nodes, 4, 4])
            .to_device(device);
        let inverse_bind = Tensor::from_slice(&can.inverse_bind)
            .reshape([can.num_joints, 4, 4])
            .to_device(device);
        let mut skin_indices = Tensor::from_slice(&can.skin_indices)
            .reshape([can.num_verts, can.skin_k])
            .to_device(device);
        let mut skin_weights = Tensor::from_slice(&can.skin_weights)
            .reshape([can.num_verts, can.skin_k])
            .to_device(device);
        let g_faces = Tensor::from_slice(&can.geometry_faces).to_device(device);
        let g_bary = Tensor::from_slice(&can.geometry_bary)
            .reshape([can.num_anchors, 3])
            .to_device(device);

        // Compact unused zero-weight skinning lanes (CPU check avoids GPU sync!)
        let k_len = can.skin_k as usize;
        let mut active_cols = Vec::with_capacity(k_len);
        for c in 0..k_len {
            let mut active = false;
            for v in 0..(can.num_verts as usize) {
                if can.skin_weights[v * k_len + c].abs() > 0.0 {
                    active = true;
                    break;
                }
            }
            if active {
                active_cols.push(c as i64);
            }
        }
        if !active_cols.is_empty() && active_cols.len() < k_len {
            let idx_t = Tensor::from_slice(&active_cols).to_device(device);
            skin_indices = skin_indices.index_select(1, &idx_t).contiguous();
            skin_weights = skin_weights.index_select(1, &idx_t).contiguous();
        }

        let n_nodes = meta.node_parents.len();
        let n_joints = meta.joint_nodes.len();
        let joint_nodes = Tensor::from_slice(&meta.joint_nodes).to_device(device);

        // Depth-level BFS ordering for vectorized GPU FK
        let mut depths = vec![-1i32; n_nodes];
        fn get_depth(u: usize, parents: &[i64], depths: &mut [i32]) -> i32 {
            if depths[u] >= 0 {
                return depths[u];
            }
            let p = parents[u];
            let d = if p < 0 {
                0
            } else {
                get_depth(p as usize, parents, depths) + 1
            };
            depths[u] = d;
            d
        }
        for u in 0..n_nodes {
            get_depth(u, &meta.node_parents, &mut depths);
        }
        let max_depth = *depths.iter().max().unwrap_or(&0) as usize;
        let mut by_depth: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
        for (u, &d) in depths.iter().enumerate() {
            by_depth[d as usize].push(u);
        }

        let mut topo_order = Vec::with_capacity(n_nodes);
        let mut level_nodes = Vec::with_capacity(max_depth + 1);
        let mut level_parent_pos = Vec::with_capacity(max_depth + 1);
        let mut pos_in_prev = vec![0i64; n_nodes];
        for (d, nodes) in by_depth.iter().enumerate() {
            let n_i64: Vec<i64> = nodes.iter().map(|&u| u as i64).collect();
            level_nodes.push(Tensor::from_slice(&n_i64).to_device(device));
            if d == 0 {
                level_parent_pos.push(Tensor::zeros([nodes.len() as i64], (Kind::Int64, device)));
            } else {
                let pp: Vec<i64> = nodes
                    .iter()
                    .map(|&u| pos_in_prev[meta.node_parents[u] as usize])
                    .collect();
                level_parent_pos.push(Tensor::from_slice(&pp).to_device(device));
            }
            for (idx, &u) in nodes.iter().enumerate() {
                topo_order.push(u);
                pos_in_prev[u] = idx as i64;
            }
        }
        let mut inv_order = vec![0i64; n_nodes];
        for (idx, &u) in topo_order.iter().enumerate() {
            inv_order[u] = idx as i64;
        }
        let original_node_order = Tensor::from_slice(&inv_order).to_device(device);

        // Joint-level parent mapping & ancestor matrix
        let mut node_to_joint = vec![-1i64; n_nodes];
        for (j, &node) in meta.joint_nodes.iter().enumerate() {
            node_to_joint[node as usize] = j as i64;
        }
        let mut joint_parents = Vec::with_capacity(n_joints);
        for &node in &meta.joint_nodes {
            let mut p = meta.node_parents[node as usize];
            while p >= 0 && node_to_joint[p as usize] < 0 {
                p = meta.node_parents[p as usize];
            }
            joint_parents.push(if p >= 0 { node_to_joint[p as usize] } else { -1 });
        }
        let root_joints: Vec<usize> = joint_parents
            .iter()
            .enumerate()
            .filter_map(|(j, &p)| (p < 0).then_some(j))
            .collect();

        let mut anc_vec = vec![0.0f32; n_joints * n_joints];
        for j in 0..n_joints {
            let mut cur = j as i64;
            while cur >= 0 {
                anc_vec[j * n_joints + cur as usize] = 1.0;
                cur = joint_parents[cur as usize];
            }
        }
        let joint_ancestors = Tensor::from_slice(&anc_vec)
            .reshape([n_joints as i64, n_joints as i64])
            .to_device(device);

        // Decompose joint rest_local into R_rest, signed S_rest, t_rest
        let rest_j = rest_local.index_select(0, &joint_nodes);
        let linear = rest_j.narrow(1, 0, 3).narrow(2, 0, 3);
        let scale = linear
            .linalg_norm(2.0, [-2i64].as_slice(), false, None)
            .clamp_min(1e-8);
        let det = Tensor::linalg_det(&linear);
        let neg_one = Tensor::full_like(&det, -1.0);
        let pos_one = Tensor::ones_like(&det);
        let sign = neg_one.where_self(&det.lt(0.0), &pos_one);
        let rest_scale = Tensor::cat(
            &[
                scale.narrow(1, 0, 1) * sign.unsqueeze(1),
                scale.narrow(1, 1, 2),
            ],
            -1,
        );
        let rest_rotation = &linear / rest_scale.unsqueeze(1);
        let rest_translation = rest_j.narrow(1, 0, 3).select(2, 3);

        // Rest world transforms
        let mut worlds_list: Vec<Tensor> = Vec::with_capacity(level_nodes.len());
        for (d, nodes) in level_nodes.iter().enumerate() {
            let mut m = rest_local.index_select(0, nodes);
            if d > 0 {
                m = worlds_list[d - 1]
                    .index_select(0, &level_parent_pos[d])
                    .matmul(&m);
            }
            worlds_list.push(m);
        }
        let rest_world = Tensor::cat(&worlds_list, 0).index_select(0, &original_node_order);
        let rest_joints = rest_world
            .index_select(0, &joint_nodes)
            .narrow(1, 0, 3)
            .select(2, 3);

        // Canonical mesh normalization in [-1, 1]^3 (computed on CPU -> zero GPU sync!)
        let mut vmin = [f32::INFINITY; 3];
        let mut vmax = [f32::NEG_INFINITY; 3];
        for v in 0..(can.num_verts as usize) {
            for k in 0..3 {
                let x = can.vertices[v * 3 + k];
                if x < vmin[k] { vmin[k] = x; }
                if x > vmax[k] { vmax[k] = x; }
            }
        }
        let mc = [
            0.5 * (vmin[0] + vmax[0]),
            0.5 * (vmin[1] + vmax[1]),
            0.5 * (vmin[2] + vmax[2]),
        ];
        let ms = (0.5 * (vmax[0] - vmin[0]))
            .max(0.5 * (vmax[1] - vmin[1]))
            .max(0.5 * (vmax[2] - vmin[2]))
            .max(1e-4);
        let mesh_center = Tensor::from_slice(&mc).to_device(device);
        let mesh_scale = ms as f64;
        let rest_nocs = (&vertices - mesh_center.unsqueeze(0)) / mesh_scale;

        // Global outward winding check on CPU (zero GPU sync!)
        let mut outward_pos = 0usize;
        let nf = can.num_faces as usize;
        for f in 0..nf {
            let i0 = can.faces[f * 3] as usize;
            let i1 = can.faces[f * 3 + 1] as usize;
            let i2 = can.faces[f * 3 + 2] as usize;
            let v0 = &can.vertices[i0 * 3..i0 * 3 + 3];
            let v1 = &can.vertices[i1 * 3..i1 * 3 + 3];
            let v2 = &can.vertices[i2 * 3..i2 * 3 + 3];
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let fn_v = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let mid = [
                (v0[0] + v1[0] + v2[0]) / 3.0 - mc[0],
                (v0[1] + v1[1] + v2[1]) / 3.0 - mc[1],
                (v0[2] + v1[2] + v2[2]) / 3.0 - mc[2],
            ];
            if fn_v[0] * mid[0] + fn_v[1] * mid[1] + fn_v[2] * mid[2] > 0.0 {
                outward_pos += 1;
            }
        }
        if nf > 0 && (outward_pos as f64 / nf as f64) < 0.45 {
            let perm = Tensor::from_slice(&[0i64, 2, 1]).to_device(device);
            faces = faces.index_select(1, &perm).contiguous();
        }

        let mut has_child = vec![false; n_joints];
        for &p in &joint_parents {
            if p >= 0 {
                has_child[p as usize] = true;
            }
        }
        let core_vec: Vec<bool> = (0..n_joints)
            .map(|j| joint_parents[j] < 0 || has_child[j])
            .collect();
        let core_mask = Tensor::from_slice(&core_vec).to_device(device);

        Ok(Self {
            asset_id: meta.asset_id.clone(),
            vertices,
            faces,
            rest_local,
            rest_rotation,
            rest_scale,
            rest_translation,
            inverse_bind,
            skin_indices,
            skin_weights,
            joint_nodes,
            joint_parents,
            root_joints,
            level_nodes,
            level_parent_pos,
            original_node_order,
            joint_ancestors,
            rest_world,
            rest_joints,
            mesh_center,
            mesh_scale,
            rest_nocs,
            geometry_scale: (can.geometry_scale as f64).max(1e-6),
            geometry_faces: g_faces,
            geometry_bary: g_bary,
            core_mask,
        })
    }
}

pub fn fk_from_matrices(
    rig: &PreparedNocsRig,
    joint_rotations: &Tensor,          // [B, J, 3, 3]
    global_rotation: Option<&Tensor>,  // [B, 3, 3]
    global_translation: Option<&Tensor>, // [B, 3]
) -> (Tensor, Tensor) {
    let b = joint_rotations.size()[0];
    let j = rig.joint_nodes.size()[0];
    let dev = joint_rotations.device();
    let kind = joint_rotations.kind();

    let local_lin =
        rig.rest_rotation.unsqueeze(0).matmul(joint_rotations) * rig.rest_scale.unsqueeze(0).unsqueeze(2);
    let local_j = Tensor::zeros([b, j, 4, 4], (kind, dev));
    let _ = local_j.narrow(2, 0, 3).narrow(3, 0, 3).copy_(&local_lin);
    let _ = local_j
        .narrow(2, 0, 3)
        .select(3, 3)
        .copy_(&rig.rest_translation.unsqueeze(0).expand([b, j, 3], false));
    let _ = local_j.select(-2, 3).select(-1, 3).fill_(1.0);

    let n = rig.rest_local.size()[0];
    let mut local = rig.rest_local.unsqueeze(0).expand([b, n, 4, 4], false).copy();
    let _ = local.index_copy_(1, &rig.joint_nodes, &local_j);

    let mut levels: Vec<Tensor> = Vec::with_capacity(rig.level_nodes.len());
    for (d, nodes) in rig.level_nodes.iter().enumerate() {
        let mut m = local.index_select(1, nodes);
        if d > 0 {
            m = levels[d - 1]
                .index_select(1, &rig.level_parent_pos[d])
                .matmul(&m);
        }
        levels.push(m);
    }
    let mut world = Tensor::cat(&levels, 1).index_select(1, &rig.original_node_order);

    if global_rotation.is_some() || global_translation.is_some() {
        let gtf = Tensor::zeros([b, 4, 4], (kind, dev));
        if let Some(gr) = global_rotation {
            let _ = gtf.narrow(1, 0, 3).narrow(2, 0, 3).copy_(gr);
        } else {
            let _ = gtf
                .narrow(1, 0, 3)
                .narrow(2, 0, 3)
                .copy_(&Tensor::eye(3, (kind, dev)).unsqueeze(0).expand([b, 3, 3], false));
        }
        if let Some(gt) = global_translation {
            let _ = gtf.narrow(1, 0, 3).select(2, 3).copy_(gt);
        }
        let _ = gtf.select(-2, 3).select(-1, 3).fill_(1.0);
        world = gtf.unsqueeze(1).matmul(&world);
    }
    let joint_world = world.index_select(1, &rig.joint_nodes);
    (world, joint_world)
}

pub fn lbs_deform_points(
    joint_world: &Tensor,  // [B, J, 4, 4]
    inverse_bind: &Tensor, // [J, 4, 4]
    points: &Tensor,       // [P, 3] or [B, P, 3]
    skin_indices: &Tensor, // [P, K] or [B, P, K]
    skin_weights: &Tensor, // [P, K] or [B, P, K]
) -> Result<Tensor, String> {
    let b = joint_world.size()[0];
    let skin = joint_world.matmul(&inverse_bind.unsqueeze(0)).narrow(2, 0, 3); // [B, J, 3, 4]
    let can_fuse = joint_world.device().is_cuda()
        && !points.requires_grad()
        && !skin_weights.requires_grad()
        && skin.kind() == Kind::Float
        && points.kind() == Kind::Float
        && skin_weights.kind() == Kind::Float
        && skin_indices.kind() == Kind::Int64;
    if points.dim() == 2 {
        let p = points.size()[0];
        let k = skin_indices.size()[1];
        // Fast path: fused Blackwell CUDA LBS kernel expects 3D [B, V, 3], [B, V, L], [B, V, L]
        if can_fuse && k > 0 {
            let pts3 = points.unsqueeze(0).expand([b, p, 3], false);
            let idx3 = skin_indices.unsqueeze(0).expand([b, p, k], false);
            let w3 = skin_weights.unsqueeze(0).expand([b, p, k], false);
            return kernels::fused_lbs(&skin, &pts3, &idx3, &w3);
        }
        let chunk = 4096i64;
        let out = Tensor::empty([b, p, 3], (points.kind(), points.device()));
        let mut s = 0;
        while s < p {
            let e = (s + chunk).min(p);
            let idx = skin_indices.narrow(0, s, e - s);
            let w = skin_weights.narrow(0, s, e - s);
            let inf = skin.index_select(1, &idx.reshape([-1])).reshape([b, e - s, idx.size()[1], 3, 4]);
            let bl = (inf * w.unsqueeze(0).unsqueeze(-1).unsqueeze(-1))
                .sum_dim_intlist([2i64].as_slice(), false, None);
            let pts = points.narrow(0, s, e - s).unsqueeze(0).unsqueeze(-1);
            let def = bl.narrow(-1, 0, 3).matmul(&pts).squeeze_dim(-1) + bl.select(-1, 3);
            let _ = out.narrow(1, s, e - s).copy_(&def);
            s = e;
        }
        return Ok(out);
    }
    // Per-pose points [B, P, 3]
    if can_fuse && skin_indices.size()[2] > 0 {
        return kernels::fused_lbs(&skin, points, skin_indices, skin_weights);
    }
    let p = skin_indices.size()[1];
    let k = skin_indices.size()[2];
    let b_idx = Tensor::arange(b, (Kind::Int64, points.device()))
        .reshape([b, 1, 1])
        .expand([b, p, k], false);
    let flat_skin = skin.reshape([b * skin.size()[1], 3, 4]);
    let flat_idx = (b_idx * skin.size()[1] + skin_indices).reshape([-1]);
    let inf = flat_skin.index_select(0, &flat_idx).reshape([b, p, k, 3, 4]);
    let bl = (inf * skin_weights.unsqueeze(-1).unsqueeze(-1))
        .sum_dim_intlist([2i64].as_slice(), false, None);
    Ok(bl.narrow(-1, 0, 3).matmul(&points.unsqueeze(-1)).squeeze_dim(-1) + bl.select(-1, 3))
}

pub fn infer_global_translation(
    rig: &PreparedNocsRig,
    joint_rotations: &Tensor,
    global_rotation: &Tensor,
    target_joints_3d: &Tensor,
) -> Tensor {
    let (_, jw) = fk_from_matrices(rig, joint_rotations, Some(global_rotation), None);
    (target_joints_3d - jw.narrow(2, 0, 3).select(3, 3))
        .mean_dim([1i64].as_slice(), false, None)
}

pub fn sample_surface_anchors(rig: &PreparedNocsRig, posed_vertices: &Tensor) -> Tensor {
    let b = posed_vertices.size()[0];
    let s = rig.geometry_faces.size()[0];
    let tri_idx = rig
        .faces
        .to_kind(Kind::Int64)
        .index_select(0, &rig.geometry_faces); // [S, 3]
    let tri_v = posed_vertices
        .index_select(1, &tri_idx.reshape([-1]))
        .reshape([b, s, 3, 3]);
    (tri_v * rig.geometry_bary.unsqueeze(0).unsqueeze(-1))
        .sum_dim_intlist([2i64].as_slice(), false, None)
}

pub fn project_points(points: &Tensor, w2c: &Tensor, k: &Tensor) -> (Tensor, Tensor) {
    let cv = points.unsqueeze(1).matmul(&w2c.narrow(-2, 0, 3).narrow(-1, 0, 3).transpose(-1, -2))
        + w2c.narrow(-2, 0, 3).select(-1, 3).unsqueeze(-2);
    let z = cv.select(-1, 2);
    let img = cv.matmul(&k.transpose(-1, -2));
    let denom = z.where_self(&z.abs().gt(1e-6), &Tensor::ones_like(&z));
    let xy = img.narrow(-1, 0, 2) / denom.unsqueeze(-1);
    (xy, z)
}

pub struct RasterResult {
    pub nocs: Tensor,   // [B, C, 3, S, S]
    pub z_abs: Tensor,  // [B, C, 1, S, S]
    pub z_rel: Tensor,  // [B, C, 1, S, S]
    pub valid: Tensor,  // [B, C, 1, S, S]
    pub fg: Tensor,     // [B, C, 1, S, S]
}

#[allow(clippy::too_many_arguments)]
pub fn rasterize_front_nocs_depth(
    posed_vertices: &Tensor,
    rest_nocs: &Tensor,
    faces: &Tensor,
    w2c: &Tensor,
    k: &Tensor,
    res: &Tensor,
    near: &Tensor,
    far: &Tensor,
    mesh_scale: f64,
    out_size: i64,
    fg_mask: Option<&Tensor>,
    cull_backfaces: bool,
    depth_envelope_ratio: f64,
) -> Result<RasterResult, String> {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let bv = b * c;

    let (nocs_raw, z_abs, valid_f) = kernels::nocs_rasterize(
        posed_vertices,
        rest_nocs,
        faces,
        w2c,
        k,
        res,
        near,
        far,
        out_size,
        cull_backfaces,
    )?;

    let mut valid = valid_f.gt(0.5);
    let z_flat = z_abs.reshape([bv, 1, out_size, out_size]);
    let mut valid_flat = valid.reshape([bv, 1, out_size, out_size]);

    // 5x5 local depth-envelope filter (matches geometry.py exactly)
    if depth_envelope_ratio > 0.0 {
        let big = Tensor::full_like(&z_flat, 1e6);
        let z_for_min = z_flat.where_self(&valid_flat, &big);
        let local_min = -(-z_for_min).max_pool2d([5, 5], [1, 1], [2, 2], [1, 1], false);
        let env_ok = (&z_flat - local_min).le(depth_envelope_ratio * mesh_scale);
        valid_flat = valid_flat.logical_and(&env_ok);
    }

    let fg_out = if let Some(fgm) = fg_mask {
        let fg_r = fgm
            .reshape([bv, 1, fgm.size()[2], fgm.size()[3]])
            .to_kind(Kind::Float)
            .upsample_bilinear2d([out_size, out_size], false, None, None);
        valid_flat = valid_flat.logical_and(&fg_r.gt(0.5));
        fg_r.reshape([b, c, 1, out_size, out_size])
    } else {
        valid_flat.to_kind(Kind::Float).reshape([b, c, 1, out_size, out_size])
    };

    valid = valid_flat.reshape([b, c, 1, out_size, out_size]);
    let d_ref = (near + far) * 0.5;
    let z_rel_raw = ((&z_abs - d_ref.reshape([b, c, 1, 1, 1])) / mesh_scale.max(1e-4)).clamp(-4.0, 4.0);
    let zero_z = Tensor::zeros_like(&z_rel_raw);
    let zero_n = Tensor::zeros_like(&nocs_raw);
    let z_rel = z_rel_raw.where_self(&valid, &zero_z);
    let nocs = nocs_raw.where_self(&valid, &zero_n);

    Ok(RasterResult {
        nocs,
        z_abs,
        z_rel,
        valid: valid.to_kind(Kind::Float),
        fg: fg_out,
    })
}

/// Rasterize per-view shaded vertex RGB composited over `bg_rgb`, with optional 2x2 SSAA antialiasing.
/// Returns `(rgb [B, C, 3, S, S], fg [B, C, 1, S, S])` in `[0, 1]`.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_mesh_rgb(
    posed_vertices: &Tensor, // [B, V, 3]
    vertex_rgb: &Tensor,     // [B, C, V, 3]
    bg_rgb: &Tensor,         // [3]
    faces: &Tensor,          // [F, 3]
    w2c: &Tensor,            // [B, C, 4, 4]
    k: &Tensor,              // [B, C, 3, 3]
    res: &Tensor,            // [B, C, 2]
    near: &Tensor,           // [B, C]
    far: &Tensor,            // [B, C]
    out_size: i64,
    antialias: bool,
    cull_backfaces: bool,
) -> Result<(Tensor, Tensor), String> {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let scale = if antialias { 2i64 } else { 1i64 };
    let render_s = out_size * scale;
    let (rgb_hi, fg_hi) = kernels::nocs_rasterize_rgb(
        posed_vertices,
        vertex_rgb,
        bg_rgb,
        faces,
        w2c,
        k,
        res,
        near,
        far,
        render_s,
        cull_backfaces,
    )?;
    if scale > 1 {
        let bv = b * c;
        let rgb_ds = rgb_hi
            .reshape([bv, 3, render_s, render_s])
            .avg_pool2d([scale, scale], [scale, scale], [0, 0], false, true, None)
            .reshape([b, c, 3, out_size, out_size])
            .clamp(0.0, 1.0);
        let fg_ds = fg_hi
            .reshape([bv, 1, render_s, render_s])
            .avg_pool2d([scale, scale], [scale, scale], [0, 0], false, true, None)
            .reshape([b, c, 1, out_size, out_size])
            .clamp(0.0, 1.0);
        Ok((rgb_ds, fg_ds))
    } else {
        Ok((rgb_hi.clamp(0.0, 1.0), fg_hi.clamp(0.0, 1.0)))
    }
}

pub fn fill_canonical_patch_geometry(
    nocs_hi: &Tensor,  // [B, C, 3, H, W]
    z_rel_hi: &Tensor, // [B, C, 1, H, W]
    valid_hi: &Tensor, // [B, C, 1, H, W]
    grid_size: i64,
    fill_steps: usize,
) -> (Tensor, Tensor, Tensor) {
    let _ng = tch::no_grad_guard();
    let s = nocs_hi.size();
    let (b, c, h, w) = (s[0], s[1], s[3], s[4]);
    let bv = b * c;
    let v = valid_hi.reshape([bv, 1, h, w]).to_kind(Kind::Float);
    let feat = Tensor::cat(
        &[nocs_hi.reshape([bv, 3, h, w]), z_rel_hi.reshape([bv, 1, h, w])],
        1,
    ) * &v;
    let v_sum = v.adaptive_avg_pool2d([grid_size, grid_size]);
    let f_sum = feat.adaptive_avg_pool2d([grid_size, grid_size]);
    let mut has = v_sum.gt(1e-6).to_kind(Kind::Float);
    let mut out = f_sum / v_sum.clamp_min(1e-6);

    for _ in 0..fill_steps {
        let n_sum = (&out * &has).avg_pool2d([3, 3], [1, 1], [1, 1], false, true, None);
        let w_sum = has.avg_pool2d([3, 3], [1, 1], [1, 1], false, true, None);
        let filled = n_sum / w_sum.clamp_min(1e-6);
        let newly = has.lt(0.5).logical_and(&w_sum.gt(1e-6));
        out = filled.where_self(&newly, &out);
        has = Tensor::ones_like(&has).where_self(&newly, &has);
    }
    out = out * &has;
    let nocs_p = out.narrow(1, 0, 3).reshape([b, c, 3, grid_size, grid_size]);
    let z_p = out.narrow(1, 3, 1).reshape([b, c, 1, grid_size, grid_size]);
    let m_p = has.reshape([b, c, 1, grid_size, grid_size]);
    (nocs_p, z_p, m_p)
}

pub fn compute_plucker_rays(w2c: &Tensor, k: &Tensor, res: &Tensor, grid_size: i64) -> Tensor {
    let _ng = tch::no_grad_guard();
    let b = w2c.size()[0];
    let c = w2c.size()[1];
    let dev = w2c.device();
    let kind = w2c.kind();

    let r_c = w2c.narrow(-2, 0, 3).narrow(-1, 0, 3);
    let t_c = w2c.narrow(-2, 0, 3).select(-1, 3);
    let r_c_inv = r_c.transpose(-1, -2);
    let t_c_inv = -r_c_inv.matmul(&t_c.unsqueeze(-1)).squeeze_dim(-1);

    let r_0 = r_c.narrow(1, 0, 1);
    let t_0 = t_c.narrow(1, 0, 1);
    let r_rel = r_0.matmul(&r_c_inv); // [B, C, 3, 3]
    let t_rel = r_0.matmul(&t_c_inv.unsqueeze(-1)).squeeze_dim(-1) + t_0; // [B, C, 3]

    let baseline = t_rel
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .amax([-1i64].as_slice(), true)
        .clamp_min(1e-3);
    let origins = t_rel / baseline.unsqueeze(-1); // [B, C, 3]

    let ys = (Tensor::arange(grid_size, (kind, dev)) + 0.5) / (grid_size as f64);
    let xs = (Tensor::arange(grid_size, (kind, dev)) + 0.5) / (grid_size as f64);
    let grid = Tensor::meshgrid_indexing(&[ys, xs], "ij");
    let yy = &grid[0];
    let xx = &grid[1];
    let u = xx.unsqueeze(0).unsqueeze(0) * res.select(-1, 0).unsqueeze(-1).unsqueeze(-1);
    let v = yy.unsqueeze(0).unsqueeze(0) * res.select(-1, 1).unsqueeze(-1).unsqueeze(-1);
    let ones = Tensor::ones_like(&u);
    let pix = Tensor::stack(&[&u, &v, &ones], -1); // [B, C, G, G, 3]

    let k_inv = Tensor::linalg_inv(k);
    let pix_flat = pix.reshape([b, c, grid_size * grid_size, 3]);
    let d_cam_raw = pix_flat.matmul(&k_inv.transpose(-1, -2));
    let d_cam = &d_cam_raw
        / d_cam_raw
            .linalg_norm(2.0, [-1i64].as_slice(), true, None)
            .clamp_min(1e-12);
    let dirs = d_cam
        .matmul(&r_rel.transpose(-1, -2))
        .reshape([b, c, grid_size, grid_size, 3]);
    let orig_exp = origins
        .unsqueeze(2)
        .unsqueeze(2)
        .expand_as(&dirs);
    let moments = orig_exp.linalg_cross(&dirs, -1);
    Tensor::cat(&[&dirs, &moments], -1)
        .permute([0, 1, 4, 2, 3])
        .contiguous()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct R8Metrics {
    pub pairs: f64,
    pub root_error_degrees: f64,
    pub root_identity_degrees: f64,
    pub nonroot_error_degrees: f64,
    pub nonroot_identity_degrees: f64,
    pub nonroot_joint_count: f64,
    pub core_error_degrees: f64,
    pub core_identity_degrees: f64,
    pub local_rotation_error_degrees: f64,
    pub identity_local_rotation_error_degrees: f64,
    pub normalized_joint_3d_error: f64,
    pub identity_normalized_joint_3d_error: f64,
    pub surface_anchor_error_normalized: f64,
    pub surface_anchor_error_world: f64,
    pub mean_joint_pixel_error: f64,
    pub pck1: f64,
    pub pck2: f64,
    pub pck5: f64,
    #[serde(default)]
    pub nocs_l1: f64,
    #[serde(default)]
    pub z_l1: f64,
    #[serde(default)]
    pub fg_iou: f64,
}

fn polar_orthonormal_3x3(q: &Tensor) -> Tensor {
    let (u, _, v) = q.svd(false, true);
    let vt = v.transpose(-1, -2);
    let q0 = u.matmul(&vt);
    if Tensor::linalg_det(&q0).double_value(&[]) < 0.0 {
        let u_fix = u.copy();
        let last_col = -u_fix.select(1, 2);
        let _ = u_fix.select(1, 2).copy_(&last_col);
        u_fix.matmul(&vt)
    } else {
        q0
    }
}

/// Exact R8-compatible validation/test metrics for one asset batch (matches `geometry.py:592-693`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_r8_metrics(
    rig: &PreparedNocsRig,
    pred_joint_rot: &Tensor,           // [B, J, 3, 3]
    pred_global_trans: &Tensor,        // [B, 3]
    gt_joint_rot: &Tensor,             // [B, J, 3, 3]
    gt_global_rot: &Tensor,            // [B, 3, 3]
    gt_joints_3d: &Tensor,             // [B, J, 3]
    gt_anchors_3d: &Tensor,            // [B, S, 3]
    gt_joints_2d: &Tensor,             // [B, C, J, 2]
    annotated: &Tensor,                // [B, C, J] bool
    in_frame: &Tensor,                 // [B, C, J] bool
    w2c: &Tensor,                      // [B, C, 4, 4]
    k: &Tensor,                        // [B, C, 3, 3]
    res: &Tensor,                      // [B, C, 2]
    near: &Tensor,                     // [B, C]
    far: &Tensor,                      // [B, C]
    pred_global_rot: Option<&Tensor>,  // [B, 3, 3]
) -> Result<R8Metrics, String> {
    let _ng = tch::no_grad_guard();
    let s = pred_joint_rot.size();
    let (b, j) = (s[0], s[1]);
    let dev = pred_joint_rot.device();
    let kind = pred_joint_rot.kind();
    let eye3 = Tensor::eye(3, (kind, dev));
    let eye3_b = eye3.unsqueeze(0).expand([b, 3, 3], false);
    let p_grot = match pred_global_rot {
        Some(gr) => gr.shallow_clone(),
        None => eye3_b.shallow_clone(),
    };

    // Fold global rotation onto root joint for R8-equivalent geodesic reporting
    let eff_pred_rot = pred_joint_rot.copy();
    if rig.root_joints.len() == 1 {
        let r_idx = rig.root_joints[0] as i64;
        let r_node = rig.joint_nodes.int64_value(&[r_idx]);
        let q0_raw = rig.rest_world.select(0, r_node).narrow(0, 0, 3).narrow(1, 0, 3);
        let q0 = polar_orthonormal_3x3(&q0_raw);
        let folded = q0
            .transpose(0, 1)
            .unsqueeze(0)
            .matmul(&p_grot)
            .matmul(&q0.unsqueeze(0))
            .matmul(&pred_joint_rot.select(1, r_idx));
        let _ = eff_pred_rot.select(1, r_idx).copy_(&folded);
    }

    let eff_gt_rot = gt_joint_rot.copy();
    if rig.root_joints.len() == 1
        && geodesic_degrees(gt_global_rot, &eye3_b).amax(&[0i64], false).double_value(&[]) > 1e-3
    {
        let r_idx = rig.root_joints[0] as i64;
        let r_node = rig.joint_nodes.int64_value(&[r_idx]);
        let q0_raw = rig.rest_world.select(0, r_node).narrow(0, 0, 3).narrow(1, 0, 3);
        let q0 = polar_orthonormal_3x3(&q0_raw);
        let folded = q0
            .transpose(0, 1)
            .unsqueeze(0)
            .matmul(gt_global_rot)
            .matmul(&q0.unsqueeze(0))
            .matmul(&gt_joint_rot.select(1, r_idx));
        let _ = eff_gt_rot.select(1, r_idx).copy_(&folded);
    }

    let rot_err = geodesic_degrees(&eff_pred_rot, &eff_gt_rot); // [B, J]
    let id_err = geodesic_degrees(
        &eye3.unsqueeze(0).unsqueeze(0).expand([b, j, 3, 3], false),
        &eff_gt_rot,
    ); // [B, J]

    let mut root_vec = vec![false; j as usize];
    for &r in &rig.root_joints {
        root_vec[r] = true;
    }
    let root_idx_vec: Vec<i64> = root_vec
        .iter()
        .enumerate()
        .filter_map(|(i, &is_r)| is_r.then_some(i as i64))
        .collect();
    let nonroot_idx_vec: Vec<i64> = root_vec
        .iter()
        .enumerate()
        .filter_map(|(i, &is_r)| (!is_r).then_some(i as i64))
        .collect();

    let (_, pred_jw) = fk_from_matrices(rig, pred_joint_rot, Some(&p_grot), Some(pred_global_trans));
    let pred_j3d = pred_jw.narrow(2, 0, 3).select(3, 3); // [B, J, 3]
    let pred_verts = lbs_deform_points(
        &pred_jw,
        &rig.inverse_bind,
        &rig.vertices,
        &rig.skin_indices,
        &rig.skin_weights,
    )?;
    let pred_anchors = sample_surface_anchors(rig, &pred_verts);

    let j3d_err = (&pred_j3d - gt_joints_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);
    let id_j3d_err = (rig.rest_joints.unsqueeze(0) - gt_joints_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);
    let anc_err = (&pred_anchors - gt_anchors_3d)
        .linalg_norm(2.0, [-1i64].as_slice(), false, None)
        .mean_dim([-1i64].as_slice(), false, None);

    let (xy, depth) = project_points(&pred_j3d, w2c, k);
    let eligible = annotated.logical_and(in_frame);
    let px_dist = (&xy - gt_joints_2d).linalg_norm(2.0, [-1i64].as_slice(), false, None);
    let valid = px_dist
        .isfinite()
        .logical_and(&depth.gt_tensor(&near.unsqueeze(-1)))
        .logical_and(&depth.lt_tensor(&far.unsqueeze(-1)));
    let inf_t = Tensor::full_like(&px_dist, f64::INFINITY);
    let px_dist_valid = px_dist.where_self(&valid, &inf_t);
    let norm_px = px_dist_valid / res.amax([-1i64].as_slice(), false).unsqueeze(-1);

    let elig_f = eligible
        .to_kind(Kind::Float)
        .sum(Kind::Float)
        .clamp_min(1.0)
        .double_value(&[]);
    let finite_elig = eligible.logical_and(&px_dist.isfinite());
    let mean_px = if finite_elig.any().int64_value(&[]) != 0 {
        px_dist
            .masked_select(&finite_elig)
            .mean(Kind::Float)
            .double_value(&[])
    } else {
        f64::NAN
    };

    let (root_err, root_id) = if !root_idx_vec.is_empty() {
        let idx = Tensor::from_slice(&root_idx_vec).to_device(dev);
        (
            rot_err.index_select(1, &idx).mean(Kind::Float).double_value(&[]),
            id_err.index_select(1, &idx).mean(Kind::Float).double_value(&[]),
        )
    } else {
        (0.0, 0.0)
    };
    let (nonroot_err, nonroot_id) = if !nonroot_idx_vec.is_empty() {
        let idx = Tensor::from_slice(&nonroot_idx_vec).to_device(dev);
        (
            rot_err.index_select(1, &idx).mean(Kind::Float).double_value(&[]),
            id_err.index_select(1, &idx).mean(Kind::Float).double_value(&[]),
        )
    } else {
        (0.0, 0.0)
    };
    let core_idx = rig.core_mask.nonzero().squeeze_dim(-1);
    let (core_err, core_id) = if core_idx.numel() > 0 {
        (
            rot_err.index_select(1, &core_idx).mean(Kind::Float).double_value(&[]),
            id_err.index_select(1, &core_idx).mean(Kind::Float).double_value(&[]),
        )
    } else {
        (0.0, 0.0)
    };

    let pck = |thresh: f64| -> f64 {
        norm_px
            .le(thresh)
            .logical_and(&eligible)
            .to_kind(Kind::Float)
            .sum(Kind::Float)
            .double_value(&[])
            / elig_f
    };

    Ok(R8Metrics {
        pairs: b as f64,
        root_error_degrees: root_err,
        root_identity_degrees: root_id,
        nonroot_error_degrees: nonroot_err,
        nonroot_identity_degrees: nonroot_id,
        nonroot_joint_count: nonroot_idx_vec.len() as f64,
        core_error_degrees: core_err,
        core_identity_degrees: core_id,
        local_rotation_error_degrees: rot_err.mean(Kind::Float).double_value(&[]),
        identity_local_rotation_error_degrees: id_err.mean(Kind::Float).double_value(&[]),
        normalized_joint_3d_error: (&j3d_err / rig.geometry_scale).mean(Kind::Float).double_value(&[]),
        identity_normalized_joint_3d_error: (&id_j3d_err / rig.geometry_scale)
            .mean(Kind::Float)
            .double_value(&[]),
        surface_anchor_error_normalized: (&anc_err / rig.geometry_scale)
            .mean(Kind::Float)
            .double_value(&[]),
        surface_anchor_error_world: anc_err.mean(Kind::Float).double_value(&[]),
        mean_joint_pixel_error: mean_px,
        pck1: pck(0.01),
        pck2: pck(0.02),
        pck5: pck(0.05),
        nocs_l1: 0.0,
        z_l1: 0.0,
        fg_iou: 0.0,
    })
}
