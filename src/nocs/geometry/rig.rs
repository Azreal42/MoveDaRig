//! GPU-prepared rig hierarchy, batched forward kinematics (FK), and linear blend skinning (LBS).

use crate::kernels;
use tch::{Device, Kind, Tensor};

#[derive(Clone)]
pub struct RigMeta {
    pub asset_id: String,
    pub node_parents: Vec<i64>,
    pub joint_nodes: Vec<i64>,
}

#[derive(Clone)]
pub struct CanonicalCpuData {
    pub vertices: Vec<f32>, // [V, 3]
    pub num_verts: i64,
    pub faces: Vec<i32>, // [F, 3]
    pub num_faces: i64,
    pub rest_local: Vec<f32>, // [N, 4, 4]
    pub num_nodes: i64,
    pub inverse_bind: Vec<f32>, // [J, 4, 4]
    pub num_joints: i64,
    pub skin_indices: Vec<i64>, // [V, K]
    pub skin_weights: Vec<f32>, // [V, K]
    pub skin_k: i64,
    pub geometry_faces: Vec<i64>, // [S]
    pub geometry_bary: Vec<f32>,  // [S, 3]
    pub num_anchors: i64,
    pub geometry_scale: f32,
    pub c_w2c: Vec<f32>,  // [2, 4, 4]
    pub c_k: Vec<f32>,    // [2, 3, 3]
    pub c_res: Vec<f32>,  // [2, 2]
    pub c_near: Vec<f32>, // [2]
    pub c_far: Vec<f32>,  // [2]
}

pub struct PreparedNocsRig {
    pub asset_id: String,
    pub vertices: Tensor,         // [V, 3]
    pub faces: Tensor,            // [F, 3] i32
    pub rest_local: Tensor,       // [N, 4, 4]
    pub rest_rotation: Tensor,    // [J, 3, 3]
    pub rest_scale: Tensor,       // [J, 3]
    pub rest_translation: Tensor, // [J, 3]
    pub inverse_bind: Tensor,     // [J, 4, 4]
    pub skin_indices: Tensor,     // [V, K] i64
    pub skin_weights: Tensor,     // [V, K] f32
    pub joint_nodes: Tensor,      // [J] i64
    pub joint_parents: Vec<i64>,
    pub root_joints: Vec<usize>,
    pub level_nodes: Vec<Tensor>,
    pub level_parent_pos: Vec<Tensor>,
    pub original_node_order: Tensor,
    pub joint_ancestors: Tensor, // [J, J] f32
    pub rest_world: Tensor,      // [N, 4, 4]
    pub rest_joints: Tensor,     // [J, 3]
    pub mesh_center: Tensor,     // [3]
    pub mesh_scale: f64,
    pub rest_nocs: Tensor, // [V, 3]
    pub geometry_scale: f64,
    pub geometry_faces: Tensor, // [S] i64
    pub geometry_bary: Tensor,  // [S, 3]
    pub core_mask: Tensor,      // [J] bool
}

fn compact_active_skin_lanes(
    can: &CanonicalCpuData,
    mut skin_indices: Tensor,
    mut skin_weights: Tensor,
    device: Device,
) -> (Tensor, Tensor) {
    let k_len = can.skin_k as usize;
    let mut active_cols = Vec::with_capacity(k_len);
    for c in 0..k_len {
        let active =
            (0..(can.num_verts as usize)).any(|v| can.skin_weights[v * k_len + c].abs() > 0.0);
        if active {
            active_cols.push(c as i64);
        }
    }
    if !active_cols.is_empty() && active_cols.len() < k_len {
        let idx_t = Tensor::from_slice(&active_cols).to_device(device);
        skin_indices = skin_indices.index_select(1, &idx_t).contiguous();
        skin_weights = skin_weights.index_select(1, &idx_t).contiguous();
    }
    (skin_indices, skin_weights)
}

fn build_bfs_levels(node_parents: &[i64], device: Device) -> (Vec<Tensor>, Vec<Tensor>, Tensor) {
    let n_nodes = node_parents.len();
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
        get_depth(u, node_parents, &mut depths);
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
                .map(|&u| pos_in_prev[node_parents[u] as usize])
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
    (level_nodes, level_parent_pos, original_node_order)
}

fn build_joint_hierarchy(meta: &RigMeta, device: Device) -> (Vec<i64>, Vec<usize>, Tensor, Tensor) {
    let n_nodes = meta.node_parents.len();
    let n_joints = meta.joint_nodes.len();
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
        joint_parents.push(if p >= 0 {
            node_to_joint[p as usize]
        } else {
            -1
        });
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

    (joint_parents, root_joints, joint_ancestors, core_mask)
}

fn normalize_mesh_and_winding(
    can: &CanonicalCpuData,
    vertices: &Tensor,
    mut faces: Tensor,
    device: Device,
) -> (Tensor, Tensor, f64, Tensor) {
    let mut vmin = [f32::INFINITY; 3];
    let mut vmax = [f32::NEG_INFINITY; 3];
    for v in 0..(can.num_verts as usize) {
        for k in 0..3 {
            let x = can.vertices[v * 3 + k];
            if x < vmin[k] {
                vmin[k] = x;
            }
            if x > vmax[k] {
                vmax[k] = x;
            }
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
    let rest_nocs = (vertices - mesh_center.unsqueeze(0)) / mesh_scale;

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
    (faces, mesh_center, mesh_scale, rest_nocs)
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
        let faces_raw = Tensor::from_slice(&can.faces)
            .reshape([can.num_faces, 3])
            .to_device(device);
        let rest_local = Tensor::from_slice(&can.rest_local)
            .reshape([can.num_nodes, 4, 4])
            .to_device(device);
        let inverse_bind = Tensor::from_slice(&can.inverse_bind)
            .reshape([can.num_joints, 4, 4])
            .to_device(device);
        let skin_indices_raw = Tensor::from_slice(&can.skin_indices)
            .reshape([can.num_verts, can.skin_k])
            .to_device(device);
        let skin_weights_raw = Tensor::from_slice(&can.skin_weights)
            .reshape([can.num_verts, can.skin_k])
            .to_device(device);
        let g_faces = Tensor::from_slice(&can.geometry_faces).to_device(device);
        let g_bary = Tensor::from_slice(&can.geometry_bary)
            .reshape([can.num_anchors, 3])
            .to_device(device);

        let (skin_indices, skin_weights) =
            compact_active_skin_lanes(can, skin_indices_raw, skin_weights_raw, device);
        let joint_nodes = Tensor::from_slice(&meta.joint_nodes).to_device(device);
        let (level_nodes, level_parent_pos, original_node_order) =
            build_bfs_levels(&meta.node_parents, device);
        let (joint_parents, root_joints, joint_ancestors, core_mask) =
            build_joint_hierarchy(meta, device);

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

        let (faces, mesh_center, mesh_scale, rest_nocs) =
            normalize_mesh_and_winding(can, &vertices, faces_raw, device);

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
    joint_rotations: &Tensor,            // [B, J, 3, 3]
    global_rotation: Option<&Tensor>,    // [B, 3, 3]
    global_translation: Option<&Tensor>, // [B, 3]
) -> (Tensor, Tensor) {
    let b = joint_rotations.size()[0];
    let j = rig.joint_nodes.size()[0];
    let dev = joint_rotations.device();
    let kind = joint_rotations.kind();

    let local_lin = rig.rest_rotation.unsqueeze(0).matmul(joint_rotations)
        * rig.rest_scale.unsqueeze(0).unsqueeze(2);
    let local_j = Tensor::zeros([b, j, 4, 4], (kind, dev));
    let _ = local_j.narrow(2, 0, 3).narrow(3, 0, 3).copy_(&local_lin);
    let _ = local_j
        .narrow(2, 0, 3)
        .select(3, 3)
        .copy_(&rig.rest_translation.unsqueeze(0).expand([b, j, 3], false));
    let _ = local_j.select(-2, 3).select(-1, 3).fill_(1.0);

    let n = rig.rest_local.size()[0];
    let mut local = rig
        .rest_local
        .unsqueeze(0)
        .expand([b, n, 4, 4], false)
        .copy();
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
            let _ = gtf.narrow(1, 0, 3).narrow(2, 0, 3).copy_(
                &Tensor::eye(3, (kind, dev))
                    .unsqueeze(0)
                    .expand([b, 3, 3], false),
            );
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
    let skin = joint_world
        .matmul(&inverse_bind.unsqueeze(0))
        .narrow(2, 0, 3); // [B, J, 3, 4]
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
            let inf =
                skin.index_select(1, &idx.reshape([-1]))
                    .reshape([b, e - s, idx.size()[1], 3, 4]);
            let bl = (inf * w.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)).sum_dim_intlist(
                [2i64].as_slice(),
                false,
                None,
            );
            let pts = points.narrow(0, s, e - s).unsqueeze(0).unsqueeze(-1);
            let def = bl.narrow(-1, 0, 3).matmul(&pts).squeeze_dim(-1) + bl.select(-1, 3);
            let _ = out.narrow(1, s, e - s).copy_(&def);
            s = e;
        }
        return Ok(out);
    }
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
    let inf = flat_skin
        .index_select(0, &flat_idx)
        .reshape([b, p, k, 3, 4]);
    let bl = (inf * skin_weights.unsqueeze(-1).unsqueeze(-1)).sum_dim_intlist(
        [2i64].as_slice(),
        false,
        None,
    );
    Ok(bl
        .narrow(-1, 0, 3)
        .matmul(&points.unsqueeze(-1))
        .squeeze_dim(-1)
        + bl.select(-1, 3))
}

pub fn infer_global_translation(
    rig: &PreparedNocsRig,
    joint_rotations: &Tensor,
    global_rotation: &Tensor,
    target_joints_3d: &Tensor,
) -> Tensor {
    let (_, jw) = fk_from_matrices(rig, joint_rotations, Some(global_rotation), None);
    (target_joints_3d - jw.narrow(2, 0, 3).select(3, 3)).mean_dim([1i64].as_slice(), false, None)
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
    (tri_v * rig.geometry_bary.unsqueeze(0).unsqueeze(-1)).sum_dim_intlist(
        [2i64].as_slice(),
        false,
        None,
    )
}
