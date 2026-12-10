//! Canonical asset loading, paired-frame manifest parsing, WSP application, and prediction JSON serialization.

use super::super::{
    geometry::{
        CanonicalCpuData, PreparedNocsRig, RigMeta, compute_plucker_rays,
        fill_canonical_patch_geometry, rasterize_front_nocs_depth,
    },
    io::{normalize_imagenet, open_zip_mem, read_npz_array},
    model::NocsPoseNet,
    wsp::{WspApplyReport, apply_wsp_script, load_wsp_script},
};
use super::{
    VIEWS,
    camera::{camera_near_far, clamp_plucker_k, mirror_world_x_camera, needs_stereo_x_mirror},
    crops::load_rgb_tensor,
    pipeline::VideoInferResult,
};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use tch::{Device, Kind, Tensor};

fn resolve_relative(base_dir: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

pub struct CanonTokens {
    pub canon_rgb: Tensor,     // [1, C, 3, H, W] ImageNet-normalized
    pub canon_nocs: Tensor,    // [1, C, 3, G, G]
    pub canon_z_rel: Tensor,   // [1, C, 1, G, G]
    pub canon_mask: Tensor,    // [1, C, 1, G, G]
    pub canon_plucker: Tensor, // [1, C, 6, G, G]
}

pub struct MotionCanonical {
    pub doc: Value,
    pub rig: PreparedNocsRig,
    pub joint_names: Vec<String>,
    pub rig_signature: String,
    pub tokens: CanonTokens,
    pub mirrored: Option<CanonTokens>,
    pub canon_w2c: Tensor, // [1, 2, 4, 4]
    pub canon_k: Tensor,   // [1, 2, 3, 3]
    pub canon_res: Tensor, // [1, 2, 2]
    pub rgb_paths: [PathBuf; 2],
}

#[derive(Clone, Debug)]
pub struct CameraData {
    pub w2c: [f32; 16],
    pub k: [f32; 9],
    pub res: [f32; 2],
}

#[derive(Clone, Debug)]
pub struct FrameView {
    pub image: PathBuf,
    pub camera: CameraData,
}

#[derive(Clone, Debug)]
pub struct PairedFrame {
    pub id: String,
    pub motion: String,
    pub timestamp: f64,
    pub views: BTreeMap<String, FrameView>,
}

pub(super) fn parse_f32_flat(v: &Value, expected: usize, label: &str) -> Result<Vec<f32>, String> {
    fn rec(v: &Value, out: &mut Vec<f32>) -> Result<(), String> {
        if let Some(f) = v.as_f64() {
            out.push(f as f32);
            return Ok(());
        }
        if let Some(arr) = v.as_array() {
            for item in arr {
                rec(item, out)?;
            }
            return Ok(());
        }
        Err(format!("expected numeric value, got {v}"))
    }
    let mut out = Vec::with_capacity(expected);
    rec(v, &mut out)?;
    if out.len() != expected {
        return Err(format!(
            "{label}: expected {expected} floats, got {}",
            out.len()
        ));
    }
    Ok(out)
}

pub fn load_motion_canonical(
    canonical_json: &Path,
    img_size: i64,
    out_size: i64,
    device: Device,
) -> Result<MotionCanonical, String> {
    let _ng = tch::no_grad_guard();
    let base_dir = canonical_json.parent().unwrap_or_else(|| Path::new("."));
    let raw = std::fs::read_to_string(canonical_json)
        .map_err(|e| format!("read {}: {e}", canonical_json.display()))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", canonical_json.display()))?;
    let rig_meta_v = &doc["rig"];
    let asset_id = rig_meta_v["asset_id"]
        .as_str()
        .unwrap_or("motion-rig")
        .to_owned();
    let node_parents: Vec<i64> = rig_meta_v["node_parents"]
        .as_array()
        .ok_or("canonical.json missing rig.node_parents")?
        .iter()
        .map(|v| v.as_i64().unwrap_or(-1))
        .collect();
    let joint_nodes: Vec<i64> = rig_meta_v["joint_nodes"]
        .as_array()
        .ok_or("canonical.json missing rig.joint_nodes")?
        .iter()
        .map(|v| v.as_i64().unwrap_or(0))
        .collect();
    let joint_names: Vec<String> = rig_meta_v["joint_names"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_str().unwrap_or("").to_owned())
                .collect()
        })
        .unwrap_or_default();
    let rig_signature = doc["rig_signature"].as_str().unwrap_or("").to_owned();

    let npz_raw = doc["arrays"]["path"]
        .as_str()
        .ok_or("canonical.json missing arrays.path")?;
    let npz_path = resolve_relative(base_dir, npz_raw);
    let mut z = open_zip_mem(&npz_path)?;
    let mut scratch = Vec::with_capacity(256 * 1024);
    let verts_arr = read_npz_array(&mut z, "vertices", &mut scratch)?;
    let faces_arr = read_npz_array(&mut z, "faces", &mut scratch)?;
    let rest_local_arr = read_npz_array(&mut z, "rest_local", &mut scratch)?;
    let inv_bind_arr = read_npz_array(&mut z, "inverse_bind", &mut scratch)?;
    let skin_idx_arr = read_npz_array(&mut z, "skin_indices", &mut scratch)?;
    let skin_w_arr = read_npz_array(&mut z, "skin_weights", &mut scratch)?;

    let verts = verts_arr.to_f32_vec();
    let num_verts = verts_arr.shape[0] as i64;
    let faces = faces_arr.to_i32_vec();
    let num_faces = faces_arr.shape[0] as i64;
    let num_nodes = rest_local_arr.shape[0] as i64;
    let num_joints = inv_bind_arr.shape[0] as i64;
    let skin_k = *skin_idx_arr.shape.get(1).unwrap_or(&1) as i64;

    let mut vmin = [f32::INFINITY; 3];
    let mut vmax = [f32::NEG_INFINITY; 3];
    for v in 0..(num_verts as usize) {
        for c in 0..3 {
            let x = verts[v * 3 + c];
            if x < vmin[c] {
                vmin[c] = x;
            }
            if x > vmax[c] {
                vmax[c] = x;
            }
        }
    }
    let g_scale =
        ((vmax[0] - vmin[0]).powi(2) + (vmax[1] - vmin[1]).powi(2) + (vmax[2] - vmin[2]).powi(2))
            .sqrt()
            .max(1e-4);

    let mut c_w2c_v = Vec::with_capacity(32);
    let mut c_k_v = Vec::with_capacity(18);
    let mut c_res_v = Vec::with_capacity(4);
    for v in VIEWS {
        c_w2c_v.extend(parse_f32_flat(
            &doc["cameras"][v]["world_to_camera_cv"],
            16,
            "canonical w2c",
        )?);
        c_k_v.extend(parse_f32_flat(
            &doc["cameras"][v]["intrinsics"],
            9,
            "canonical K",
        )?);
        c_res_v.extend(parse_f32_flat(
            &doc["cameras"][v]["resolution"],
            2,
            "canonical res",
        )?);
    }

    let can_data = CanonicalCpuData {
        vertices: verts,
        num_verts,
        faces,
        num_faces,
        rest_local: rest_local_arr.to_f32_vec(),
        num_nodes,
        inverse_bind: inv_bind_arr.to_f32_vec(),
        num_joints,
        skin_indices: skin_idx_arr.to_i64_vec(),
        skin_weights: skin_w_arr.to_f32_vec(),
        skin_k,
        geometry_faces: (0..num_faces).collect(),
        geometry_bary: vec![1.0f32 / 3.0; (num_faces as usize) * 3],
        num_anchors: num_faces,
        geometry_scale: g_scale,
        c_w2c: c_w2c_v.clone(),
        c_k: c_k_v.clone(),
        c_res: c_res_v.clone(),
        c_near: vec![0.1, 0.1],
        c_far: vec![20.0, 20.0],
    };
    let meta = RigMeta {
        asset_id,
        node_parents,
        joint_nodes,
    };
    let rig = PreparedNocsRig::from_canonical(&can_data, &meta, device)?;

    let c_w2c = Tensor::from_slice(&c_w2c_v)
        .reshape([1, 2, 4, 4])
        .to_device(device);
    let c_k = Tensor::from_slice(&c_k_v)
        .reshape([1, 2, 3, 3])
        .to_device(device);
    let c_res = Tensor::from_slice(&c_res_v)
        .reshape([1, 2, 2])
        .to_device(device);
    let (c_near, c_far) = camera_near_far(&c_w2c, &rig.mesh_center, rig.mesh_scale);

    let grid_size = img_size / 16;
    let c_rast = rasterize_front_nocs_depth(
        &rig.vertices.unsqueeze(0),
        &rig.rest_nocs,
        &rig.faces,
        &c_w2c,
        &c_k,
        &c_res,
        &c_near,
        &c_far,
        rig.mesh_scale,
        out_size,
        None,
        true,
        0.35,
    )?;
    let (cn_p, cz_p, cm_p) =
        fill_canonical_patch_geometry(&c_rast.nocs, &c_rast.z_rel, &c_rast.valid, grid_size, 6);
    let c_plk = compute_plucker_rays(
        &c_w2c,
        &clamp_plucker_k(&c_k, &c_res, 2.5, 1.5),
        &c_res,
        grid_size,
    );

    let front_path = resolve_relative(
        base_dir,
        doc["rgb"]["front"]["path"]
            .as_str()
            .ok_or("canonical.json missing rgb.front.path")?,
    );
    let side_path = resolve_relative(
        base_dir,
        doc["rgb"]["side"]["path"]
            .as_str()
            .ok_or("canonical.json missing rgb.side.path")?,
    );
    let c_rgb_raw = Tensor::stack(
        &[
            load_rgb_tensor(&front_path, img_size, device)?,
            load_rgb_tensor(&side_path, img_size, device)?,
        ],
        0,
    )
    .unsqueeze(0);
    let c_rgb = normalize_imagenet(&c_rgb_raw);

    let mirrored = if needs_stereo_x_mirror(&c_w2c) {
        let (cm_w2c, cm_k) = mirror_world_x_camera(&c_w2c, &c_k, &c_res);
        let cn_mir = cn_p.flip([-1]).copy();
        let neg_x = -cn_mir.select(2, 0);
        let _ = cn_mir.select(2, 0).copy_(&neg_x);
        Some(CanonTokens {
            canon_rgb: c_rgb.flip([-1]).contiguous(),
            canon_nocs: cn_mir.contiguous(),
            canon_z_rel: cz_p.flip([-1]).contiguous(),
            canon_mask: cm_p.flip([-1]).contiguous(),
            canon_plucker: compute_plucker_rays(
                &cm_w2c,
                &clamp_plucker_k(&cm_k, &c_res, 2.5, 1.5),
                &c_res,
                grid_size,
            ),
        })
    } else {
        None
    };

    Ok(MotionCanonical {
        doc,
        rig,
        joint_names,
        rig_signature,
        tokens: CanonTokens {
            canon_rgb: c_rgb,
            canon_nocs: cn_p,
            canon_z_rel: cz_p,
            canon_mask: cm_p,
            canon_plucker: c_plk,
        },
        mirrored,
        canon_w2c: c_w2c,
        canon_k: c_k,
        canon_res: c_res,
        rgb_paths: [front_path, side_path],
    })
}

fn parse_camera_val(v: &Value) -> Result<CameraData, String> {
    let w2c_v = parse_f32_flat(&v["world_to_camera_cv"], 16, "camera.world_to_camera_cv")?;
    let k_v = parse_f32_flat(&v["intrinsics"], 9, "camera.intrinsics")?;
    let res_v = parse_f32_flat(&v["resolution"], 2, "camera.resolution")?;
    let mut w2c = [0.0f32; 16];
    let mut k = [0.0f32; 9];
    let mut res = [0.0f32; 2];
    w2c.copy_from_slice(&w2c_v);
    k.copy_from_slice(&k_v);
    res.copy_from_slice(&res_v);
    Ok(CameraData { w2c, k, res })
}

pub fn read_paired_frames(
    manifest_path: &Path,
    image_root: &Path,
) -> Result<Vec<PairedFrame>, String> {
    let raw = std::fs::read_to_string(manifest_path)
        .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
    let img_root = image_root;

    if let Some(arr) = doc.get("frames").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for f in arr {
            let mut views = BTreeMap::new();
            for v in VIEWS {
                if let Some(vv) = f["views"].get(v) {
                    let rel = vv["image"].as_str().ok_or("frame view missing image")?;
                    views.insert(
                        v.to_owned(),
                        FrameView {
                            image: img_root.join(rel),
                            camera: parse_camera_val(&vv["camera"])?,
                        },
                    );
                }
            }
            out.push(PairedFrame {
                id: f["id"].as_str().unwrap_or("").to_owned(),
                motion: f["motion"].as_str().unwrap_or("clip").to_owned(),
                timestamp: f["timestamp"].as_f64().unwrap_or(0.0),
                views,
            });
        }
        return Ok(out);
    }

    if let Some(records) = doc.get("records").and_then(Value::as_array) {
        let mut order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, PairedFrame> = BTreeMap::new();
        for rec in records {
            let fid = rec
                .get("frame_id")
                .or_else(|| rec.get("pose_id"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if !grouped.contains_key(&fid) {
                order.push(fid.clone());
                grouped.insert(
                    fid.clone(),
                    PairedFrame {
                        id: fid.clone(),
                        motion: rec["motion_family_id"]
                            .as_str()
                            .unwrap_or("clip")
                            .to_owned(),
                        timestamp: rec["timestamp_seconds"].as_f64().unwrap_or(0.0),
                        views: BTreeMap::new(),
                    },
                );
            }
            let v = rec["view"]
                .as_str()
                .ok_or("record missing view")?
                .to_owned();
            let rel = rec["image"].as_str().ok_or("record missing image")?;
            grouped.get_mut(&fid).unwrap().views.insert(
                v,
                FrameView {
                    image: img_root.join(rel),
                    camera: parse_camera_val(&rec["camera"])?,
                },
            );
        }
        return Ok(order
            .into_iter()
            .filter_map(|fid| grouped.remove(&fid))
            .collect());
    }

    Err(format!(
        "Manifest {} has neither 'frames' nor 'records'",
        manifest_path.display()
    ))
}

/// Apply a WSP JSON edit script directly onto a loaded `NocsPoseNet` in place.
pub fn apply_wsp_script_to_model(
    model: &mut NocsPoseNet,
    script_path: &Path,
    verify_base_sha256: bool,
) -> Result<WspApplyReport, String> {
    let script = load_wsp_script(script_path)?;
    let base_sd = model.state_dict();
    let (new_sd, report) = apply_wsp_script(&base_sd, &script, verify_base_sha256)?;
    model.load_state_dict_from_map(&new_sd, "")?;
    model.invalidate_caches();
    Ok(report)
}

fn tensor_to_flat_f32(t: &Tensor) -> Vec<f32> {
    Vec::try_from(
        t.detach()
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .reshape([-1]),
    )
    .unwrap_or_default()
}

/// Serialize a `VideoInferResult` into a compact JSON summary + optional per-frame pose arrays.
pub fn serialize_clip_predictions(
    canonical: &MotionCanonical,
    frames: &[PairedFrame],
    res: &VideoInferResult,
    include_arrays: bool,
) -> Value {
    let mut obj = serde_json::json!({
        "schema": "movedarig.video-predictions.v1",
        "asset_id": canonical.rig.asset_id,
        "rig_signature": canonical.rig_signature,
        "joint_names": canonical.joint_names,
        "frames": res.frames,
        "ms_per_frame": res.ms_per_frame,
        "elapsed_seconds": res.elapsed_seconds,
        "sil_iou_mean": res.sil_iou_mean,
        "sil_iou_p10": res.sil_iou_p10,
        "sil_iou_ge_05_count": res.sil_iou_ge_05_count,
        "rot_vel_deg_per_frame": res.rot_vel_deg_per_frame,
        "j3d_vel_cm_per_frame": res.j3d_vel_cm_per_frame,
        "max_bone_length_drift_mm": res.max_bone_length_drift_mm,
        "crop_zoom_diag": res.crop_zoom_diag,
        "loop_window": res.loop_window,
        "root_motion": res.root_motion,
    });
    if include_arrays {
        let t_out = res.frames;
        let j_n = canonical
            .joint_names
            .len()
            .max(res.joints_3d.size()[1] as usize);
        let frame_ids: Vec<&str> = frames.iter().take(t_out).map(|f| f.id.as_str()).collect();
        obj["frame_ids"] = serde_json::json!(frame_ids);
        obj["num_joints"] = serde_json::json!(j_n);
        obj["joints_3d_world_flat"] = serde_json::json!(tensor_to_flat_f32(&res.joints_3d));
        obj["global_trans_flat"] = serde_json::json!(tensor_to_flat_f32(&res.global_trans));
        obj["global_rot_flat"] = serde_json::json!(tensor_to_flat_f32(&res.global_rot));
        obj["joint_rot_flat"] = serde_json::json!(tensor_to_flat_f32(&res.joint_rot));
    }
    obj
}
