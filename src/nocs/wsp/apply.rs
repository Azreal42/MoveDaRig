//! Per-operation WSP tensor edits, change accounting, and checkpoint application.

use super::spec::{
    WspAppliedEdit, WspApplyReport, WspSkippedEdit, WspTensorChange, factor_vec, flatten_json_f64,
    fnmatch_case, indices_list, load_wsp_script, resolve_module_prefixes, resolve_targets,
    state_dict_sha256, target_patterns,
};
use crate::nocs::io as ckpt_io;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use tch::{Kind, Tensor};

fn scale_indices_dim(t: &Tensor, dim: i64, idxs: &[i64], factors: &[f64]) -> Tensor {
    let orig_kind = t.kind();
    let dev = t.device();
    let t64 = t.to_kind(Kind::Double).copy();
    for (&idx, &fac) in idxs.iter().zip(factors.iter()) {
        let mut sl = t64.select(dim, idx);
        let _ = sl.copy_(&(&sl * fac));
    }
    t64.to_kind(orig_kind).to_device(dev)
}

fn add_indices_dim(t: &Tensor, dim: i64, idxs: &[i64], deltas: &[f64]) -> Tensor {
    let orig_kind = t.kind();
    let dev = t.device();
    let t64 = t.to_kind(Kind::Double).copy();
    for (&idx, &d) in idxs.iter().zip(deltas.iter()) {
        let mut sl = t64.select(dim, idx);
        let _ = sl.copy_(&(&sl + d));
    }
    t64.to_kind(orig_kind).to_device(dev)
}

fn apply_scale_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let target = edit.get("target").ok_or("scale missing 'target'")?;
    let keys = resolve_targets(out, target, None)?;
    let factor = edit
        .get("factor")
        .and_then(Value::as_f64)
        .ok_or("scale missing numeric 'factor'")?;
    let idxs_spec = edit.get("indices").filter(|v| !v.is_null());
    let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
    let mut touched = Vec::with_capacity(keys.len());
    for k in keys {
        let t = out.get(&k).unwrap().shallow_clone();
        let updated = if idxs_spec.is_none() {
            (t.to_kind(Kind::Double) * factor).to_kind(t.kind())
        } else {
            let d_norm = if dim < 0 { t.dim() as i64 + dim } else { dim };
            let idxs = indices_list(idxs_spec, t.size()[d_norm as usize])?;
            let facs = vec![factor; idxs.len()];
            scale_indices_dim(&t, d_norm, &idxs, &facs)
        };
        out.insert(k.clone(), updated);
        touched.push(k);
    }
    Ok(touched)
}

fn apply_add_edit(out: &mut BTreeMap<String, Tensor>, edit: &Value) -> Result<Vec<String>, String> {
    let target = edit.get("target").ok_or("add missing 'target'")?;
    let keys = resolve_targets(out, target, None)?;
    let val = edit.get("value").ok_or("add missing 'value'")?;
    let idxs_spec = edit.get("indices").filter(|v| !v.is_null());
    let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
    let mut touched = Vec::with_capacity(keys.len());
    for k in keys {
        let t = out.get(&k).unwrap().shallow_clone();
        let updated = if idxs_spec.is_none() {
            if let Some(f) = val.as_f64() {
                (t.to_kind(Kind::Double) + f).to_kind(t.kind())
            } else {
                let mut flat = Vec::new();
                flatten_json_f64(val, &mut flat)?;
                let v_t = Tensor::from_slice(&flat)
                    .reshape(&t.size())
                    .to_device(t.device());
                (t.to_kind(Kind::Double) + v_t).to_kind(t.kind())
            }
        } else {
            let d_norm = if dim < 0 { t.dim() as i64 + dim } else { dim };
            let idxs = indices_list(idxs_spec, t.size()[d_norm as usize])?;
            let deltas = factor_vec(val, idxs.len())?;
            add_indices_dim(&t, d_norm, &idxs, &deltas)
        };
        out.insert(k.clone(), updated);
        touched.push(k);
    }
    Ok(touched)
}

fn apply_bias_add_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let target = edit.get("target").ok_or("bias_add missing 'target'")?;
    let keys = resolve_targets(out, target, Some(".bias"))?;
    let val = edit.get("value").ok_or("bias_add missing 'value'")?;
    let ch_spec = edit.get("channels");
    let mut touched = Vec::with_capacity(keys.len());
    for k in keys {
        let t = out.get(&k).unwrap().shallow_clone();
        if t.dim() != 1 {
            return Err(format!(
                "bias_add target '{k}' must be 1D, got {:?}",
                t.size()
            ));
        }
        let idxs = indices_list(ch_spec, t.size()[0])?;
        let deltas = factor_vec(val, idxs.len())?;
        let updated = add_indices_dim(&t, 0, &idxs, &deltas);
        out.insert(k.clone(), updated);
        touched.push(k);
    }
    Ok(touched)
}

fn apply_channel_scale_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let target = edit.get("target").ok_or("channel_scale missing 'target'")?;
    let ch_spec = edit.get("channels");
    let factor_v = edit.get("factor").ok_or("channel_scale missing 'factor'")?;
    let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
    let include_bias = edit
        .get("include_bias")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let patterns = target_patterns(target)?;
    let direct_ok = patterns
        .iter()
        .all(|p| out.contains_key(p) || out.keys().any(|k| fnmatch_case(k, p)));
    let has_weight_child = patterns
        .iter()
        .any(|p| out.contains_key(&format!("{p}.weight")));
    let mut touched = Vec::new();
    if direct_ok && !has_weight_child {
        let keys = resolve_targets(out, target, None)?;
        for k in keys {
            let t = out.get(&k).unwrap().shallow_clone();
            let d_norm = if dim < 0 { t.dim() as i64 + dim } else { dim };
            let idxs = indices_list(ch_spec, t.size()[d_norm as usize])?;
            let facs = factor_vec(factor_v, idxs.len())?;
            let updated = scale_indices_dim(&t, d_norm, &idxs, &facs);
            out.insert(k.clone(), updated);
            touched.push(k);
        }
    } else {
        let prefixes = resolve_module_prefixes(out, target, "weight")?;
        for pref in prefixes {
            let wk = format!("{pref}.weight");
            let w = out.get(&wk).unwrap().shallow_clone();
            let d_norm = if dim < 0 { w.dim() as i64 + dim } else { dim };
            let idxs = indices_list(ch_spec, w.size()[d_norm as usize])?;
            let facs = factor_vec(factor_v, idxs.len())?;
            out.insert(wk.clone(), scale_indices_dim(&w, d_norm, &idxs, &facs));
            touched.push(wk);
            let bk = format!("{pref}.bias");
            if include_bias && d_norm == 0 {
                if let Some(b) = out.get(&bk).map(Tensor::shallow_clone) {
                    out.insert(bk.clone(), scale_indices_dim(&b, 0, &idxs, &facs));
                    touched.push(bk);
                }
            }
        }
    }
    Ok(touched)
}

fn apply_head_scale_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let target = edit.get("target").ok_or("head_scale missing 'target'")?;
    let prefixes = resolve_module_prefixes(out, target, "q_proj.weight")?;
    let num_heads = edit.get("num_heads").and_then(Value::as_i64).unwrap_or(6);
    let heads = indices_list(edit.get("heads"), num_heads)?;
    let proj = edit
        .get("proj")
        .and_then(Value::as_str)
        .unwrap_or("o")
        .to_ascii_lowercase();
    let factor = edit
        .get("factor")
        .and_then(Value::as_f64)
        .ok_or("head_scale missing numeric 'factor'")?;
    if !matches!(proj.as_str(), "q" | "k" | "v" | "o" | "qk") {
        return Err(format!("Unsupported head_scale proj='{proj}'"));
    }
    let mut touched = Vec::new();
    for pref in prefixes {
        let dim_tot = out.get(&format!("{pref}.q_proj.weight")).unwrap().size()[0];
        if dim_tot % num_heads != 0 {
            return Err(format!(
                "{pref} dim {dim_tot} not divisible by num_heads={num_heads}"
            ));
        }
        let hd = dim_tot / num_heads;
        let mut rows = Vec::new();
        for &h in &heads {
            for r in (h * hd)..((h + 1) * hd) {
                rows.push(r);
            }
        }
        if proj == "o" {
            let ok = format!("{pref}.o_proj.weight");
            let w = out.get(&ok).unwrap().shallow_clone();
            let facs = vec![factor; rows.len()];
            out.insert(ok.clone(), scale_indices_dim(&w, 1, &rows, &facs));
            touched.push(ok);
        } else {
            let sub_projs: &[&str] = if proj == "qk" {
                &["q", "k"]
            } else {
                &[proj.as_str()]
            };
            let sub_f = if proj == "qk" { factor.sqrt() } else { factor };
            let facs = vec![sub_f; rows.len()];
            for &sp in sub_projs {
                let wk = format!("{pref}.{sp}_proj.weight");
                let w = out.get(&wk).unwrap().shallow_clone();
                out.insert(wk.clone(), scale_indices_dim(&w, 0, &rows, &facs));
                touched.push(wk);
                let bk = format!("{pref}.{sp}_proj.bias");
                if let Some(b) = out.get(&bk).map(Tensor::shallow_clone) {
                    out.insert(bk.clone(), scale_indices_dim(&b, 0, &rows, &facs));
                    touched.push(bk);
                }
            }
        }
    }
    Ok(touched)
}

fn apply_qk_temp_scale_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let factor = edit
        .get("factor")
        .and_then(Value::as_f64)
        .ok_or("qk_temp_scale missing numeric 'factor'")?;
    if factor <= 0.0 {
        return Err(format!("qk_temp_scale factor must be > 0, got {factor}"));
    }
    let target = edit.get("target").ok_or("qk_temp_scale missing 'target'")?;
    let patterns = target_patterns(target)?;
    let mut touched = Vec::new();
    if patterns.len() == 1 && patterns[0] == "corr_log_temp" {
        let t = out
            .get("corr_log_temp")
            .ok_or("missing corr_log_temp")?
            .shallow_clone();
        let updated = (t.to_kind(Kind::Double) - factor.ln()).to_kind(t.kind());
        out.insert("corr_log_temp".into(), updated);
        touched.push("corr_log_temp".into());
        return Ok(touched);
    }

    let prefixes = resolve_module_prefixes(out, target, "q_proj.weight")?;
    let side = edit
        .get("side")
        .and_then(Value::as_str)
        .unwrap_or("q")
        .to_ascii_lowercase();
    if !matches!(side.as_str(), "q" | "k" | "qk") {
        return Err(format!(
            "qk_temp_scale side must be q, k, or qk, got '{side}'"
        ));
    }
    let num_heads = edit.get("num_heads").and_then(Value::as_i64).unwrap_or(6);
    let heads_spec = edit.get("heads").filter(|v| !v.is_null());
    for pref in prefixes {
        let dim_tot = out.get(&format!("{pref}.q_proj.weight")).unwrap().size()[0];
        let rows_opt = if heads_spec.is_some() {
            let hd = dim_tot / num_heads;
            let mut rows = Vec::new();
            for h in indices_list(heads_spec, num_heads)? {
                for r in (h * hd)..((h + 1) * hd) {
                    rows.push(r);
                }
            }
            Some(rows)
        } else {
            None
        };
        let sides: &[&str] = if side == "qk" {
            &["q", "k"]
        } else {
            &[side.as_str()]
        };
        let sub_f = if side == "qk" { factor.sqrt() } else { factor };
        for &sp in sides {
            let wk = format!("{pref}.{sp}_proj.weight");
            let w = out.get(&wk).unwrap().shallow_clone();
            let w_new = match &rows_opt {
                None => (w.to_kind(Kind::Double) * sub_f).to_kind(w.kind()),
                Some(rows) => {
                    let facs = vec![sub_f; rows.len()];
                    scale_indices_dim(&w, 0, rows, &facs)
                }
            };
            out.insert(wk.clone(), w_new);
            touched.push(wk);
            let bk = format!("{pref}.{sp}_proj.bias");
            if let Some(b) = out.get(&bk).map(Tensor::shallow_clone) {
                let b_new = match &rows_opt {
                    None => (b.to_kind(Kind::Double) * sub_f).to_kind(b.kind()),
                    Some(rows) => {
                        let facs = vec![sub_f; rows.len()];
                        scale_indices_dim(&b, 0, rows, &facs)
                    }
                };
                out.insert(bk.clone(), b_new);
                touched.push(bk);
            }
        }
    }
    Ok(touched)
}

fn apply_widen_edit(
    out: &mut BTreeMap<String, Tensor>,
    edit: &Value,
) -> Result<Vec<String>, String> {
    let extra = edit
        .get("extra_units")
        .and_then(Value::as_i64)
        .ok_or("widen requires integer 'extra_units'")?;
    if extra <= 0 {
        return Err("widen requires extra_units > 0".into());
    }
    let in_key = edit
        .get("in_weight")
        .and_then(Value::as_str)
        .ok_or("widen requires 'in_weight'")?
        .to_owned();
    let out_key = edit
        .get("out_weight")
        .and_then(Value::as_str)
        .ok_or("widen requires 'out_weight'")?
        .to_owned();
    let in_bias_key = match edit.get("in_bias").and_then(Value::as_str) {
        Some(s) => Some(s.to_owned()),
        None => in_key
            .strip_suffix(".weight")
            .map(|p| format!("{p}.bias"))
            .filter(|cand| out.contains_key(cand)),
    };

    let w_in = out
        .get(&in_key)
        .ok_or_else(|| format!("widen missing in_weight '{in_key}'"))?
        .shallow_clone();
    let w_out = out
        .get(&out_key)
        .ok_or_else(|| format!("widen missing out_weight '{out_key}'"))?
        .shallow_clone();
    let old_h = w_in.size()[0];
    if w_out.size()[1] != old_h {
        return Err(format!(
            "widen shape mismatch: {in_key}={:?} vs {out_key}={:?}",
            w_in.size(),
            w_out.size()
        ));
    }

    let mut pad_in_shape = w_in.size();
    pad_in_shape[0] = extra;
    let mut pad_out_shape = w_out.size();
    pad_out_shape[1] = extra;

    let mut pad_in = Tensor::zeros(&pad_in_shape, (w_in.kind(), w_in.device()));
    let mut pad_out = Tensor::zeros(&pad_out_shape, (w_out.kind(), w_out.device()));

    if let Some(v) = edit.get("in_weights_values").filter(|v| !v.is_null()) {
        let mut flat = Vec::new();
        flatten_json_f64(v, &mut flat)?;
        let expected: usize = pad_in_shape.iter().map(|&d| d as usize).product();
        if flat.len() != expected {
            return Err(format!(
                "in_weights_values numel {} != expected {expected}",
                flat.len()
            ));
        }
        pad_in = Tensor::from_slice(&flat)
            .reshape(&pad_in_shape)
            .to_kind(w_in.kind())
            .to_device(w_in.device());
    }
    if let Some(v) = edit.get("out_weights_values").filter(|v| !v.is_null()) {
        let mut flat = Vec::new();
        flatten_json_f64(v, &mut flat)?;
        let expected: usize = pad_out_shape.iter().map(|&d| d as usize).product();
        if flat.len() != expected {
            return Err(format!(
                "out_weights_values numel {} != expected {expected}",
                flat.len()
            ));
        }
        pad_out = Tensor::from_slice(&flat)
            .reshape(&pad_out_shape)
            .to_kind(w_out.kind())
            .to_device(w_out.device());
    }

    out.insert(
        in_key.clone(),
        Tensor::cat(&[&w_in, &pad_in], 0).contiguous(),
    );
    out.insert(
        out_key.clone(),
        Tensor::cat(&[&w_out, &pad_out], 1).contiguous(),
    );
    let mut touched = vec![in_key, out_key];

    if let Some(bk) = in_bias_key {
        if let Some(b_in) = out.get(&bk).map(Tensor::shallow_clone) {
            let mut pad_b = Tensor::zeros([extra], (b_in.kind(), b_in.device()));
            if let Some(v) = edit.get("in_bias_values").filter(|v| !v.is_null()) {
                let mut flat = Vec::new();
                flatten_json_f64(v, &mut flat)?;
                if flat.len() != extra as usize {
                    return Err(format!(
                        "in_bias_values len {} != expected {extra}",
                        flat.len()
                    ));
                }
                pad_b = Tensor::from_slice(&flat)
                    .to_kind(b_in.kind())
                    .to_device(b_in.device());
            }
            out.insert(bk.clone(), Tensor::cat(&[&b_in, &pad_b], 0).contiguous());
            touched.push(bk);
        }
    }
    Ok(touched)
}

fn summarize_tensor_changes(
    before: &BTreeMap<String, Tensor>,
    after: &BTreeMap<String, Tensor>,
) -> (i64, i64, BTreeMap<String, WspTensorChange>) {
    let mut edited_params = 0i64;
    let mut added_params = 0i64;
    let mut per_tensor_changes = BTreeMap::new();
    for (k, t_new) in after {
        match before.get(k) {
            None => {
                let n = t_new.numel() as i64;
                added_params += n;
                edited_params += n;
                per_tensor_changes.insert(
                    k.clone(),
                    WspTensorChange {
                        changed: n,
                        numel: Some(n),
                        added: Some(n),
                        max_abs_delta: None,
                        shape_before: None,
                        shape_after: Some(t_new.size()),
                    },
                );
            }
            Some(t_old) if t_new.size() != t_old.size() => {
                let n_added = (t_new.numel() as i64) - (t_old.numel() as i64);
                added_params += n_added.max(0);
                let mut tn_ov = t_new.shallow_clone();
                let mut to_ov = t_old.shallow_clone();
                for (d, (&a, &b)) in t_old.size().iter().zip(t_new.size().iter()).enumerate() {
                    let m = a.min(b);
                    tn_ov = tn_ov.narrow(d as i64, 0, m);
                    to_ov = to_ov.narrow(d as i64, 0, m);
                }
                let overlap_diff = tn_ov.ne_tensor(&to_ov).sum(Kind::Int64).int64_value(&[]);
                let new_nz = t_new.ne(0.0).sum(Kind::Int64).int64_value(&[])
                    - tn_ov.ne(0.0).sum(Kind::Int64).int64_value(&[]);
                let chg = overlap_diff + new_nz;
                edited_params += chg;
                per_tensor_changes.insert(
                    k.clone(),
                    WspTensorChange {
                        changed: chg,
                        numel: Some(t_new.numel() as i64),
                        added: Some(n_added),
                        max_abs_delta: None,
                        shape_before: Some(t_old.size()),
                        shape_after: Some(t_new.size()),
                    },
                );
            }
            Some(t_old) => {
                let chg = t_new.ne_tensor(t_old).sum(Kind::Int64).int64_value(&[]);
                if chg > 0 {
                    let max_abs = (t_new.to_kind(Kind::Float) - t_old.to_kind(Kind::Float))
                        .abs()
                        .max()
                        .double_value(&[]);
                    edited_params += chg;
                    per_tensor_changes.insert(
                        k.clone(),
                        WspTensorChange {
                            changed: chg,
                            numel: Some(t_new.numel() as i64),
                            added: None,
                            max_abs_delta: Some(max_abs),
                            shape_before: None,
                            shape_after: None,
                        },
                    );
                }
            }
        }
    }
    (edited_params, added_params, per_tensor_changes)
}

/// Deterministically apply a WSP JSON edit script to a `state_dict`.
pub fn apply_wsp_script(
    state_dict: &BTreeMap<String, Tensor>,
    script: &Value,
    verify_base_sha256: bool,
) -> Result<(BTreeMap<String, Tensor>, WspApplyReport), String> {
    let _ng = tch::no_grad_guard();
    let base_sha = state_dict_sha256(state_dict)?;
    if verify_base_sha256 {
        if let Some(expected) = script.get("base_checkpoint_sha256").and_then(Value::as_str) {
            if !expected.is_empty() && !expected.eq_ignore_ascii_case(&base_sha) {
                return Err(format!(
                    "Base checkpoint SHA-256 mismatch: expected {expected}, got {base_sha}"
                ));
            }
        }
    }

    let mut out: BTreeMap<String, Tensor> = state_dict
        .iter()
        .map(|(k, v)| (k.clone(), v.detach().copy()))
        .collect();
    let total_before: i64 = state_dict.values().map(|t| t.numel() as i64).sum();

    let mut applied_edits = Vec::new();
    let mut skipped_edits = Vec::new();
    let edits = script
        .get("edits")
        .and_then(Value::as_array)
        .ok_or("script['edits'] must be a list")?;

    for (idx, edit) in edits.iter().enumerate() {
        if !edit.is_object() {
            return Err(format!("Edit #{idx} must be a JSON object"));
        }
        let eid = edit
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("E{}", idx + 1));
        let op = edit
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let why = edit
            .get("why")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if why.is_empty() {
            return Err(format!(
                "Edit '{eid}' must include a non-empty 'why' rationale"
            ));
        }
        let enabled = edit.get("enabled").and_then(Value::as_bool).unwrap_or(true);
        if !enabled {
            skipped_edits.push(WspSkippedEdit {
                id: eid,
                op,
                why,
                enabled: false,
            });
            continue;
        }

        let touched = match op.as_str() {
            "scale" => apply_scale_edit(&mut out, edit)?,
            "add" => apply_add_edit(&mut out, edit)?,
            "bias_add" => apply_bias_add_edit(&mut out, edit)?,
            "channel_scale" => apply_channel_scale_edit(&mut out, edit)?,
            "head_scale" => apply_head_scale_edit(&mut out, edit)?,
            "qk_temp_scale" => apply_qk_temp_scale_edit(&mut out, edit)?,
            "widen" => apply_widen_edit(&mut out, edit)?,
            other => return Err(format!("Unsupported WSP edit op='{other}' in edit '{eid}'")),
        };

        let uniq: Vec<String> = touched
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        applied_edits.push(WspAppliedEdit {
            id: eid,
            op,
            why,
            tensors: uniq,
        });
    }

    let total_after: i64 = out.values().map(|t| t.numel() as i64).sum();
    let (edited_params, added_params, per_tensor_changes) =
        summarize_tensor_changes(state_dict, &out);
    let result_sha = state_dict_sha256(&out)?;
    let denom = total_after.max(1) as f64;

    let report = WspApplyReport {
        script_name: script
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("unnamed")
            .to_owned(),
        base_sha256: base_sha,
        result_sha256: result_sha,
        total_params_before: total_before,
        total_params_after: total_after,
        edited_params,
        added_params,
        edited_fraction: (edited_params as f64) / denom,
        applied_edits,
        skipped_edits,
        per_tensor_changes,
    };
    Ok((out, report))
}

/// Load a `.safetensors` checkpoint, apply a WSP JSON script deterministically, and write the output `.safetensors`.
pub fn apply_wsp_to_checkpoint_file(
    in_ckpt: &Path,
    script_path: &Path,
    out_ckpt: &Path,
    verify_base_sha256: bool,
) -> Result<WspApplyReport, String> {
    let sd = ckpt_io::read_safetensors(in_ckpt)?;
    let script = load_wsp_script(script_path)?;
    let (new_sd, report) = apply_wsp_script(&sd, &script, verify_base_sha256)?;
    if let Some(parent) = out_ckpt.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    if report.edited_params == 0 && report.added_params == 0 && in_ckpt.is_file() {
        std::fs::copy(in_ckpt, out_ckpt)
            .map_err(|e| format!("copy {} -> {}: {e}", in_ckpt.display(), out_ckpt.display()))?;
    } else {
        ckpt_io::write_safetensors(out_ckpt, &new_sd)?;
    }
    Ok(report)
}
