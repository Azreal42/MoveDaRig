//! Deterministic Weight-Space Programming (WSP) JSON edit engine for `NocsPoseNet`.
//!
//! Supports `scale`, `add`, `bias_add`, `channel_scale`, `head_scale`, `qk_temp_scale`, and `widen`
//! (schema `autorig-dino.wsp-edit.v1`).

use super::io as ckpt_io;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    path::Path,
};
use tch::{Device, Kind, Tensor};

pub const WSP_SCHEMA_VERSION: &str = "autorig-dino.wsp-edit.v1";

pub const RAW_CHANNEL_NAMES: [&str; 7] = [
    "nocs_dx",
    "nocs_dy",
    "nocs_dz",
    "z_rel",
    "log_sigma_nocs",
    "log_sigma_z",
    "fg_logit",
];

fn kind_py_name(k: Kind) -> &'static str {
    match k {
        Kind::Float => "torch.float32",
        Kind::Double => "torch.float64",
        Kind::Half => "torch.float16",
        Kind::BFloat16 => "torch.bfloat16",
        Kind::Int64 => "torch.int64",
        Kind::Int => "torch.int32",
        Kind::Int16 => "torch.int16",
        Kind::Int8 => "torch.int8",
        Kind::Uint8 => "torch.uint8",
        Kind::Bool => "torch.bool",
        _ => "torch.unknown",
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

/// Compute the exact deterministic SHA-256 digest matching `wsp.py::state_dict_sha256`.
pub fn state_dict_sha256(sd: &BTreeMap<String, Tensor>) -> Result<String, String> {
    let mut h = Sha256::new();
    for (key, t_raw) in sd {
        let t = t_raw.detach().to_device(Device::Cpu).contiguous();
        h.update(key.as_bytes());
        h.update(b"\x00");
        h.update(kind_py_name(t.kind()).as_bytes());
        h.update(b"\x00");
        let shape_str = t
            .size()
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        h.update(shape_str.as_bytes());
        h.update(b"\x00");
        let numel = t.numel();
        if numel > 0 {
            let esz = t.kind().elt_size_in_bytes();
            let mut buf = vec![0u8; numel * esz];
            t.f_copy_data_u8(&mut buf, numel)
                .map_err(|e| format!("copy tensor bytes for '{key}': {e}"))?;
            h.update(&buf);
        }
        h.update(b"\n");
    }
    Ok(hex_lower(&h.finalize()))
}

/// Compute SHA-256 digest of a file on disk.
pub fn file_sha256(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex_lower(&h.finalize()))
}

/// Case-sensitive glob matcher matching Python `fnmatch.fnmatchcase` (`*`, `?`, `[abc]`, `[!abc]`).
fn fnmatch_case(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    fn rec(t: &[char], p: &[char], ti: usize, pi: usize, memo: &mut Vec<Vec<Option<bool>>>) -> bool {
        if let Some(v) = memo[ti][pi] {
            return v;
        }
        let ans = if pi == p.len() {
            ti == t.len()
        } else {
            match p[pi] {
                '*' => {
                    rec(t, p, ti, pi + 1, memo)
                        || (ti < t.len() && rec(t, p, ti + 1, pi, memo))
                }
                '?' => ti < t.len() && rec(t, p, ti + 1, pi + 1, memo),
                '[' => {
                    let mut j = pi + 1;
                    if j < p.len() && (p[j] == '!' || p[j] == '^') {
                        j += 1;
                    }
                    if j < p.len() && p[j] == ']' {
                        j += 1;
                    }
                    while j < p.len() && p[j] != ']' {
                        j += 1;
                    }
                    if j >= p.len() {
                        ti < t.len() && t[ti] == '[' && rec(t, p, ti + 1, pi + 1, memo)
                    } else if ti >= t.len() {
                        false
                    } else {
                        let neg = p[pi + 1] == '!' || p[pi + 1] == '^';
                        let start = if neg { pi + 2 } else { pi + 1 };
                        let ch = t[ti];
                        let mut matched = false;
                        let mut k = start;
                        while k < j {
                            if k + 2 < j && p[k + 1] == '-' {
                                if ch >= p[k] && ch <= p[k + 2] {
                                    matched = true;
                                }
                                k += 3;
                            } else {
                                if ch == p[k] {
                                    matched = true;
                                }
                                k += 1;
                            }
                        }
                        let ok = if neg { !matched } else { matched };
                        ok && rec(t, p, ti + 1, j + 1, memo)
                    }
                }
                c => ti < t.len() && t[ti] == c && rec(t, p, ti + 1, pi + 1, memo),
            }
        };
        memo[ti][pi] = Some(ans);
        ans
    }
    let mut memo = vec![vec![None; p.len() + 1]; t.len() + 1];
    rec(&t, &p, 0, 0, &mut memo)
}

fn has_glob(s: &str) -> bool {
    s.contains('*') || s.contains('?') || s.contains('[')
}

fn target_patterns(v: &Value) -> Result<Vec<String>, String> {
    if let Some(s) = v.as_str() {
        return Ok(vec![s.to_owned()]);
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| format!("WSP target array entry must be string, got {item}"))?;
            out.push(s.to_owned());
        }
        return Ok(out);
    }
    Err(format!("WSP target must be string or array of strings, got {v}"))
}

fn resolve_targets(
    sd: &BTreeMap<String, Tensor>,
    target: &Value,
    suffix: Option<&str>,
) -> Result<Vec<String>, String> {
    let patterns = target_patterns(target)?;
    let mut matched = Vec::new();
    let mut seen = BTreeSet::new();
    for pat in patterns {
        let full_pat = match suffix {
            Some(suf) if !pat.ends_with(suf) => format!("{pat}{suf}"),
            _ => pat,
        };
        let hits: Vec<String> = if has_glob(&full_pat) {
            sd.keys()
                .filter(|k| fnmatch_case(k, &full_pat))
                .cloned()
                .collect()
        } else if sd.contains_key(&full_pat) {
            vec![full_pat.clone()]
        } else {
            Vec::new()
        };
        if hits.is_empty() {
            return Err(format!(
                "WSP target pattern '{full_pat}' matched no keys in state_dict"
            ));
        }
        for k in hits {
            if seen.insert(k.clone()) {
                matched.push(k);
            }
        }
    }
    Ok(matched)
}

fn resolve_module_prefixes(
    sd: &BTreeMap<String, Tensor>,
    target: &Value,
    required_leaf: &str,
) -> Result<Vec<String>, String> {
    let patterns = target_patterns(target)?;
    let suffix = format!(".{required_leaf}");
    let all_prefixes: BTreeSet<String> = sd
        .keys()
        .filter_map(|k| k.strip_suffix(&suffix).map(str::to_owned))
        .collect();
    let mut matched = Vec::new();
    let mut seen = BTreeSet::new();
    for pat in patterns {
        let clean = pat.strip_suffix('.').unwrap_or(&pat);
        let hits: Vec<String> = if has_glob(clean) {
            all_prefixes
                .iter()
                .filter(|p| fnmatch_case(p, clean))
                .cloned()
                .collect()
        } else if all_prefixes.contains(clean) {
            vec![clean.to_owned()]
        } else {
            Vec::new()
        };
        if hits.is_empty() {
            return Err(format!(
                "WSP module pattern '{pat}' (requiring '{required_leaf}') matched no modules"
            ));
        }
        for p in hits {
            if seen.insert(p.clone()) {
                matched.push(p);
            }
        }
    }
    Ok(matched)
}

fn indices_list(spec: Option<&Value>, size: i64) -> Result<Vec<i64>, String> {
    let Some(v) = spec else {
        return Ok((0..size).collect());
    };
    if v.is_null() {
        return Ok((0..size).collect());
    }
    if let Some(raw) = v.as_i64() {
        let idx = if raw >= 0 { raw } else { size + raw };
        if idx < 0 || idx >= size {
            return Err(format!("Channel/index {raw} out of range for size {size}"));
        }
        return Ok(vec![idx]);
    }
    if let Some(s) = v.as_str() {
        if let Some(pos) = RAW_CHANNEL_NAMES.iter().position(|&n| n == s) {
            let idx = pos as i64;
            if idx >= size {
                return Err(format!("Channel '{s}' ({idx}) out of range for size {size}"));
            }
            return Ok(vec![idx]);
        }
        if s.contains(':') {
            let parts: Vec<&str> = s.split(':').collect();
            let start = if parts.first().copied().unwrap_or("").is_empty() {
                0
            } else {
                let x = parts[0]
                    .parse::<i64>()
                    .map_err(|e| format!("Invalid slice start in '{s}': {e}"))?;
                if x < 0 { (size + x).max(0) } else { x.min(size) }
            };
            let stop = if parts.get(1).copied().unwrap_or("").is_empty() {
                size
            } else {
                let x = parts[1]
                    .parse::<i64>()
                    .map_err(|e| format!("Invalid slice stop in '{s}': {e}"))?;
                if x < 0 { (size + x).max(0) } else { x.min(size) }
            };
            let step = if parts.get(2).copied().unwrap_or("").is_empty() {
                1
            } else {
                parts[2]
                    .parse::<i64>()
                    .map_err(|e| format!("Invalid slice step in '{s}': {e}"))?
            };
            if step <= 0 {
                return Err(format!("WSP slice step must be > 0, got '{s}'"));
            }
            let mut out = Vec::new();
            let mut cur = start;
            while cur < stop {
                out.push(cur);
                cur += step;
            }
            return Ok(out);
        }
        return Err(format!("Unrecognized index spec string '{s}'"));
    }
    if let Some(arr) = v.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for raw in arr {
            let idx = if let Some(s) = raw.as_str() {
                RAW_CHANNEL_NAMES
                    .iter()
                    .position(|&n| n == s)
                    .map(|p| p as i64)
                    .ok_or_else(|| format!("Unknown RAW_CHANNEL_NAMES '{s}'"))?
            } else if let Some(i) = raw.as_i64() {
                if i < 0 { size + i } else { i }
            } else {
                return Err(format!("Unsupported index element {raw}"));
            };
            if idx < 0 || idx >= size {
                return Err(format!("Channel/index {raw} out of range for size {size}"));
            }
            out.push(idx);
        }
        return Ok(out);
    }
    Err(format!("Unsupported indices spec {v}"))
}

fn factor_vec(val: &Value, count: usize) -> Result<Vec<f64>, String> {
    if let Some(f) = val.as_f64() {
        return Ok(vec![f; count]);
    }
    if let Some(arr) = val.as_array() {
        if arr.len() != count {
            return Err(format!("Expected {count} values, got {}", arr.len()));
        }
        let mut out = Vec::with_capacity(count);
        for x in arr {
            out.push(
                x.as_f64()
                    .ok_or_else(|| format!("Expected numeric value in array, got {x}"))?,
            );
        }
        return Ok(out);
    }
    Err(format!("Expected scalar or numeric array, got {val}"))
}

fn flatten_json_f64(val: &Value, out: &mut Vec<f64>) -> Result<(), String> {
    if let Some(f) = val.as_f64() {
        out.push(f);
        return Ok(());
    }
    if let Some(arr) = val.as_array() {
        for x in arr {
            flatten_json_f64(x, out)?;
        }
        return Ok(());
    }
    Err(format!("Expected nested numeric array, got {val}"))
}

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

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WspAppliedEdit {
    pub id: String,
    pub op: String,
    pub why: String,
    pub tensors: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WspSkippedEdit {
    pub id: String,
    pub op: String,
    pub why: String,
    pub enabled: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WspTensorChange {
    pub changed: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub numel: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub added: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_abs_delta: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_before: Option<Vec<i64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shape_after: Option<Vec<i64>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WspApplyReport {
    pub script_name: String,
    pub base_sha256: String,
    pub result_sha256: String,
    pub total_params_before: i64,
    pub total_params_after: i64,
    pub edited_params: i64,
    pub added_params: i64,
    pub edited_fraction: f64,
    pub applied_edits: Vec<WspAppliedEdit>,
    pub skipped_edits: Vec<WspSkippedEdit>,
    pub per_tensor_changes: BTreeMap<String, WspTensorChange>,
}

pub fn load_wsp_script(path: &Path) -> Result<Value, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("read WSP script {}: {e}", path.display()))?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse WSP script {}: {e}", path.display()))?;
    if !doc.is_object() {
        return Err("WSP script must be a JSON object".into());
    }
    if !doc.get("edits").map(Value::is_array).unwrap_or(false) {
        return Err("WSP script must contain an 'edits' list".into());
    }
    Ok(doc)
}

fn apply_widen_edit(out: &mut BTreeMap<String, Tensor>, edit: &Value) -> Result<Vec<String>, String> {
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

    out.insert(in_key.clone(), Tensor::cat(&[&w_in, &pad_in], 0).contiguous());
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
            return Err(format!("Edit '{eid}' must include a non-empty 'why' rationale"));
        }
        let enabled = edit
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if !enabled {
            skipped_edits.push(WspSkippedEdit {
                id: eid,
                op,
                why,
                enabled: false,
            });
            continue;
        }

        let mut touched: Vec<String> = Vec::new();
        match op.as_str() {
            "scale" => {
                let target = edit.get("target").ok_or("scale missing 'target'")?;
                let keys = resolve_targets(&out, target, None)?;
                let factor = edit
                    .get("factor")
                    .and_then(Value::as_f64)
                    .ok_or("scale missing numeric 'factor'")?;
                let idxs_spec = edit.get("indices").filter(|v| !v.is_null());
                let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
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
            }
            "add" => {
                let target = edit.get("target").ok_or("add missing 'target'")?;
                let keys = resolve_targets(&out, target, None)?;
                let val = edit.get("value").ok_or("add missing 'value'")?;
                let idxs_spec = edit.get("indices").filter(|v| !v.is_null());
                let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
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
            }
            "bias_add" => {
                let target = edit.get("target").ok_or("bias_add missing 'target'")?;
                let keys = resolve_targets(&out, target, Some(".bias"))?;
                let val = edit.get("value").ok_or("bias_add missing 'value'")?;
                let ch_spec = edit.get("channels");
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
            }
            "channel_scale" => {
                let target = edit.get("target").ok_or("channel_scale missing 'target'")?;
                let ch_spec = edit.get("channels");
                let factor_v = edit.get("factor").ok_or("channel_scale missing 'factor'")?;
                let dim = edit.get("dim").and_then(Value::as_i64).unwrap_or(0);
                let include_bias = edit
                    .get("include_bias")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                let patterns = target_patterns(target)?;
                let direct_ok = patterns.iter().all(|p| {
                    out.contains_key(p) || out.keys().any(|k| fnmatch_case(k, p))
                });
                let has_weight_child = patterns
                    .iter()
                    .any(|p| out.contains_key(&format!("{p}.weight")));
                if direct_ok && !has_weight_child {
                    let keys = resolve_targets(&out, target, None)?;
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
                    let prefixes = resolve_module_prefixes(&out, target, "weight")?;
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
            }
            "head_scale" => {
                let target = edit.get("target").ok_or("head_scale missing 'target'")?;
                let prefixes = resolve_module_prefixes(&out, target, "q_proj.weight")?;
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
                        let sub_projs: &[&str] = if proj == "qk" { &["q", "k"] } else { &[proj.as_str()] };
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
            }
            "qk_temp_scale" => {
                let factor = edit
                    .get("factor")
                    .and_then(Value::as_f64)
                    .ok_or("qk_temp_scale missing numeric 'factor'")?;
                if factor <= 0.0 {
                    return Err(format!("qk_temp_scale factor must be > 0, got {factor}"));
                }
                let target = edit.get("target").ok_or("qk_temp_scale missing 'target'")?;
                let patterns = target_patterns(target)?;
                if patterns.len() == 1 && patterns[0] == "corr_log_temp" {
                    let t = out
                        .get("corr_log_temp")
                        .ok_or("missing corr_log_temp")?
                        .shallow_clone();
                    let updated = (t.to_kind(Kind::Double) - factor.ln()).to_kind(t.kind());
                    out.insert("corr_log_temp".into(), updated);
                    touched.push("corr_log_temp".into());
                } else {
                    let prefixes = resolve_module_prefixes(&out, target, "q_proj.weight")?;
                    let side = edit
                        .get("side")
                        .and_then(Value::as_str)
                        .unwrap_or("q")
                        .to_ascii_lowercase();
                    if !matches!(side.as_str(), "q" | "k" | "qk") {
                        return Err(format!("qk_temp_scale side must be q, k, or qk, got '{side}'"));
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
                        let sides: &[&str] = if side == "qk" { &["q", "k"] } else { &[side.as_str()] };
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
                }
            }
            "widen" => {
                touched.extend(apply_widen_edit(&mut out, edit)?);
            }
            other => return Err(format!("Unsupported WSP edit op='{other}' in edit '{eid}'")),
        }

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

    // Exact parameter change accounting vs original state_dict
    let total_after: i64 = out.values().map(|t| t.numel() as i64).sum();
    let mut edited_params = 0i64;
    let mut added_params = 0i64;
    let mut per_tensor_changes = BTreeMap::new();
    for (k, t_new) in &out {
        match state_dict.get(k) {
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
