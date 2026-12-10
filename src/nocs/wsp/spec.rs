//! WSP schema types, SHA-256 hashing, glob target matching, and index/value parsers.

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

/// Compute the deterministic SHA-256 digest of a `state_dict`.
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

/// Case-sensitive glob matcher matching Python `fnmatch.fnmatchcase` (`*`, `?`, `[abc]`, `[!abc]`).
pub(super) fn fnmatch_case(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    fn rec(
        t: &[char],
        p: &[char],
        ti: usize,
        pi: usize,
        memo: &mut Vec<Vec<Option<bool>>>,
    ) -> bool {
        if let Some(v) = memo[ti][pi] {
            return v;
        }
        let ans = if pi == p.len() {
            ti == t.len()
        } else {
            match p[pi] {
                '*' => rec(t, p, ti, pi + 1, memo) || (ti < t.len() && rec(t, p, ti + 1, pi, memo)),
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

pub(super) fn target_patterns(v: &Value) -> Result<Vec<String>, String> {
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
    Err(format!(
        "WSP target must be string or array of strings, got {v}"
    ))
}

pub(super) fn resolve_targets(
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

pub(super) fn resolve_module_prefixes(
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

pub(super) fn indices_list(spec: Option<&Value>, size: i64) -> Result<Vec<i64>, String> {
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
                return Err(format!(
                    "Channel '{s}' ({idx}) out of range for size {size}"
                ));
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
                if x < 0 {
                    (size + x).max(0)
                } else {
                    x.min(size)
                }
            };
            let stop = if parts.get(1).copied().unwrap_or("").is_empty() {
                size
            } else {
                let x = parts[1]
                    .parse::<i64>()
                    .map_err(|e| format!("Invalid slice stop in '{s}': {e}"))?;
                if x < 0 {
                    (size + x).max(0)
                } else {
                    x.min(size)
                }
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

pub(super) fn factor_vec(val: &Value, count: usize) -> Result<Vec<f64>, String> {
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

pub(super) fn flatten_json_f64(val: &Value, out: &mut Vec<f64>) -> Result<(), String> {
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
