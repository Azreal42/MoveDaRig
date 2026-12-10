//! Pure-Rust NPZ/NPY reader, ImageNet RGB normalization, and safetensors I/O.

use std::{
    collections::BTreeMap,
    io::{Cursor, Read, Seek},
    path::Path,
};
use tch::{Device, Tensor};
use zip::ZipArchive;

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

pub fn read_safetensors(path: &Path) -> Result<BTreeMap<String, Tensor>, String> {
    Ok(Tensor::read_safetensors(path)
        .map_err(|e| format!("read safetensors {}: {e}", path.display()))?
        .into_iter()
        .collect())
}

pub fn write_safetensors(path: &Path, tensors: &BTreeMap<String, Tensor>) -> Result<(), String> {
    let owned: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| {
            (
                name.clone(),
                tensor.detach().to_device(Device::Cpu).contiguous(),
            )
        })
        .collect();
    Tensor::write_safetensors(&owned, path)
        .map_err(|e| format!("write safetensors {}: {e}", path.display()))
}

pub fn normalize_imagenet(rgb_01: &Tensor) -> Tensor {
    let dev = rgb_01.device();
    let kind = rgb_01.kind();
    let mean = Tensor::from_slice(&IMAGENET_MEAN)
        .to_kind(kind)
        .to_device(dev)
        .view([1, 3, 1, 1]);
    let std = Tensor::from_slice(&IMAGENET_STD)
        .to_kind(kind)
        .to_device(dev)
        .view([1, 3, 1, 1]);
    let shape = rgb_01.size();
    let n = shape.len();
    let flat = rgb_01.reshape([-1, 3, shape[n - 2], shape[n - 1]]);
    ((flat - mean) / std).reshape(&shape)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NpyDtype {
    F32,
    F64,
    F16,
    I32,
    I64,
    U32,
    U8,
    Bool,
}

impl NpyDtype {
    fn from_descr(descr: &str) -> Result<Self, String> {
        match descr {
            "<f4" | "f4" | "=f4" => Ok(Self::F32),
            "<f8" | "f8" | "=f8" => Ok(Self::F64),
            "<f2" | "f2" | "=f2" => Ok(Self::F16),
            "<i4" | "i4" | "=i4" => Ok(Self::I32),
            "<i8" | "i8" | "=i8" => Ok(Self::I64),
            "<u4" | "u4" | "=u4" => Ok(Self::U32),
            "|u1" | "u1" | "<u1" | "=u1" => Ok(Self::U8),
            "|b1" | "b1" | "<b1" | "=b1" => Ok(Self::Bool),
            other => Err(format!("Unsupported NPY dtype: {other}")),
        }
    }

    fn itemsize(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::F16 => 2,
            Self::U8 | Self::Bool => 1,
        }
    }
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

pub(crate) struct NpyArray {
    dtype: NpyDtype,
    pub(crate) shape: Vec<usize>,
    data: Vec<u8>,
}

fn parse_npy_header(header: &str) -> Result<(NpyDtype, bool, Vec<usize>), String> {
    let extract_field = |key: &str| -> Result<&str, String> {
        let pat_sq = format!("'{key}'");
        let pat_dq = format!("\"{key}\"");
        let pos = header
            .find(&pat_sq)
            .or_else(|| header.find(&pat_dq))
            .ok_or_else(|| format!("NPY header missing key {key}: {header}"))?;
        let after_key = &header[pos + key.len() + 2..];
        let colon = after_key
            .find(':')
            .ok_or_else(|| format!("NPY header missing ':' after {key}"))?;
        Ok(after_key[colon + 1..].trim_start())
    };

    let descr_rest = extract_field("descr")?;
    let quote = descr_rest
        .bytes()
        .next()
        .filter(|&b| b == b'\'' || b == b'"')
        .ok_or_else(|| format!("NPY descr not quoted: {descr_rest}"))?;
    let descr_tail = &descr_rest[1..];
    let end_q = descr_tail
        .find(quote as char)
        .ok_or_else(|| format!("NPY descr unterminated: {descr_rest}"))?;
    let dtype = NpyDtype::from_descr(&descr_tail[..end_q])?;

    let fort_rest = extract_field("fortran_order")?;
    let fortran_order = if fort_rest.starts_with("True") {
        true
    } else if fort_rest.starts_with("False") {
        false
    } else {
        return Err(format!("NPY invalid fortran_order: {fort_rest}"));
    };

    let shape_rest = extract_field("shape")?;
    if !shape_rest.starts_with('(') {
        return Err(format!("NPY shape missing '(': {shape_rest}"));
    }
    let close = shape_rest
        .find(')')
        .ok_or_else(|| format!("NPY shape missing ')': {shape_rest}"))?;
    let inner = shape_rest[1..close].trim();
    let mut shape = Vec::new();
    if !inner.is_empty() {
        for part in inner.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let dim = p
                .parse::<usize>()
                .map_err(|e| format!("NPY invalid shape dim '{p}': {e}"))?;
            shape.push(dim);
        }
    }
    Ok((dtype, fortran_order, shape))
}

fn parse_npy_bytes(raw: &[u8]) -> Result<NpyArray, String> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return Err("Invalid NPY magic header".into());
    }
    let (major, minor) = (raw[6], raw[7]);
    let (hdr_len, data_off) = match (major, minor) {
        (1, 0) => {
            let l = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (l, 10 + l)
        }
        (2, 0) | (3, 0) => {
            if raw.len() < 12 {
                return Err("Truncated NPY v2/v3 header".into());
            }
            let l = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (l, 12 + l)
        }
        _ => return Err(format!("Unsupported NPY version {major}.{minor}")),
    };
    if data_off > raw.len() {
        return Err(format!(
            "NPY header overflows buffer ({data_off} > {})",
            raw.len()
        ));
    }
    let hdr_str = std::str::from_utf8(&raw[data_off - hdr_len..data_off])
        .map_err(|e| format!("NPY header UTF-8 error: {e}"))?;
    let (dtype, fortran_order, shape) = parse_npy_header(hdr_str)?;
    if fortran_order && shape.len() > 1 {
        return Err(format!("Fortran-order multi-dim NPY not supported: {shape:?}"));
    }
    let numel: usize = shape.iter().copied().product();
    let expected_bytes = numel
        .checked_mul(dtype.itemsize())
        .ok_or("NPY byte length overflow")?;
    if raw.len() - data_off < expected_bytes {
        return Err(format!(
            "NPY data truncated: got {} bytes, expected {expected_bytes}",
            raw.len() - data_off
        ));
    }
    Ok(NpyArray {
        dtype,
        shape,
        data: raw[data_off..data_off + expected_bytes].to_vec(),
    })
}

impl NpyArray {
    fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    #[inline]
    fn read_f32_at(&self, elem_idx: usize) -> f32 {
        let off = elem_idx * self.dtype.itemsize();
        match self.dtype {
            NpyDtype::F32 => f32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()),
            NpyDtype::F64 => {
                f64::from_le_bytes(self.data[off..off + 8].try_into().unwrap()) as f32
            }
            NpyDtype::F16 => f16_to_f32(u16::from_le_bytes(
                self.data[off..off + 2].try_into().unwrap(),
            )),
            NpyDtype::I32 => i32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()) as f32,
            NpyDtype::I64 => i64::from_le_bytes(self.data[off..off + 8].try_into().unwrap()) as f32,
            NpyDtype::U32 => u32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()) as f32,
            NpyDtype::U8 | NpyDtype::Bool => self.data[off] as f32,
        }
    }

    #[inline]
    fn read_i64_at(&self, elem_idx: usize) -> i64 {
        let off = elem_idx * self.dtype.itemsize();
        match self.dtype {
            NpyDtype::I64 => i64::from_le_bytes(self.data[off..off + 8].try_into().unwrap()),
            NpyDtype::I32 => i32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()) as i64,
            NpyDtype::U32 => u32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()) as i64,
            NpyDtype::U8 | NpyDtype::Bool => self.data[off] as i64,
            NpyDtype::F32 => f32::from_le_bytes(self.data[off..off + 4].try_into().unwrap()) as i64,
            NpyDtype::F64 => f64::from_le_bytes(self.data[off..off + 8].try_into().unwrap()) as i64,
            NpyDtype::F16 => f16_to_f32(u16::from_le_bytes(
                self.data[off..off + 2].try_into().unwrap(),
            )) as i64,
        }
    }

    pub(crate) fn to_f32_vec(&self) -> Vec<f32> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        if self.dtype == NpyDtype::F32 {
            for chunk in self.data.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        } else if self.dtype == NpyDtype::F64 {
            for chunk in self.data.chunks_exact(8) {
                out.push(f64::from_le_bytes(chunk.try_into().unwrap()) as f32);
            }
        } else {
            for i in 0..n {
                out.push(self.read_f32_at(i));
            }
        }
        out
    }

    pub(crate) fn to_i64_vec(&self) -> Vec<i64> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        if self.dtype == NpyDtype::I64 {
            for chunk in self.data.chunks_exact(8) {
                out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
            }
        } else {
            for i in 0..n {
                out.push(self.read_i64_at(i));
            }
        }
        out
    }

    pub(crate) fn to_i32_vec(&self) -> Vec<i32> {
        let n = self.numel();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.read_i64_at(i) as i32);
        }
        out
    }
}

pub(crate) fn open_zip_mem(path: &Path) -> Result<ZipArchive<Cursor<Vec<u8>>>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("zip {}: {e}", path.display()))
}

pub(crate) fn read_npz_array<R: Read + Seek>(
    zip: &mut ZipArchive<R>,
    name: &str,
    scratch: &mut Vec<u8>,
) -> Result<NpyArray, String> {
    let key = if name.ends_with(".npy") {
        name.to_owned()
    } else {
        format!("{name}.npy")
    };
    let idx = zip
        .index_for_name(&key)
        .or_else(|| zip.index_for_name(name))
        .ok_or_else(|| format!("NPZ missing entry '{key}'"))?;
    let mut entry = zip
        .by_index(idx)
        .map_err(|e| format!("NPZ open '{key}': {e}"))?;
    scratch.clear();
    let need = entry.size() as usize;
    if scratch.capacity() < need {
        scratch.reserve(need - scratch.capacity());
    }
    entry
        .read_to_end(scratch)
        .map_err(|e| format!("NPZ read '{key}': {e}"))?;
    parse_npy_bytes(scratch)
}
