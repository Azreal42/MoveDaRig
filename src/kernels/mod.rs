//! AOT-compiled CUDA Driver kernels and LibTorch inference bindings.

use std::{
    ffi::{CStr, c_char, c_void},
    ptr::NonNull,
};
use tch::{Device, Kind, Tensor};
use torch_sys::C_tensor;

unsafe extern "C" {
    fn movedarig_kernel_error() -> *const c_char;
    fn movedarig_stable_attention(
        q: *const C_tensor,
        k: *const C_tensor,
        v: *const C_tensor,
        scale: f64,
    ) -> *mut C_tensor;
    fn movedarig_fast_attention(
        q: *const C_tensor,
        k: *const C_tensor,
        v: *const C_tensor,
        scale: f64,
    ) -> *mut C_tensor;
    fn movedarig_rotary(
        q: *const C_tensor,
        k: *const C_tensor,
        c: *const C_tensor,
        s: *const C_tensor,
        oq: *mut *mut C_tensor,
        ok: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_rotary_bf16_to_f32(
        q: *const C_tensor,
        k: *const C_tensor,
        c: *const C_tensor,
        s: *const C_tensor,
        oq: *mut *mut C_tensor,
        ok: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_synchronize();
    fn movedarig_centered_gelu(x: *const C_tensor) -> *mut C_tensor;
    fn movedarig_qkv_rotary_bf16(
        qkv: *const C_tensor,
        c: *const C_tensor,
        s: *const C_tensor,
        heads: i64,
        oq: *mut *mut C_tensor,
        ok: *mut *mut C_tensor,
        ov: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_layerscale_add_layernorm(
        residual: *const C_tensor,
        hidden: *const C_tensor,
        lambda: *const C_tensor,
        weight: *const C_tensor,
        bias: *const C_tensor,
        eps: f64,
        out_h: *mut *mut C_tensor,
        out_norm: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_layerscale_add_layernorm_bf16_out(
        residual: *const C_tensor,
        hidden: *const C_tensor,
        lambda: *const C_tensor,
        weight: *const C_tensor,
        bias: *const C_tensor,
        eps: f64,
        out_h: *mut *mut C_tensor,
        out_norm: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_fused_lbs(
        skin: *const C_tensor,
        verts: *const C_tensor,
        indices: *const C_tensor,
        weights: *const C_tensor,
    ) -> *mut C_tensor;
    fn movedarig_cuda_graph_new(device: i32) -> *mut c_void;
    fn movedarig_cuda_graph_enter_warmup(handle: *mut c_void) -> i32;
    fn movedarig_cuda_graph_leave_warmup(handle: *mut c_void) -> i32;
    fn movedarig_cuda_graph_capture_begin(handle: *mut c_void) -> i32;
    fn movedarig_cuda_graph_capture_end(handle: *mut c_void, ok: i32) -> i32;
    fn movedarig_cuda_graph_replay(handle: *mut c_void) -> i32;
    fn movedarig_cuda_graph_destroy(handle: *mut c_void);
    fn movedarig_nocs_rasterize(
        verts: *const C_tensor,
        rest_nocs: *const C_tensor,
        faces: *const C_tensor,
        w2c: *const C_tensor,
        k: *const C_tensor,
        res: *const C_tensor,
        near: *const C_tensor,
        far: *const C_tensor,
        out_size: i32,
        cull_backfaces: i32,
        out_nocs: *mut *mut C_tensor,
        out_zabs: *mut *mut C_tensor,
        out_valid: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_nocs_rasterize_rgb(
        verts: *const C_tensor,
        v_rgb: *const C_tensor,
        bg_rgb: *const C_tensor,
        faces: *const C_tensor,
        w2c: *const C_tensor,
        k: *const C_tensor,
        res: *const C_tensor,
        near: *const C_tensor,
        far: *const C_tensor,
        out_size: i32,
        cull_backfaces: i32,
        out_rgb: *mut *mut C_tensor,
        out_fg: *mut *mut C_tensor,
    ) -> i32;
    fn movedarig_nocs_bilinear2d(x: *const C_tensor, ho: i64, wo: i64) -> *mut C_tensor;
    fn movedarig_nocs_groupnorm_gelu(
        x: *const C_tensor,
        skip_opt: *const C_tensor,
        weight: *const C_tensor,
        bias: *const C_tensor,
        groups: i64,
        eps: f64,
    ) -> *mut C_tensor;
    fn movedarig_nocs_qkv_split(
        qkv: *const C_tensor,
        heads: i64,
        oq: *mut *mut C_tensor,
        ok: *mut *mut C_tensor,
        ov: *mut *mut C_tensor,
    ) -> i32;
}

fn result(ptr: *mut C_tensor) -> Result<Tensor, String> {
    if ptr.is_null() {
        Err(unsafe { CStr::from_ptr(movedarig_kernel_error()) }
            .to_string_lossy()
            .into_owned())
    } else {
        Ok(unsafe { Tensor::from_ptr(ptr) })
    }
}

pub fn synchronize() {
    unsafe { movedarig_synchronize() }
}

pub fn stable_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor, String> {
    result(unsafe { movedarig_stable_attention(q.as_ptr(), k.as_ptr(), v.as_ptr(), scale) })
}

pub fn fast_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor, String> {
    result(unsafe { movedarig_fast_attention(q.as_ptr(), k.as_ptr(), v.as_ptr(), scale) })
}

pub fn rotary(
    q: &Tensor,
    k: &Tensor,
    c: &Tensor,
    s: &Tensor,
    fused: bool,
) -> Result<(Tensor, Tensor), String> {
    let shape = q.size();
    if shape.len() != 4
        || k.size() != shape
        || shape[3] < 2
        || shape[3] % 2 != 0
        || c.dim() != 2
        || c.size()[0] > shape[2]
        || c.size()[1] != shape[3]
        || s.size() != c.size()
        || q.device() != k.device()
        || q.device() != c.device()
        || q.device() != s.device()
        || c.kind() != Kind::Float
        || s.kind() != Kind::Float
    {
        return Err("RoPE requires matching Q/K[B,H,N,D] and FP32 patch angles".into());
    }
    if fused {
        if !q.device().is_cuda() || q.numel() > i32::MAX as usize {
            return Err("Fused RoPE requires CUDA Q/K within int32 element capacity".into());
        }
        let (mut oq, mut ok) = (std::ptr::null_mut(), std::ptr::null_mut());
        let status = match (q.kind(), k.kind()) {
            (Kind::Float, Kind::Float) => unsafe {
                movedarig_rotary(
                    q.as_ptr(),
                    k.as_ptr(),
                    c.as_ptr(),
                    s.as_ptr(),
                    &mut oq,
                    &mut ok,
                )
            },
            (Kind::BFloat16, Kind::BFloat16) => unsafe {
                movedarig_rotary_bf16_to_f32(
                    q.as_ptr(),
                    k.as_ptr(),
                    c.as_ptr(),
                    s.as_ptr(),
                    &mut oq,
                    &mut ok,
                )
            },
            _ => return Err("Fused RoPE requires matching CUDA FP32 or BF16 Q/K".into()),
        };
        if status != 0 {
            return result(std::ptr::null_mut()).map(|_| unreachable!());
        }
        return Ok((result(oq)?, result(ok)?));
    }
    let prefix = q.size()[2] - c.size()[0];
    let rotate = |v: &Tensor| {
        let patch = v.narrow(2, prefix, c.size()[0]);
        let half = patch.size()[3] / 2;
        let opposite = Tensor::cat(
            &[-patch.narrow(-1, half, half), patch.narrow(-1, 0, half)],
            -1,
        );
        Tensor::cat(&[v.narrow(2, 0, prefix), &patch * c + opposite * s], 2)
    };
    Ok((rotate(q), rotate(k)))
}

pub fn rotary_bf16(
    q: &Tensor,
    k: &Tensor,
    c: &Tensor,
    s: &Tensor,
    fused: bool,
) -> Result<(Tensor, Tensor), String> {
    if fused && q.device().is_cuda() && q.kind() == Kind::BFloat16 && k.kind() == Kind::BFloat16 {
        let shape = q.size();
        if shape.len() == 4
            && k.size() == shape
            && shape[3] >= 2
            && shape[3] % 2 == 0
            && c.dim() == 2
            && c.size()[0] <= shape[2]
            && c.size()[1] == shape[3]
            && s.size() == c.size()
            && q.numel() <= i32::MAX as usize
        {
            let (mut oq, mut ok) = (std::ptr::null_mut(), std::ptr::null_mut());
            let status = unsafe {
                movedarig_rotary(
                    q.as_ptr(),
                    k.as_ptr(),
                    c.as_ptr(),
                    s.as_ptr(),
                    &mut oq,
                    &mut ok,
                )
            };
            if status != 0 {
                return result(std::ptr::null_mut()).map(|_| unreachable!());
            }
            return Ok((result(oq)?, result(ok)?));
        }
    }
    let (rq, rk) = rotary(q, k, c, s, false)?;
    Ok((rq.to_kind(Kind::BFloat16), rk.to_kind(Kind::BFloat16)))
}

pub fn centered_gelu(x: &Tensor) -> Result<Tensor, String> {
    result(unsafe { movedarig_centered_gelu(x.as_ptr()) })
}

pub fn qkv_rotary_bf16(
    qkv: &Tensor,
    c: &Tensor,
    s: &Tensor,
    heads: i64,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let (mut oq, mut ok, mut ov) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let status = unsafe {
        movedarig_qkv_rotary_bf16(
            qkv.as_ptr(),
            c.as_ptr(),
            s.as_ptr(),
            heads,
            &mut oq,
            &mut ok,
            &mut ov,
        )
    };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(oq)?, result(ok)?, result(ov)?))
}

pub fn layerscale_add_layernorm(
    residual: &Tensor,
    hidden: &Tensor,
    lambda: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor), String> {
    let (mut oh, mut on) = (std::ptr::null_mut(), std::ptr::null_mut());
    let status = unsafe {
        movedarig_layerscale_add_layernorm(
            residual.as_ptr(),
            hidden.as_ptr(),
            lambda.as_ptr(),
            weight.as_ptr(),
            bias.as_ptr(),
            eps,
            &mut oh,
            &mut on,
        )
    };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(oh)?, result(on)?))
}

pub fn layerscale_add_layernorm_bf16_out(
    residual: &Tensor,
    hidden: &Tensor,
    lambda: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor), String> {
    let (mut oh, mut on) = (std::ptr::null_mut(), std::ptr::null_mut());
    let status = unsafe {
        movedarig_layerscale_add_layernorm_bf16_out(
            residual.as_ptr(),
            hidden.as_ptr(),
            lambda.as_ptr(),
            weight.as_ptr(),
            bias.as_ptr(),
            eps,
            &mut oh,
            &mut on,
        )
    };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(oh)?, result(on)?))
}

pub fn fused_lbs(
    skin: &Tensor,
    verts: &Tensor,
    indices: &Tensor,
    weights: &Tensor,
) -> Result<Tensor, String> {
    result(unsafe {
        movedarig_fused_lbs(
            skin.as_ptr(),
            verts.as_ptr(),
            indices.as_ptr(),
            weights.as_ptr(),
        )
    })
}

pub struct CudaGraph(NonNull<c_void>);
unsafe impl Send for CudaGraph {}

impl CudaGraph {
    pub fn new(device: Device) -> Result<Option<Self>, String> {
        let Device::Cuda(index) = device else {
            return Ok(None);
        };
        match NonNull::new(unsafe { movedarig_cuda_graph_new(index as i32) }) {
            Some(ptr) => Ok(Some(Self(ptr))),
            None => result(std::ptr::null_mut()).map(|_| None),
        }
    }
    pub fn warmup<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        if unsafe { movedarig_cuda_graph_enter_warmup(self.0.as_ptr()) } != 0 {
            return result(std::ptr::null_mut()).map(|_| unreachable!());
        }
        let res = f();
        let leave = unsafe { movedarig_cuda_graph_leave_warmup(self.0.as_ptr()) };
        if leave != 0 && res.is_ok() {
            return result(std::ptr::null_mut()).map(|_| unreachable!());
        }
        res
    }
    pub fn capture<T>(&self, f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        if unsafe { movedarig_cuda_graph_capture_begin(self.0.as_ptr()) } != 0 {
            return result(std::ptr::null_mut()).map(|_| unreachable!());
        }
        let res = f();
        let ok = i32::from(res.is_ok());
        let end = unsafe { movedarig_cuda_graph_capture_end(self.0.as_ptr(), ok) };
        if end != 0 && res.is_ok() {
            return result(std::ptr::null_mut()).map(|_| unreachable!());
        }
        res
    }
    pub fn replay(&self) -> Result<(), String> {
        if unsafe { movedarig_cuda_graph_replay(self.0.as_ptr()) } != 0 {
            return result(std::ptr::null_mut()).map(|_| ());
        }
        Ok(())
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe { movedarig_cuda_graph_destroy(self.0.as_ptr()) };
    }
}

#[allow(clippy::too_many_arguments)]
pub fn nocs_rasterize(
    verts: &Tensor,
    rest_nocs: &Tensor,
    faces: &Tensor,
    w2c: &Tensor,
    k: &Tensor,
    res: &Tensor,
    near: &Tensor,
    far: &Tensor,
    out_size: i64,
    cull_backfaces: bool,
) -> Result<(Tensor, Tensor, Tensor), String> {
    let (mut out_n, mut out_z, mut out_v) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let status = unsafe {
        movedarig_nocs_rasterize(
            verts.as_ptr(),
            rest_nocs.as_ptr(),
            faces.as_ptr(),
            w2c.as_ptr(),
            k.as_ptr(),
            res.as_ptr(),
            near.as_ptr(),
            far.as_ptr(),
            out_size as i32,
            i32::from(cull_backfaces),
            &mut out_n,
            &mut out_z,
            &mut out_v,
        )
    };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(out_n)?, result(out_z)?, result(out_v)?))
}

#[allow(clippy::too_many_arguments)]
pub fn nocs_rasterize_rgb(
    verts: &Tensor,
    v_rgb: &Tensor,
    bg_rgb: &Tensor,
    faces: &Tensor,
    w2c: &Tensor,
    k: &Tensor,
    res: &Tensor,
    near: &Tensor,
    far: &Tensor,
    out_size: i64,
    cull_backfaces: bool,
) -> Result<(Tensor, Tensor), String> {
    let (mut out_r, mut out_f) = (std::ptr::null_mut(), std::ptr::null_mut());
    let status = unsafe {
        movedarig_nocs_rasterize_rgb(
            verts.as_ptr(),
            v_rgb.as_ptr(),
            bg_rgb.as_ptr(),
            faces.as_ptr(),
            w2c.as_ptr(),
            k.as_ptr(),
            res.as_ptr(),
            near.as_ptr(),
            far.as_ptr(),
            out_size as i32,
            i32::from(cull_backfaces),
            &mut out_r,
            &mut out_f,
        )
    };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(out_r)?, result(out_f)?))
}

pub fn nocs_bilinear2d(x: &Tensor, ho: i64, wo: i64) -> Result<Tensor, String> {
    result(unsafe { movedarig_nocs_bilinear2d(x.as_ptr(), ho, wo) })
}

pub fn nocs_groupnorm_gelu(
    x: &Tensor,
    skip: Option<&Tensor>,
    weight: &Tensor,
    bias: &Tensor,
    groups: i64,
    eps: f64,
) -> Result<Tensor, String> {
    let skip_ptr = skip.map_or(std::ptr::null(), Tensor::as_ptr);
    result(unsafe {
        movedarig_nocs_groupnorm_gelu(
            x.as_ptr(),
            skip_ptr,
            weight.as_ptr(),
            bias.as_ptr(),
            groups,
            eps,
        )
    })
}

pub fn nocs_qkv_split(qkv: &Tensor, heads: i64) -> Result<(Tensor, Tensor, Tensor), String> {
    let (mut oq, mut ok, mut ov) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    let status =
        unsafe { movedarig_nocs_qkv_split(qkv.as_ptr(), heads, &mut oq, &mut ok, &mut ov) };
    if status != 0 {
        return result(std::ptr::null_mut()).map(|_| unreachable!());
    }
    Ok((result(oq)?, result(ok)?, result(ov)?))
}
