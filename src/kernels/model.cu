#include <cuda_runtime.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Precision helpers (pure uint16_t BF16 conversion so PTX targets compute_75+)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(uint32_t(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

template <typename T>
__device__ __forceinline__ float load_f32(const T* p, int64_t idx);
template <>
__device__ __forceinline__ float load_f32<float>(const float* p, int64_t idx) {
    return p[idx];
}
template <>
__device__ __forceinline__ float load_f32<uint16_t>(const uint16_t* p, int64_t idx) {
    return bf16_to_f32(p[idx]);
}

template <typename T>
__device__ __forceinline__ void store_f32(T* p, int64_t idx, float v);
template <>
__device__ __forceinline__ void store_f32<float>(float* p, int64_t idx, float v) {
    p[idx] = v;
}
template <>
__device__ __forceinline__ void store_f32<uint16_t>(uint16_t* p, int64_t idx, float v) {
    p[idx] = f32_to_bf16(v);
}

// ---------------------------------------------------------------------------
// RGB normalization (same three separately rounded ops as rgb_normalization.py)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float normalize_channel(float value, int channel) {
    const float means[3] = {0.485f, 0.456f, 0.406f};
    const float stds[3] = {0.229f, 0.224f, 0.225f};
    float scaled = __fmul_rn(value, 1.0f / 255.0f);
    float centered = __fsub_rn(scaled, means[channel]);
    return __fdiv_rn(centered, stds[channel]);
}

extern "C" __global__ void normalize_rgb(
    const uint8_t* rgb, const int64_t* selected, float* out,
    int count, int pairs, int height, int width
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = height * width;
    if (i >= (count + 1) * 2 * 3 * plane) return;
    int pixel = i % plane;
    int channel = (i / plane) % 3;
    int frame = i / (3 * plane);
    int pair = frame / 2;
    int64_t source = (pair == 0) ? 0 : (selected[pair - 1] + 1);
    bool valid = source >= 0 && source <= pairs && (pair == 0 || selected[pair - 1] >= 0);
    float value = valid ? float(rgb[(source * 2 + frame % 2) * plane * 3 + pixel * 3 + channel]) : 0.0f;
    out[i] = valid ? normalize_channel(value, channel) : __int_as_float(0x7fffffff);
}

// Contiguous variant for already-gathered [rows, 2, H, W, 3] batches: single
// launch across all rigs in an update, bit-identical to normalize_rgb.
extern "C" __global__ void normalize_rgb_contiguous(
    const uint8_t* rgb, float* out, int frames, int height, int width
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t plane = (int64_t)height * width;
    if (i >= (int64_t)frames * 3 * plane) return;
    int64_t pixel = i % plane;
    int channel = (int)((i / plane) % 3);
    int64_t frame = i / (3 * plane);
    float value = float(rgb[frame * plane * 3 + pixel * 3 + channel]);
    out[i] = normalize_channel(value, channel);
}

// ---------------------------------------------------------------------------
// Rotary Position Embeddings (FP32, BF16, BF16->FP32 forward, FP32->BF16 adjoint)
// ---------------------------------------------------------------------------
template <typename InT, typename OutT>
__device__ __forceinline__ void rotary_impl(
    const InT* __restrict__ q, const InT* __restrict__ k,
    const float* __restrict__ c, const float* __restrict__ s,
    OutT* __restrict__ oq, OutT* __restrict__ ok,
    int total, int tokens, int prefix, int channels, bool adjoint
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int d = i % channels;
    int token = (i / channels) % tokens;
    int half = channels / 2;
    float qi = load_f32(q, i);
    float ki = load_f32(k, i);
    if (token < prefix) {
        store_f32(oq, i, qi);
        store_f32(ok, i, ki);
        return;
    }
    int opposite = (d < half) ? (d + half) : (d - half);
    int other = i - d + opposite;
    int angle = (token - prefix) * channels;
    float qo = load_f32(q, other);
    float ko = load_f32(k, other);
    float cos_v = c[angle + d];
    float sin_v = s[angle + (adjoint ? opposite : d)];
    float qr, kr;
    if (adjoint) {
        qr = __fmul_rn(qo, sin_v);
        kr = __fmul_rn(ko, sin_v);
        if (d >= half) {
            qr = -qr;
            kr = -kr;
        }
    } else {
        qr = __fmul_rn((d < half) ? -qo : qo, sin_v);
        kr = __fmul_rn((d < half) ? -ko : ko, sin_v);
    }
    store_f32(oq, i, __fadd_rn(__fmul_rn(qi, cos_v), qr));
    store_f32(ok, i, __fadd_rn(__fmul_rn(ki, cos_v), kr));
}

extern "C" __global__ void rotary(
    const float* q, const float* k, const float* c, const float* s,
    float* oq, float* ok, int total, int tokens, int prefix, int channels, int adjoint
) {
    rotary_impl(q, k, c, s, oq, ok, total, tokens, prefix, channels, adjoint != 0);
}

extern "C" __global__ void rotary_bf16(
    const uint16_t* q, const uint16_t* k, const float* c, const float* s,
    uint16_t* oq, uint16_t* ok, int total, int tokens, int prefix, int channels, int adjoint
) {
    rotary_impl(q, k, c, s, oq, ok, total, tokens, prefix, channels, adjoint != 0);
}

extern "C" __global__ void rotary_bf16_to_f32(
    const uint16_t* q, const uint16_t* k, const float* c, const float* s,
    float* oq, float* ok, int total, int tokens, int prefix, int channels
) {
    rotary_impl(q, k, c, s, oq, ok, total, tokens, prefix, channels, false);
}

extern "C" __global__ void rotary_f32_to_bf16_adjoint(
    const float* q, const float* k, const float* c, const float* s,
    uint16_t* oq, uint16_t* ok, int total, int tokens, int prefix, int channels
) {
    rotary_impl(q, k, c, s, oq, ok, total, tokens, prefix, channels, true);
}

// ---------------------------------------------------------------------------
// Fused QKV split + transpose [B, T, 3*H*D] -> Q,K,V [B, H, T, D] + BF16 RoPE
// Eliminates two .contiguous() copies and non-contiguous V strides per layer.
// ---------------------------------------------------------------------------
extern "C" __global__ void qkv_rotary_bf16_fwd(
    const uint16_t* __restrict__ qkv,  // [B, T, 3*H*D]
    const float* __restrict__ c,       // [T-prefix, D]
    const float* __restrict__ s,       // [T-prefix, D]
    uint16_t* __restrict__ oq,         // [B, H, T, D]
    uint16_t* __restrict__ ok,         // [B, H, T, D]
    uint16_t* __restrict__ ov,         // [B, H, T, D]
    int B, int T, int H, int D, int prefix
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * H * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int64_t tmp = idx / D;
    int t = (int)(tmp % T);
    tmp /= T;
    int h = (int)(tmp % H);
    int b = (int)(tmp / H);
    int C = H * D;
    int64_t base = ((int64_t)b * T + t) * (3 * C) + h * D;
    ov[idx] = qkv[base + 2 * C + d];
    if (t < prefix) {
        oq[idx] = qkv[base + d];
        ok[idx] = qkv[base + C + d];
        return;
    }
    int half = D >> 1;
    int opp = (d < half) ? (d + half) : (d - half);
    int angle = (t - prefix) * D;
    float qi = bf16_to_f32(qkv[base + d]);
    float qo = bf16_to_f32(qkv[base + opp]);
    float ki = bf16_to_f32(qkv[base + C + d]);
    float ko = bf16_to_f32(qkv[base + C + opp]);
    float cv = c[angle + d];
    float sv = s[angle + d];
    float qr = __fmul_rn((d < half) ? -qo : qo, sv);
    float kr = __fmul_rn((d < half) ? -ko : ko, sv);
    oq[idx] = f32_to_bf16(__fadd_rn(__fmul_rn(qi, cv), qr));
    ok[idx] = f32_to_bf16(__fadd_rn(__fmul_rn(ki, cv), kr));
}

extern "C" __global__ void qkv_rotary_bf16_bwd(
    const uint16_t* __restrict__ gq,   // [B, H, T, D]
    const uint16_t* __restrict__ gk,   // [B, H, T, D]
    const uint16_t* __restrict__ gv,   // [B, H, T, D]
    const float* __restrict__ c,       // [T-prefix, D]
    const float* __restrict__ s,       // [T-prefix, D]
    uint16_t* __restrict__ gqkv,       // [B, T, 3*H*D]
    int B, int T, int H, int D, int prefix
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * H * T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int64_t tmp = idx / D;
    int t = (int)(tmp % T);
    tmp /= T;
    int h = (int)(tmp % H);
    int b = (int)(tmp / H);
    int C = H * D;
    int64_t base = ((int64_t)b * T + t) * (3 * C) + h * D;
    gqkv[base + 2 * C + d] = gv[idx];
    if (t < prefix) {
        gqkv[base + d] = gq[idx];
        gqkv[base + C + d] = gk[idx];
        return;
    }
    int half = D >> 1;
    int opp = (d < half) ? (d + half) : (d - half);
    int64_t other = idx - d + opp;
    int angle = (t - prefix) * D;
    float qi = bf16_to_f32(gq[idx]);
    float qo = bf16_to_f32(gq[other]);
    float ki = bf16_to_f32(gk[idx]);
    float ko = bf16_to_f32(gk[other]);
    float cv = c[angle + d];
    float sv = s[angle + opp];
    float qr = __fmul_rn(qo, sv);
    float kr = __fmul_rn(ko, sv);
    if (d >= half) {
        qr = -qr;
        kr = -kr;
    }
    gqkv[base + d] = f32_to_bf16(__fadd_rn(__fmul_rn(qi, cv), qr));
    gqkv[base + C + d] = f32_to_bf16(__fadd_rn(__fmul_rn(ki, cv), kr));
}

// ---------------------------------------------------------------------------
// Warp / 128-thread block reductions and exact GELU math
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* smem_warps) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem_warps[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 4) ? smem_warps[threadIdx.x] : 0.0f;
    if (warp == 0) total = warp_sum(total);
    if (threadIdx.x == 0) smem_warps[0] = total;
    __syncthreads();
    float out = smem_warps[0];
    // Prevent warp 0 from entering a subsequent block_sum_128 call and overwriting
    // smem_warps[0] before warps 1..3 finish reading it (shared-memory WAR race).
    __syncthreads();
    return out;
}

__device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float gelu_grad_exact(float x) {
    float cdf = 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
    float pdf = 0.39894228040143267794f * expf(-0.5f * x * x);
    return cdf + x * pdf;
}

// ---------------------------------------------------------------------------
// Fused Centered GELU (H <= 512, 128 threads/block, 1 block/row)
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void centered_gelu_fwd_impl(
    const T* __restrict__ x, T* __restrict__ out, int rows, int H
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[4];
    float g_reg[4];
    float sum = 0.0f;
    int64_t off = (int64_t)row * H;
    int k = 0;
    for (int c = threadIdx.x; c < H; c += 128, ++k) {
        float gv = gelu_exact(load_f32(x, off + c));
        g_reg[k] = gv;
        sum += gv;
    }
    float mu = block_sum_128(sum, red) / (float)H;
    k = 0;
    for (int c = threadIdx.x; c < H; c += 128, ++k) {
        store_f32(out, off + c, g_reg[k] - mu);
    }
}

template <typename T>
__device__ __forceinline__ void centered_gelu_bwd_impl(
    const T* __restrict__ x, const T* __restrict__ grad_out,
    T* __restrict__ grad_x, int rows, int H
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[4];
    float dy_reg[4];
    float sum = 0.0f;
    int64_t off = (int64_t)row * H;
    int k = 0;
    for (int c = threadIdx.x; c < H; c += 128, ++k) {
        float dy = load_f32(grad_out, off + c);
        dy_reg[k] = dy;
        sum += dy;
    }
    float mu = block_sum_128(sum, red) / (float)H;
    k = 0;
    for (int c = threadIdx.x; c < H; c += 128, ++k) {
        float xv = load_f32(x, off + c);
        store_f32(grad_x, off + c, (dy_reg[k] - mu) * gelu_grad_exact(xv));
    }
}

extern "C" __global__ void centered_gelu_f32_fwd(const float* x, float* out, int rows, int H) {
    centered_gelu_fwd_impl(x, out, rows, H);
}
extern "C" __global__ void centered_gelu_f32_bwd(const float* x, const float* grad_out, float* grad_x, int rows, int H) {
    centered_gelu_bwd_impl(x, grad_out, grad_x, rows, H);
}
extern "C" __global__ void centered_gelu_bf16_fwd(const uint16_t* x, uint16_t* out, int rows, int H) {
    centered_gelu_fwd_impl(x, out, rows, H);
}
extern "C" __global__ void centered_gelu_bf16_bwd(const uint16_t* x, const uint16_t* grad_out, uint16_t* grad_x, int rows, int H) {
    centered_gelu_bwd_impl(x, grad_out, grad_x, rows, H);
}

// ---------------------------------------------------------------------------
// Fused LayerScale + Residual Add + LayerNorm (C <= 512, 128 threads/block)
//   h_new    = hidden + float(residual) * lambda
//   norm_out = LayerNorm(h_new, weight, bias, eps)
// ---------------------------------------------------------------------------
template <typename ResT, typename NormOutT>
__device__ __forceinline__ void layerscale_add_layernorm_fwd_impl(
    const ResT* __restrict__ residual,
    const float* __restrict__ hidden,
    const float* __restrict__ lambda,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ h_new,
    NormOutT* __restrict__ norm_out,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int rows, int C, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float red[4];
    float h_reg[4];
    int64_t off = (int64_t)row * C;
    float sum = 0.0f;
    int k = 0;
    for (int c = threadIdx.x; c < C; c += 128, ++k) {
        float h = hidden[off + c] + load_f32(residual, off + c) * lambda[c];
        h_reg[k] = h;
        h_new[off + c] = h;
        sum += h;
    }
    float mu = block_sum_128(sum, red) / (float)C;
    float var_sum = 0.0f;
    k = 0;
    for (int c = threadIdx.x; c < C; c += 128, ++k) {
        float d = h_reg[k] - mu;
        var_sum += d * d;
    }
    float rstd = rsqrtf(block_sum_128(var_sum, red) / (float)C + eps);
    k = 0;
    for (int c = threadIdx.x; c < C; c += 128, ++k) {
        store_f32(norm_out, off + c, (h_reg[k] - mu) * rstd * weight[c] + bias[c]);
    }
    if (threadIdx.x == 0) {
        if (mean_out != nullptr) mean_out[row] = mu;
        if (rstd_out != nullptr) rstd_out[row] = rstd;
    }
}

template <typename ResT, typename NormGradT>
__device__ __forceinline__ void layerscale_add_layernorm_bwd_impl(
    const ResT* __restrict__ residual,
    const float* __restrict__ h_new,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const float* __restrict__ lambda,
    const float* __restrict__ weight,
    const float* __restrict__ grad_h_new,
    const NormGradT* __restrict__ grad_norm,
    ResT* __restrict__ grad_residual,
    float* __restrict__ grad_hidden,
    float* __restrict__ grad_lambda,
    float* __restrict__ grad_weight,
    float* __restrict__ grad_bias,
    int rows, int C
) {
    __shared__ float red[4];
    float acc_dw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_dlam[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inv_c = 1.0f / (float)C;

    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        int64_t off = (int64_t)row * C;
        float mu = mean_in[row];
        float rstd = rstd_in[row];
        float xhat_reg[4];
        float gnw_reg[4];
        float ds = 0.0f, db = 0.0f;
        int k = 0;
        for (int c = threadIdx.x; c < C; c += 128, ++k) {
            float xhat = (h_new[off + c] - mu) * rstd;
            float gn = (grad_norm != nullptr) ? load_f32(grad_norm, off + c) : 0.0f;
            float gnw = gn * weight[c];
            xhat_reg[k] = xhat;
            gnw_reg[k] = gnw;
            ds += gnw * xhat;
            db += gnw;
            acc_dw[k] += gn * xhat;
            acc_db[k] += gn;
        }
        ds = block_sum_128(ds, red);
        db = block_sum_128(db, red);
        k = 0;
        for (int c = threadIdx.x; c < C; c += 128, ++k) {
            float d_h_norm = rstd * (gnw_reg[k] - (db + xhat_reg[k] * ds) * inv_c);
            float dh = d_h_norm + ((grad_h_new != nullptr) ? grad_h_new[off + c] : 0.0f);
            if (grad_hidden != nullptr) grad_hidden[off + c] = dh;
            if (grad_residual != nullptr) store_f32(grad_residual, off + c, dh * lambda[c]);
            acc_dlam[k] += dh * load_f32(residual, off + c);
        }
    }
    int k = 0;
    for (int c = threadIdx.x; c < C; c += 128, ++k) {
        if (grad_weight != nullptr) atomicAdd(&grad_weight[c], acc_dw[k]);
        if (grad_bias != nullptr) atomicAdd(&grad_bias[c], acc_db[k]);
        if (grad_lambda != nullptr) atomicAdd(&grad_lambda[c], acc_dlam[k]);
    }
}

extern "C" __global__ void layerscale_add_layernorm_f32_fwd(
    const float* residual, const float* hidden, const float* lambda,
    const float* weight, const float* bias, float* h_new, float* norm_out,
    float* mean_out, float* rstd_out, int rows, int C, float eps
) {
    layerscale_add_layernorm_fwd_impl(
        residual, hidden, lambda, weight, bias, h_new, norm_out, mean_out, rstd_out, rows, C, eps
    );
}
extern "C" __global__ void layerscale_add_layernorm_bf16_fwd(
    const uint16_t* residual, const float* hidden, const float* lambda,
    const float* weight, const float* bias, float* h_new, float* norm_out,
    float* mean_out, float* rstd_out, int rows, int C, float eps
) {
    layerscale_add_layernorm_fwd_impl(
        residual, hidden, lambda, weight, bias, h_new, norm_out, mean_out, rstd_out, rows, C, eps
    );
}
extern "C" __global__ void layerscale_add_layernorm_bf16_out_fwd(
    const uint16_t* residual, const float* hidden, const float* lambda,
    const float* weight, const float* bias, float* h_new, uint16_t* norm_out,
    float* mean_out, float* rstd_out, int rows, int C, float eps
) {
    layerscale_add_layernorm_fwd_impl(
        residual, hidden, lambda, weight, bias, h_new, norm_out, mean_out, rstd_out, rows, C, eps
    );
}
extern "C" __global__ void layerscale_add_layernorm_f32_bwd(
    const float* residual, const float* h_new, const float* mean_in, const float* rstd_in,
    const float* lambda, const float* weight, const float* grad_h_new, const float* grad_norm,
    float* grad_residual, float* grad_hidden, float* grad_lambda, float* grad_weight,
    float* grad_bias, int rows, int C
) {
    layerscale_add_layernorm_bwd_impl(
        residual, h_new, mean_in, rstd_in, lambda, weight, grad_h_new, grad_norm,
        grad_residual, grad_hidden, grad_lambda, grad_weight, grad_bias, rows, C
    );
}
extern "C" __global__ void layerscale_add_layernorm_bf16_bwd(
    const uint16_t* residual, const float* h_new, const float* mean_in, const float* rstd_in,
    const float* lambda, const float* weight, const float* grad_h_new, const float* grad_norm,
    uint16_t* grad_residual, float* grad_hidden, float* grad_lambda, float* grad_weight,
    float* grad_bias, int rows, int C
) {
    layerscale_add_layernorm_bwd_impl(
        residual, h_new, mean_in, rstd_in, lambda, weight, grad_h_new, grad_norm,
        grad_residual, grad_hidden, grad_lambda, grad_weight, grad_bias, rows, C
    );
}
extern "C" __global__ void layerscale_add_layernorm_bf16_out_bwd(
    const uint16_t* residual, const float* h_new, const float* mean_in, const float* rstd_in,
    const float* lambda, const float* weight, const float* grad_h_new, const uint16_t* grad_norm,
    uint16_t* grad_residual, float* grad_hidden, float* grad_lambda, float* grad_weight,
    float* grad_bias, int rows, int C
) {
    layerscale_add_layernorm_bwd_impl(
        residual, h_new, mean_in, rstd_in, lambda, weight, grad_h_new, grad_norm,
        grad_residual, grad_hidden, grad_lambda, grad_weight, grad_bias, rows, C
    );
}

// ---------------------------------------------------------------------------
// Fused calibrated camera rays for MeshPoseHead ([B, 2, fh*fw, 10] FP32)
// ---------------------------------------------------------------------------
extern "C" __global__ void calibrated_rays_f32(
    const float* __restrict__ inv_intrinsics,  // [B, 2, 3, 3]
    const float* __restrict__ world_to_camera, // [B, 2, 4, 4]
    const float* __restrict__ resolution,      // [B, 2, 2]
    const float* __restrict__ camera_centers,  // [B, 2, 3]
    const float* __restrict__ near_plane,      // [B, 2]
    const float* __restrict__ far_plane,       // [B, 2]
    const float* __restrict__ center,          // [B, 3]
    const float* __restrict__ scale,           // [B]
    float* __restrict__ out,                   // [B, 2, fh*fw, 10]
    int B, int fh, int fw
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t hw = (int64_t)fh * fw;
    int64_t total = (int64_t)B * 2 * hw;
    if (idx >= total) return;
    int p = (int)(idx % hw);
    int bv = (int)(idx / hw);
    int b = bv >> 1;
    int y = p / fw;
    int x = p - y * fw;

    float u = ((float)x + 0.5f) / (float)fw;
    float v = ((float)y + 0.5f) / (float)fh;
    const float* res = resolution + bv * 2;
    float px = u * res[0];
    float py = v * res[1];

    const float* Kinv = inv_intrinsics + bv * 9;
    float rcx = Kinv[0] * px + Kinv[1] * py + Kinv[2];
    float rcy = Kinv[3] * px + Kinv[4] * py + Kinv[5];
    float rcz = Kinv[6] * px + Kinv[7] * py + Kinv[8];

    const float* W = world_to_camera + bv * 16;
    float rx = rcx * W[0] + rcy * W[4] + rcz * W[8];
    float ry = rcx * W[1] + rcy * W[5] + rcz * W[9];
    float rz = rcx * W[2] + rcy * W[6] + rcz * W[10];
    float inv_rn = 1.0f / fmaxf(sqrtf(rx * rx + ry * ry + rz * rz), 1e-12f);
    float inv_scale = 1.0f / scale[b];
    const float* cc = camera_centers + bv * 3;
    const float* cen = center + b * 3;

    float* o = out + idx * 10;
    o[0] = rx * inv_rn;
    o[1] = ry * inv_rn;
    o[2] = rz * inv_rn;
    o[3] = (cc[0] - cen[0]) * inv_scale;
    o[4] = (cc[1] - cen[1]) * inv_scale;
    o[5] = (cc[2] - cen[2]) * inv_scale;
    o[6] = u * 2.0f - 1.0f;
    o[7] = v * 2.0f - 1.0f;
    o[8] = near_plane[bv] * inv_scale;
    o[9] = far_plane[bv] * inv_scale;
}
