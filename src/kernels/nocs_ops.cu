// Fused Blackwell/Ampere CUDA kernels for Tier 2/3 NocsPoseNet:
//   1. Exact align_corners=False bilinear2d upsample fwd + ZERO-ATOMIC gather bwd (FP32 & BF16)
//      (fixes PyTorch 2.8+cu128 15x-23x NCHW upsample_bilinear2d slowdown + atomicAdd bwd contention).
//   2. Fused GroupNorm + optional residual Add + exact GELU fwd & bwd (FP32 & BF16, NCHW).
//   3. Single-pass fused NOCS/Attn/Depth/BCE/Soft-Dice pixel loss + metrics fwd & bwd (FP32).
//   4. Single-pass fused eroded-foreground spatial smoothness loss fwd & bwd (FP32).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Precision helpers (pure uint16_t BF16 round-to-nearest-even)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float nocs_bf16_to_f32(uint16_t h) {
    return __uint_as_float(uint32_t(h) << 16);
}

__device__ __forceinline__ uint16_t nocs_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

template <typename T>
__device__ __forceinline__ float nocs_load(const T* p, int64_t idx);
template <>
__device__ __forceinline__ float nocs_load<float>(const float* p, int64_t idx) {
    return p[idx];
}
template <>
__device__ __forceinline__ float nocs_load<uint16_t>(const uint16_t* p, int64_t idx) {
    return nocs_bf16_to_f32(p[idx]);
}

template <typename T>
__device__ __forceinline__ void nocs_store(T* p, int64_t idx, float v);
template <>
__device__ __forceinline__ void nocs_store<float>(float* p, int64_t idx, float v) {
    p[idx] = v;
}
template <>
__device__ __forceinline__ void nocs_store<uint16_t>(uint16_t* p, int64_t idx, float v) {
    p[idx] = nocs_f32_to_bf16(v);
}

__device__ __forceinline__ float nocs_block_sum_256(float v, float* shared) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < 8) ? shared[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) shared[0] = v;
    }
    __syncthreads();
    float out = shared[0];
    // Guard against shared-memory WAR race across back-to-back reductions reusing `shared`.
    __syncthreads();
    return out;
}

__device__ __forceinline__ float exact_gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float exact_gelu_grad(float x) {
    const float inv_sqrt2 = 0.70710678118654752440f;
    const float inv_sqrt2pi = 0.39894228040143267794f;
    float cdf = 0.5f * (1.0f + erff(x * inv_sqrt2));
    float pdf = expf(-0.5f * x * x) * inv_sqrt2pi;
    return cdf + x * pdf;
}

// ---------------------------------------------------------------------------
// 1. Exact align_corners=False bilinear2d upsample fwd + ZERO-ATOMIC gather bwd
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void bilinear2d_fwd_impl(
    const T* __restrict__ x,
    T* __restrict__ y,
    int NC, int Hi, int Wi, int Ho, int Wo
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t hw_o = (int64_t)Ho * Wo;
    int64_t total = (int64_t)NC * hw_o;
    if (idx >= total) return;

    int64_t nc = idx / hw_o;
    int rem = (int)(idx - nc * hw_o);
    int oh = rem / Wo;
    int ow = rem - oh * Wo;

    float sh = (float)Hi / (float)Ho;
    float sw = (float)Wi / (float)Wo;
    float fy = ((float)oh + 0.5f) * sh - 0.5f;
    float fx = ((float)ow + 0.5f) * sw - 0.5f;
    fy = fminf(fmaxf(fy, 0.0f), (float)(Hi - 1));
    fx = fminf(fmaxf(fx, 0.0f), (float)(Wi - 1));

    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = (y0 + 1 < Hi) ? (y0 + 1) : (Hi - 1);
    int x1 = (x0 + 1 < Wi) ? (x0 + 1) : (Wi - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;

    int64_t base = nc * (int64_t)(Hi * Wi);
    float v00 = nocs_load(x, base + (int64_t)y0 * Wi + x0);
    float v01 = nocs_load(x, base + (int64_t)y0 * Wi + x1);
    float v10 = nocs_load(x, base + (int64_t)y1 * Wi + x0);
    float v11 = nocs_load(x, base + (int64_t)y1 * Wi + x1);

    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    nocs_store(y, idx, top + wy * (bot - top));
}

template <typename T>
__device__ __forceinline__ void bilinear2d_bwd_gather_impl(
    const T* __restrict__ gy,
    T* __restrict__ gx,
    int NC, int Hi, int Wi, int Ho, int Wo
) {
    // One thread per INPUT element (nc, ih, iw): gathers all contributing output grads.
    // ZERO atomicAdd -> deterministic, contention-free, bandwidth-limited!
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t hw_i = (int64_t)Hi * Wi;
    int64_t total = (int64_t)NC * hw_i;
    if (idx >= total) return;

    int64_t nc = idx / hw_i;
    int rem = (int)(idx - nc * hw_i);
    int ih = rem / Wi;
    int iw = rem - ih * Wi;

    float sh = (float)Hi / (float)Ho;
    float sw = (float)Wi / (float)Wo;
    float inv_sh = (float)Ho / (float)Hi;
    float inv_sw = (float)Wo / (float)Wi;

    int oh_lo = (ih == 0) ? 0 : max(0, (int)floorf(((float)(ih - 1) + 0.5f) * inv_sh - 0.5f) - 1);
    int oh_hi = (ih == Hi - 1) ? (Ho - 1) : min(Ho - 1, (int)ceilf(((float)(ih + 1) + 0.5f) * inv_sh - 0.5f) + 1);
    int ow_lo = (iw == 0) ? 0 : max(0, (int)floorf(((float)(iw - 1) + 0.5f) * inv_sw - 0.5f) - 1);
    int ow_hi = (iw == Wi - 1) ? (Wo - 1) : min(Wo - 1, (int)ceilf(((float)(iw + 1) + 0.5f) * inv_sw - 0.5f) + 1);

    int64_t obase = nc * (int64_t)(Ho * Wo);
    float acc = 0.0f;

    for (int oh = oh_lo; oh <= oh_hi; ++oh) {
        float fy = fminf(fmaxf(((float)oh + 0.5f) * sh - 0.5f, 0.0f), (float)(Hi - 1));
        int y0 = (int)floorf(fy);
        int y1 = (y0 + 1 < Hi) ? (y0 + 1) : (Hi - 1);
        float wy = fy - (float)y0;
        float cy = ((y0 == ih) ? (1.0f - wy) : 0.0f) + ((y1 == ih) ? wy : 0.0f);
        if (cy == 0.0f) continue;

        int64_t row_off = obase + (int64_t)oh * Wo;
        float row_acc = 0.0f;
        for (int ow = ow_lo; ow <= ow_hi; ++ow) {
            float fx = fminf(fmaxf(((float)ow + 0.5f) * sw - 0.5f, 0.0f), (float)(Wi - 1));
            int x0 = (int)floorf(fx);
            int x1 = (x0 + 1 < Wi) ? (x0 + 1) : (Wi - 1);
            float wx = fx - (float)x0;
            float cx = ((x0 == iw) ? (1.0f - wx) : 0.0f) + ((x1 == iw) ? wx : 0.0f);
            if (cx != 0.0f) {
                row_acc += cx * nocs_load(gy, row_off + ow);
            }
        }
        acc += cy * row_acc;
    }
    nocs_store(gx, idx, acc);
}

extern "C" __global__ void nocs_bilinear2d_f32_fwd(
    const float* x, float* y, int NC, int Hi, int Wi, int Ho, int Wo
) {
    bilinear2d_fwd_impl(x, y, NC, Hi, Wi, Ho, Wo);
}
extern "C" __global__ void nocs_bilinear2d_bf16_fwd(
    const uint16_t* x, uint16_t* y, int NC, int Hi, int Wi, int Ho, int Wo
) {
    bilinear2d_fwd_impl(x, y, NC, Hi, Wi, Ho, Wo);
}
extern "C" __global__ void nocs_bilinear2d_f32_bwd(
    const float* gy, float* gx, int NC, int Hi, int Wi, int Ho, int Wo
) {
    bilinear2d_bwd_gather_impl(gy, gx, NC, Hi, Wi, Ho, Wo);
}
extern "C" __global__ void nocs_bilinear2d_bf16_bwd(
    const uint16_t* gy, uint16_t* gx, int NC, int Hi, int Wi, int Ho, int Wo
) {
    bilinear2d_bwd_gather_impl(gy, gx, NC, Hi, Wi, Ho, Wo);
}

// ---------------------------------------------------------------------------
// 2. Fused GroupNorm + optional residual Add(skip) + exact GELU (NCHW, FP32 & BF16)
//    One CTA (256 threads) per (n, group). Recomputes GN affine in bwd -> zero extra saved activations!
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void groupnorm_gelu_fwd_impl(
    const T* __restrict__ x,          // [N, C, H, W]
    const T* __restrict__ skip,       // optional [N, C, H, W] or nullptr
    const float* __restrict__ weight, // [C] FP32
    const float* __restrict__ bias,   // [C] FP32
    T* __restrict__ out,              // [N, C, H, W]
    float* __restrict__ mean_out,     // [N, G] or nullptr
    float* __restrict__ rstd_out,     // [N, G] or nullptr
    int N, int C, int HW, int G, float eps
) {
    int ng = blockIdx.x;
    if (ng >= N * G) return;
    int n = ng / G;
    int g = ng - n * G;
    int cpg = C / G;
    int c_start = g * cpg;
    int group_elems = cpg * HW;
    int64_t base = ((int64_t)n * C + c_start) * HW;

    __shared__ float sh_sum[8];
    __shared__ float sh_sq[8];

    // Shift by first element for cancellation-free FP32 single-pass variance
    float shift = nocs_load(x, base);
    float s = 0.0f;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < group_elems; i += 256) {
        float v = nocs_load(x, base + i) - shift;
        s += v;
        sq += v * v;
    }
    float total_s = nocs_block_sum_256(s, sh_sum);
    float total_sq = nocs_block_sum_256(sq, sh_sq);
    float inv_m = 1.0f / (float)group_elems;
    float mu_rel = total_s * inv_m;
    float mu = shift + mu_rel;
    float var = fmaxf(total_sq * inv_m - mu_rel * mu_rel, 0.0f);
    float rstd = rsqrtf(var + eps);

    if (threadIdx.x == 0) {
        if (mean_out != nullptr) mean_out[ng] = mu;
        if (rstd_out != nullptr) rstd_out[ng] = rstd;
    }

    for (int i = threadIdx.x; i < group_elems; i += 256) {
        int c_local = i / HW;
        int c = c_start + c_local;
        float v = nocs_load(x, base + i);
        float y = (v - mu) * rstd * weight[c] + bias[c];
        if (skip != nullptr) {
            y += nocs_load(skip, base + i);
        }
        nocs_store(out, base + i, exact_gelu(y));
    }
}

template <typename T>
__device__ __forceinline__ void groupnorm_gelu_bwd_impl(
    const T* __restrict__ x,           // [N, C, H, W]
    const T* __restrict__ skip,        // optional [N, C, H, W] or nullptr
    const float* __restrict__ weight,  // [C] FP32
    const float* __restrict__ bias,    // [C] FP32
    const float* __restrict__ mean_in, // [N, G]
    const float* __restrict__ rstd_in, // [N, G]
    const T* __restrict__ grad_out,    // [N, C, H, W]
    T* __restrict__ grad_x,            // [N, C, H, W] or nullptr
    T* __restrict__ grad_skip,         // [N, C, H, W] or nullptr
    float* __restrict__ grad_weight,   // [C] zero-initialized FP32 or nullptr
    float* __restrict__ grad_bias,     // [C] zero-initialized FP32 or nullptr
    int N, int C, int HW, int G
) {
    int ng = blockIdx.x;
    if (ng >= N * G) return;
    int n = ng / G;
    int g = ng - n * G;
    int cpg = C / G;
    int c_start = g * cpg;
    int group_elems = cpg * HW;
    int64_t base = ((int64_t)n * C + c_start) * HW;

    float mu = mean_in[ng];
    float rstd = rstd_in[ng];

    __shared__ float sh_ds[8];
    __shared__ float sh_db[8];

    // Pass 1: per-channel (dw, db) and group-wide (ds, db_norm) reductions
    float ds_acc = 0.0f;
    float db_acc = 0.0f;
    for (int c_local = 0; c_local < cpg; ++c_local) {
        int c = c_start + c_local;
        float w = weight[c];
        float b = bias[c];
        int64_t c_base = base + (int64_t)c_local * HW;
        float dw_c = 0.0f;
        float db_c = 0.0f;
        for (int p = threadIdx.x; p < HW; p += 256) {
            float xv = nocs_load(x, c_base + p);
            float xhat = (xv - mu) * rstd;
            float pre = xhat * w + b + ((skip != nullptr) ? nocs_load(skip, c_base + p) : 0.0f);
            float dy = nocs_load(grad_out, c_base + p) * exact_gelu_grad(pre);
            if (grad_skip != nullptr) {
                nocs_store(grad_skip, c_base + p, dy);
            }
            dw_c += dy * xhat;
            db_c += dy;
        }
        float dw_sum = nocs_block_sum_256(dw_c, sh_ds);
        float db_sum = nocs_block_sum_256(db_c, sh_db);
        if (threadIdx.x == 0) {
            if (grad_weight != nullptr) atomicAdd(&grad_weight[c], dw_sum);
            if (grad_bias != nullptr) atomicAdd(&grad_bias[c], db_sum);
            ds_acc += dw_sum * w;
            db_acc += db_sum * w;
        }
    }
    if (grad_x == nullptr) return;

    __shared__ float sh_group[2];
    if (threadIdx.x == 0) {
        float inv_m = 1.0f / (float)group_elems;
        sh_group[0] = ds_acc * inv_m;
        sh_group[1] = db_acc * inv_m;
    }
    __syncthreads();
    float ds_mean = sh_group[0];
    float db_mean = sh_group[1];

    // Pass 2: compute grad_x
    for (int i = threadIdx.x; i < group_elems; i += 256) {
        int c_local = i / HW;
        int c = c_start + c_local;
        float w = weight[c];
        float b = bias[c];
        float xv = nocs_load(x, base + i);
        float xhat = (xv - mu) * rstd;
        float pre = xhat * w + b + ((skip != nullptr) ? nocs_load(skip, base + i) : 0.0f);
        float dy = nocs_load(grad_out, base + i) * exact_gelu_grad(pre);
        float dx = rstd * (dy * w - db_mean - xhat * ds_mean);
        nocs_store(grad_x, base + i, dx);
    }
}

extern "C" __global__ void nocs_groupnorm_gelu_f32_fwd(
    const float* x, const float* skip, const float* weight, const float* bias,
    float* out, float* mean_out, float* rstd_out, int N, int C, int HW, int G, float eps
) {
    groupnorm_gelu_fwd_impl(x, skip, weight, bias, out, mean_out, rstd_out, N, C, HW, G, eps);
}
extern "C" __global__ void nocs_groupnorm_gelu_bf16_fwd(
    const uint16_t* x, const uint16_t* skip, const float* weight, const float* bias,
    uint16_t* out, float* mean_out, float* rstd_out, int N, int C, int HW, int G, float eps
) {
    groupnorm_gelu_fwd_impl(x, skip, weight, bias, out, mean_out, rstd_out, N, C, HW, G, eps);
}
extern "C" __global__ void nocs_groupnorm_gelu_f32_bwd(
    const float* x, const float* skip, const float* weight, const float* bias,
    const float* mean_in, const float* rstd_in, const float* grad_out,
    float* grad_x, float* grad_skip, float* grad_weight, float* grad_bias,
    int N, int C, int HW, int G
) {
    groupnorm_gelu_bwd_impl(
        x, skip, weight, bias, mean_in, rstd_in, grad_out, grad_x, grad_skip, grad_weight, grad_bias, N, C, HW, G
    );
}
extern "C" __global__ void nocs_groupnorm_gelu_bf16_bwd(
    const uint16_t* x, const uint16_t* skip, const float* weight, const float* bias,
    const float* mean_in, const float* rstd_in, const uint16_t* grad_out,
    uint16_t* grad_x, uint16_t* grad_skip, float* grad_weight, float* grad_bias,
    int N, int C, int HW, int G
) {
    groupnorm_gelu_bwd_impl(
        x, skip, weight, bias, mean_in, rstd_in, grad_out, grad_x, grad_skip, grad_weight, grad_bias, N, C, HW, G
    );
}

// ---------------------------------------------------------------------------
// 3. Single-pass fused NOCS/Attn/Depth/BCE/Soft-Dice pixel loss + metrics (FP32)
//    Matches compute_nocs_loss (model.py:413-484) to FP32 machine precision!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float smooth_l1_val(float diff, float beta) {
    float a = fabsf(diff);
    return (a < beta) ? (0.5f * a * a / beta) : (a - 0.5f * beta);
}

__device__ __forceinline__ float smooth_l1_grad(float diff, float beta) {
    float a = fabsf(diff);
    if (a < beta) return diff / beta;
    return (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
}

// Accumulates into `sums[12]` (FP32, zero-initialized) and per-image `dice_stats[2*BV]` (inter, denom):
//   sums[0] = n_valid
//   sums[1] = loss_nocs_dir * n_valid
//   sums[2] = loss_nocs_unc * n_valid
//   sums[3] = loss_attn * n_valid
//   sums[4] = loss_z_dir * n_valid
//   sums[5] = loss_z_unc * n_valid
//   sums[6] = bce_sum (divide by BV*HW)
//   sums[7] = nocs_l1 * n_valid
//   sums[8] = attn_l1 * n_valid
//   sums[9] = z_l1 * n_valid
//   sums[10] = fg_iou_inter
//   sums[11] = fg_iou_union
extern "C" __global__ void nocs_pixel_loss_fwd_f32(
    const float* __restrict__ pred_n,    // [BV, 3, HW]
    const float* __restrict__ pred_na,   // [BV, 3, HW]
    const float* __restrict__ pred_z,    // [BV, 1, HW]
    const float* __restrict__ log_sn,    // [BV, 1, HW]
    const float* __restrict__ log_sz,    // [BV, 1, HW]
    const float* __restrict__ fg_logit,  // [BV, 1, HW]
    const float* __restrict__ gt_n,      // [BV, 3, HW]
    const float* __restrict__ gt_z,      // [BV, 1, HW]
    const float* __restrict__ gt_v,      // [BV, 1, HW]
    const float* __restrict__ gt_fg,     // [BV, 1, HW]
    float* __restrict__ sums,            // [12] zero-init
    float* __restrict__ dice_stats,      // [BV, 2] (inter, denom)
    int BV, int HW, float unc_reg
) {
    int bv = blockIdx.x;
    if (bv >= BV) return;

    __shared__ float sh[8];
    float acc[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float d_inter = 0.0f;
    float d_denom = 0.0f;

    int64_t b1 = (int64_t)bv * HW;
    int64_t b3 = (int64_t)bv * 3 * HW;

    for (int p = threadIdx.x; p < HW; p += 256) {
        float v = gt_v[b1 + p];
        if (v != 0.0f) {
            float dn0 = pred_n[b3 + 0 * HW + p] - gt_n[b3 + 0 * HW + p];
            float dn1 = pred_n[b3 + 1 * HW + p] - gt_n[b3 + 1 * HW + p];
            float dn2 = pred_n[b3 + 2 * HW + p] - gt_n[b3 + 2 * HW + p];
            float err_n = (smooth_l1_val(dn0, 0.025f) + smooth_l1_val(dn1, 0.025f) + smooth_l1_val(dn2, 0.025f)) * (1.0f / 3.0f);
            float sn = log_sn[b1 + p];
            float exp_neg_sn = expf(-sn);

            float da0 = pred_na[b3 + 0 * HW + p] - gt_n[b3 + 0 * HW + p];
            float da1 = pred_na[b3 + 1 * HW + p] - gt_n[b3 + 1 * HW + p];
            float da2 = pred_na[b3 + 2 * HW + p] - gt_n[b3 + 2 * HW + p];
            float err_a = (smooth_l1_val(da0, 0.05f) + smooth_l1_val(da1, 0.05f) + smooth_l1_val(da2, 0.05f)) * (1.0f / 3.0f);

            float dz = pred_z[b1 + p] - gt_z[b1 + p];
            float err_z = smooth_l1_val(dz, 0.025f);
            float sz = log_sz[b1 + p];
            float exp_neg_sz = expf(-sz);

            acc[0] += v;
            acc[1] += err_n * v;
            acc[2] += (exp_neg_sn * err_n + unc_reg * sn) * v;
            acc[3] += err_a * v;
            acc[4] += err_z * v;
            acc[5] += (exp_neg_sz * err_z + unc_reg * sz) * v;
            acc[7] += (fabsf(dn0) + fabsf(dn1) + fabsf(dn2)) * (1.0f / 3.0f) * v;
            acc[8] += (fabsf(da0) + fabsf(da1) + fabsf(da2)) * (1.0f / 3.0f) * v;
            acc[9] += fabsf(dz) * v;
        }

        // Full-mesh silhouette BCE + Soft-Dice + IoU
        float fg_t = (gt_fg[b1 + p] > 0.5f) ? 1.0f : 0.0f;
        float logit = fg_logit[b1 + p];
        float max_l = fmaxf(logit, 0.0f);
        float bce = max_l - logit * fg_t + log1pf(expf(-fabsf(logit)));
        float fg_p = 1.0f / (1.0f + expf(-logit));

        acc[6] += bce;
        d_inter += fg_p * fg_t;
        d_denom += fg_p + fg_t;

        float pf_bin = (fg_p > 0.5f) ? 1.0f : 0.0f;
        acc[10] += pf_bin * fg_t;
        acc[11] += ((pf_bin + fg_t) > 0.5f) ? 1.0f : 0.0f;
    }

    float di = nocs_block_sum_256(d_inter, sh);
    float dd = nocs_block_sum_256(d_denom, sh);
    if (threadIdx.x == 0) {
        dice_stats[bv * 2 + 0] = di;
        dice_stats[bv * 2 + 1] = dd;
    }

    for (int k = 0; k < 12; ++k) {
        float val = nocs_block_sum_256(acc[k], sh);
        if (threadIdx.x == 0 && val != 0.0f) {
            atomicAdd(&sums[k], val);
        }
    }
}

extern "C" __global__ void nocs_pixel_loss_bwd_f32(
    const float* __restrict__ pred_n,
    const float* __restrict__ pred_na,
    const float* __restrict__ pred_z,
    const float* __restrict__ log_sn,
    const float* __restrict__ log_sz,
    const float* __restrict__ fg_logit,
    const float* __restrict__ gt_n,
    const float* __restrict__ gt_z,
    const float* __restrict__ gt_v,
    const float* __restrict__ gt_fg,
    const float* __restrict__ sums,       // [12], sums[0] = n_valid
    const float* __restrict__ dice_stats, // [BV, 2]
    const float* __restrict__ grad_total, // scalar GPU tensor!
    float* __restrict__ g_pred_n,
    float* __restrict__ g_pred_na,
    float* __restrict__ g_pred_z,
    float* __restrict__ g_log_sn,
    float* __restrict__ g_log_sz,
    float* __restrict__ g_fg_logit,
    int BV, int HW,
    float unc_reg, float attn_w, float depth_w, float mask_w
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)BV * HW;
    if (idx >= total) return;

    int bv = (int)(idx / HW);
    int p = (int)(idx - (int64_t)bv * HW);
    int64_t b1 = idx;
    int64_t b3 = (int64_t)bv * 3 * HW;

    float g_scale = grad_total[0];
    float inv_nv = g_scale / fmaxf(sums[0], 1.0f);
    float v = gt_v[b1];

    if (v != 0.0f) {
        float sn = log_sn[b1];
        float exp_neg_sn = expf(-sn);
        float w_n = (0.65f + 0.35f * exp_neg_sn) * v * inv_nv * (1.0f / 3.0f);

        float dn0 = pred_n[b3 + 0 * HW + p] - gt_n[b3 + 0 * HW + p];
        float dn1 = pred_n[b3 + 1 * HW + p] - gt_n[b3 + 1 * HW + p];
        float dn2 = pred_n[b3 + 2 * HW + p] - gt_n[b3 + 2 * HW + p];
        g_pred_n[b3 + 0 * HW + p] = w_n * smooth_l1_grad(dn0, 0.025f);
        g_pred_n[b3 + 1 * HW + p] = w_n * smooth_l1_grad(dn1, 0.025f);
        g_pred_n[b3 + 2 * HW + p] = w_n * smooth_l1_grad(dn2, 0.025f);

        float err_n = (smooth_l1_val(dn0, 0.025f) + smooth_l1_val(dn1, 0.025f) + smooth_l1_val(dn2, 0.025f)) * (1.0f / 3.0f);
        g_log_sn[b1] = 0.35f * (-exp_neg_sn * err_n + unc_reg) * v * inv_nv;

        float w_a = attn_w * v * inv_nv * (1.0f / 3.0f);
        float da0 = pred_na[b3 + 0 * HW + p] - gt_n[b3 + 0 * HW + p];
        float da1 = pred_na[b3 + 1 * HW + p] - gt_n[b3 + 1 * HW + p];
        float da2 = pred_na[b3 + 2 * HW + p] - gt_n[b3 + 2 * HW + p];
        g_pred_na[b3 + 0 * HW + p] = w_a * smooth_l1_grad(da0, 0.05f);
        g_pred_na[b3 + 1 * HW + p] = w_a * smooth_l1_grad(da1, 0.05f);
        g_pred_na[b3 + 2 * HW + p] = w_a * smooth_l1_grad(da2, 0.05f);

        float sz = log_sz[b1];
        float exp_neg_sz = expf(-sz);
        float dz = pred_z[b1] - gt_z[b1];
        float err_z = smooth_l1_val(dz, 0.025f);
        g_pred_z[b1] = depth_w * (0.65f + 0.35f * exp_neg_sz) * smooth_l1_grad(dz, 0.025f) * v * inv_nv;
        g_log_sz[b1] = depth_w * 0.35f * (-exp_neg_sz * err_z + unc_reg) * v * inv_nv;
    } else {
        g_pred_n[b3 + 0 * HW + p] = 0.0f;
        g_pred_n[b3 + 1 * HW + p] = 0.0f;
        g_pred_n[b3 + 2 * HW + p] = 0.0f;
        g_pred_na[b3 + 0 * HW + p] = 0.0f;
        g_pred_na[b3 + 1 * HW + p] = 0.0f;
        g_pred_na[b3 + 2 * HW + p] = 0.0f;
        g_pred_z[b1] = 0.0f;
        g_log_sn[b1] = 0.0f;
        g_log_sz[b1] = 0.0f;
    }

    // BCE + Soft-Dice gradient wrt fg_logit
    float fg_t = (gt_fg[b1] > 0.5f) ? 1.0f : 0.0f;
    float logit = fg_logit[b1];
    float fg_p = 1.0f / (1.0f + expf(-logit));
    float g_bce = (fg_p - fg_t) / (float)total;

    float inter = dice_stats[bv * 2 + 0];
    float denom = dice_stats[bv * 2 + 1];
    float dp1 = denom + 1.0f;
    // d(1 - (2*inter+1)/(denom+1)) / d(fg_p) = -(2*fg_t*(denom+1) - (2*inter+1)) / (denom+1)^2
    float d_dice_dp = -(2.0f * fg_t * dp1 - (2.0f * inter + 1.0f)) / (dp1 * dp1 * (float)BV);
    float g_dice = d_dice_dp * fg_p * (1.0f - fg_p);

    g_fg_logit[b1] = g_scale * mask_w * 0.5f * (g_bce + g_dice);
}

// ---------------------------------------------------------------------------
// 4. Single-pass fused eroded-foreground spatial smoothness loss (FP32)
//    Fuses 3x3 min-pool erosion of (gt_fg > 0.5) + X/Y finite-diff L1 on nocs & z_rel.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float eroded_fg_at(
    const float* __restrict__ gt_fg, int64_t b1, int H, int W, int y, int x
) {
    // Exact match to -max_pool2d(-fg, 3, 1, 1): out-of-bounds pixels are ignored (-inf in max_pool).
    int y0 = max(0, y - 1);
    int y1 = min(H - 1, y + 1);
    int x0 = max(0, x - 1);
    int x1 = min(W - 1, x + 1);
    for (int yy = y0; yy <= y1; ++yy) {
        int64_t row = b1 + (int64_t)yy * W;
        for (int xx = x0; xx <= x1; ++xx) {
            if (gt_fg[row + xx] <= 0.5f) return 0.0f;
        }
    }
    return 1.0f;
}

// Accumulates into `sm_sums[6]` (FP32, zero-initialized):
//   [0] = my_sum, [1] = mx_sum, [2] = n_y_sum, [3] = n_x_sum, [4] = z_y_sum, [5] = z_x_sum
extern "C" __global__ void nocs_smooth_fwd_f32(
    const float* __restrict__ pred_n, // [BV, 3, H, W]
    const float* __restrict__ pred_z, // [BV, 1, H, W]
    const float* __restrict__ gt_fg,  // [BV, 1, H, W]
    float* __restrict__ sm_sums,      // [6] zero-init
    int BV, int H, int W
) {
    int bv = blockIdx.x;
    if (bv >= BV) return;
    int HW = H * W;
    int64_t b1 = (int64_t)bv * HW;
    int64_t b3 = (int64_t)bv * 3 * HW;

    __shared__ float sh[8];
    float acc[6] = {0, 0, 0, 0, 0, 0};

    for (int p = threadIdx.x; p < HW; p += 256) {
        int y = p / W;
        int x = p - y * W;
        float e0 = eroded_fg_at(gt_fg, b1, H, W, y, x);
        if (e0 == 0.0f) continue;

        if (y + 1 < H) {
            float ey = eroded_fg_at(gt_fg, b1, H, W, y + 1, x);
            if (ey > 0.5f) {
                int p2 = p + W;
                float dn = (fabsf(pred_n[b3 + 0 * HW + p2] - pred_n[b3 + 0 * HW + p]) +
                            fabsf(pred_n[b3 + 1 * HW + p2] - pred_n[b3 + 1 * HW + p]) +
                            fabsf(pred_n[b3 + 2 * HW + p2] - pred_n[b3 + 2 * HW + p])) * (1.0f / 3.0f);
                float dz = fabsf(pred_z[b1 + p2] - pred_z[b1 + p]);
                acc[0] += 1.0f;
                acc[2] += dn;
                acc[4] += dz;
            }
        }
        if (x + 1 < W) {
            float ex = eroded_fg_at(gt_fg, b1, H, W, y, x + 1);
            if (ex > 0.5f) {
                int p2 = p + 1;
                float dn = (fabsf(pred_n[b3 + 0 * HW + p2] - pred_n[b3 + 0 * HW + p]) +
                            fabsf(pred_n[b3 + 1 * HW + p2] - pred_n[b3 + 1 * HW + p]) +
                            fabsf(pred_n[b3 + 2 * HW + p2] - pred_n[b3 + 2 * HW + p])) * (1.0f / 3.0f);
                float dz = fabsf(pred_z[b1 + p2] - pred_z[b1 + p]);
                acc[1] += 1.0f;
                acc[3] += dn;
                acc[5] += dz;
            }
        }
    }
    for (int k = 0; k < 6; ++k) {
        float val = nocs_block_sum_256(acc[k], sh);
        if (threadIdx.x == 0 && val != 0.0f) {
            atomicAdd(&sm_sums[k], val);
        }
    }
}

__device__ __forceinline__ float sign_f32(float d) {
    return (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
}

// Adds smoothness gradients in-place onto g_pred_n & g_pred_z (zero atomics! Gather from 4 neighbors!).
extern "C" __global__ void nocs_smooth_bwd_add_f32(
    const float* __restrict__ pred_n,
    const float* __restrict__ pred_z,
    const float* __restrict__ gt_fg,
    const float* __restrict__ sm_sums,    // [6]
    const float* __restrict__ grad_total, // scalar GPU tensor
    float* __restrict__ g_pred_n,         // [BV, 3, H, W] (added in-place)
    float* __restrict__ g_pred_z,         // [BV, 1, H, W] (added in-place)
    int BV, int H, int W, float smooth_w
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int64_t total = (int64_t)BV * HW;
    if (idx >= total) return;

    int bv = (int)(idx / HW);
    int p = (int)(idx - (int64_t)bv * HW);
    int y = p / W;
    int x = p - y * W;
    int64_t b1 = (int64_t)bv * HW;

    float e0 = eroded_fg_at(gt_fg, b1, H, W, y, x);
    if (e0 == 0.0f) return;

    int64_t b3 = (int64_t)bv * 3 * HW;
    float gs = grad_total[0] * smooth_w * 0.5f;
    float wy_n = gs / (3.0f * fmaxf(sm_sums[0], 1.0f));
    float wx_n = gs / (3.0f * fmaxf(sm_sums[1], 1.0f));
    float wy_z = gs * 0.5f / fmaxf(sm_sums[0], 1.0f);
    float wx_z = gs * 0.5f / fmaxf(sm_sums[1], 1.0f);

    float gn0 = 0.0f, gn1 = 0.0f, gn2 = 0.0f, gz = 0.0f;
    float n0 = pred_n[b3 + 0 * HW + p];
    float n1 = pred_n[b3 + 1 * HW + p];
    float n2 = pred_n[b3 + 2 * HW + p];
    float zv = pred_z[b1 + p];

    // Edge (y-1, y): p is the '+' end
    if (y > 0 && eroded_fg_at(gt_fg, b1, H, W, y - 1, x) > 0.5f) {
        int q = p - W;
        gn0 += wy_n * sign_f32(n0 - pred_n[b3 + 0 * HW + q]);
        gn1 += wy_n * sign_f32(n1 - pred_n[b3 + 1 * HW + q]);
        gn2 += wy_n * sign_f32(n2 - pred_n[b3 + 2 * HW + q]);
        gz  += wy_z * sign_f32(zv - pred_z[b1 + q]);
    }
    // Edge (y, y+1): p is the '-' end
    if (y + 1 < H && eroded_fg_at(gt_fg, b1, H, W, y + 1, x) > 0.5f) {
        int q = p + W;
        gn0 -= wy_n * sign_f32(pred_n[b3 + 0 * HW + q] - n0);
        gn1 -= wy_n * sign_f32(pred_n[b3 + 1 * HW + q] - n1);
        gn2 -= wy_n * sign_f32(pred_n[b3 + 2 * HW + q] - n2);
        gz  -= wy_z * sign_f32(pred_z[b1 + q] - zv);
    }
    // Edge (x-1, x): p is the '+' end
    if (x > 0 && eroded_fg_at(gt_fg, b1, H, W, y, x - 1) > 0.5f) {
        int q = p - 1;
        gn0 += wx_n * sign_f32(n0 - pred_n[b3 + 0 * HW + q]);
        gn1 += wx_n * sign_f32(n1 - pred_n[b3 + 1 * HW + q]);
        gn2 += wx_n * sign_f32(n2 - pred_n[b3 + 2 * HW + q]);
        gz  += wx_z * sign_f32(zv - pred_z[b1 + q]);
    }
    // Edge (x, x+1): p is the '-' end
    if (x + 1 < W && eroded_fg_at(gt_fg, b1, H, W, y, x + 1) > 0.5f) {
        int q = p + 1;
        gn0 -= wx_n * sign_f32(pred_n[b3 + 0 * HW + q] - n0);
        gn1 -= wx_n * sign_f32(pred_n[b3 + 1 * HW + q] - n1);
        gn2 -= wx_n * sign_f32(pred_n[b3 + 2 * HW + q] - n2);
        gz  -= wx_z * sign_f32(pred_z[b1 + q] - zv);
    }

    g_pred_n[b3 + 0 * HW + p] += gn0;
    g_pred_n[b3 + 1 * HW + p] += gn1;
    g_pred_n[b3 + 2 * HW + p] += gn2;
    g_pred_z[b1 + p] += gz;
}

// ---------------------------------------------------------------------------
// 5. Fused QKV split+transpose [B, T, 3*H*D] -> Q,K,V [B, H, T, D] (no RoPE, for ViewBlocks!)
//    and fused attention output merge [B, H, T, D] -> [B, T, H*D] (FP32 & BF16)
//    Eliminates 36+ .transpose(1,2).contiguous() HBM copies per step!
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ void qkv_split_fwd_impl(
    const T* __restrict__ qkv, // [B, T, 3*H*D]
    T* __restrict__ oq,        // [B, H, T, D]
    T* __restrict__ ok,        // [B, H, T, D]
    T* __restrict__ ov,        // [B, H, T, D]
    int B, int T_len, int H, int D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * H * T_len * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int64_t tmp = idx / D;
    int t = (int)(tmp % T_len);
    tmp /= T_len;
    int h = (int)(tmp % H);
    int b = (int)(tmp / H);
    int C = H * D;
    int64_t base = ((int64_t)b * T_len + t) * (3 * C) + h * D + d;
    oq[idx] = qkv[base];
    ok[idx] = qkv[base + C];
    ov[idx] = qkv[base + 2 * C];
}

template <typename T>
__device__ __forceinline__ void qkv_split_bwd_impl(
    const T* __restrict__ gq,  // [B, H, T, D]
    const T* __restrict__ gk,  // [B, H, T, D]
    const T* __restrict__ gv,  // [B, H, T, D]
    T* __restrict__ gqkv,      // [B, T, 3*H*D]
    int B, int T_len, int H, int D
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * H * T_len * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    int64_t tmp = idx / D;
    int t = (int)(tmp % T_len);
    tmp /= T_len;
    int h = (int)(tmp % H);
    int b = (int)(tmp / H);
    int C = H * D;
    int64_t base = ((int64_t)b * T_len + t) * (3 * C) + h * D + d;
    gqkv[base] = gq[idx];
    gqkv[base + C] = gk[idx];
    gqkv[base + 2 * C] = gv[idx];
}

extern "C" __global__ void nocs_qkv_split_f32_fwd(const float* qkv, float* oq, float* ok, float* ov, int B, int T_len, int H, int D) {
    qkv_split_fwd_impl(qkv, oq, ok, ov, B, T_len, H, D);
}
extern "C" __global__ void nocs_qkv_split_bf16_fwd(const uint16_t* qkv, uint16_t* oq, uint16_t* ok, uint16_t* ov, int B, int T_len, int H, int D) {
    qkv_split_fwd_impl(qkv, oq, ok, ov, B, T_len, H, D);
}
extern "C" __global__ void nocs_qkv_split_f32_bwd(const float* gq, const float* gk, const float* gv, float* gqkv, int B, int T_len, int H, int D) {
    qkv_split_bwd_impl(gq, gk, gv, gqkv, B, T_len, H, D);
}
extern "C" __global__ void nocs_qkv_split_bf16_bwd(const uint16_t* gq, const uint16_t* gk, const uint16_t* gv, uint16_t* gqkv, int B, int T_len, int H, int D) {
    qkv_split_bwd_impl(gq, gk, gv, gqkv, B, T_len, H, D);
}

// ---------------------------------------------------------------------------
// 6. Single-pass fused RGB uint8 [N, Hs, Ws, 3] -> bilinear resize + optional H3 domain
//    randomization + ImageNet normalization -> [N, 3, Ho, Wo] FP32 (for PreparationStream!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float hash_u01(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)(x & 0x00ffffffu) * (1.0f / 16777216.0f);
}

// Per-image random H3 params packed in `aug_params[N, 16]` (prepared once on GPU, zero sync!):
//   [0] apply (>0.5), [1..3] bg_c1 RGB, [4..6] bg_c2 RGB, [7] cos(ang), [8] sin(ang),
//   [9] gamma, [10] contrast, [11..13] tint RGB, [14] bright, [15] sat
//   `noise_seed`: uint32_t per-step seed; `noise_stds[N]` per-image noise std in [0, 0.03].
extern "C" __global__ void nocs_resize_h3_norm_u8_f32(
    const uint8_t* __restrict__ src_rgb,    // [N, Hs, Ws, 3]
    const float*   __restrict__ fg_128,     // [N, Fh, Fw] or nullptr (no aug)
    const float*   __restrict__ aug_params, // [N, 16] or nullptr
    const float*   __restrict__ noise_stds, // [N] or nullptr
    float*         __restrict__ out_rgb,    // [N, 3, Ho, Wo]
    int N, int Hs, int Ws, int Fh, int Fw, int Ho, int Wo, uint32_t noise_seed
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t hw_o = (int64_t)Ho * Wo;
    int64_t total = (int64_t)N * hw_o;
    if (idx >= total) return;

    int n = (int)(idx / hw_o);
    int rem = (int)(idx - (int64_t)n * hw_o);
    int oh = rem / Wo;
    int ow = rem - oh * Wo;

    // 1. Exact align_corners=False bilinear sample from uint8 NHWC source
    float sh = (float)Hs / (float)Ho;
    float sw = (float)Ws / (float)Wo;
    float fy = fminf(fmaxf(((float)oh + 0.5f) * sh - 0.5f, 0.0f), (float)(Hs - 1));
    float fx = fminf(fmaxf(((float)ow + 0.5f) * sw - 0.5f, 0.0f), (float)(Ws - 1));
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    int y1 = (y0 + 1 < Hs) ? (y0 + 1) : (Hs - 1);
    int x1 = (x0 + 1 < Ws) ? (x0 + 1) : (Ws - 1);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    const uint8_t* img = src_rgb + (int64_t)n * Hs * Ws * 3;
    int64_t p00 = ((int64_t)y0 * Ws + x0) * 3;
    int64_t p01 = ((int64_t)y0 * Ws + x1) * 3;
    int64_t p10 = ((int64_t)y1 * Ws + x0) * 3;
    int64_t p11 = ((int64_t)y1 * Ws + x1) * 3;

    float r = (w00 * img[p00 + 0] + w01 * img[p01 + 0] + w10 * img[p10 + 0] + w11 * img[p11 + 0]) * (1.0f / 255.0f);
    float g = (w00 * img[p00 + 1] + w01 * img[p01 + 1] + w10 * img[p10 + 1] + w11 * img[p11 + 1]) * (1.0f / 255.0f);
    float b = (w00 * img[p00 + 2] + w01 * img[p01 + 2] + w10 * img[p10 + 2] + w11 * img[p11 + 2]) * (1.0f / 255.0f);

    // 2. Optional fused H3 domain randomization (background gradient + photometric + sensor noise)
    if (fg_128 != nullptr && aug_params != nullptr) {
        const float* ap = aug_params + (int64_t)n * 16;
        if (ap[0] > 0.5f) {
            float fsh = (float)Fh / (float)Ho;
            float fsw = (float)Fw / (float)Wo;
            float ffy = fminf(fmaxf(((float)oh + 0.5f) * fsh - 0.5f, 0.0f), (float)(Fh - 1));
            float ffx = fminf(fmaxf(((float)ow + 0.5f) * fsw - 0.5f, 0.0f), (float)(Fw - 1));
            int fy0 = (int)floorf(ffy);
            int fx0 = (int)floorf(ffx);
            int fy1 = (fy0 + 1 < Fh) ? (fy0 + 1) : (Fh - 1);
            int fx1 = (fx0 + 1 < Fw) ? (fx0 + 1) : (Fw - 1);
            float fwy = ffy - (float)fy0;
            float fwx = ffx - (float)fx0;
            const float* fg = fg_128 + (int64_t)n * Fh * Fw;
            float alpha = (1.0f - fwy) * ((1.0f - fwx) * fg[fy0 * Fw + fx0] + fwx * fg[fy0 * Fw + fx1]) +
                          fwy * ((1.0f - fwx) * fg[fy1 * Fw + fx0] + fwx * fg[fy1 * Fw + fx1]);
            alpha = fminf(fmaxf(alpha, 0.0f), 1.0f);

            float gy = (float)oh / fmaxf((float)(Ho - 1), 1.0f);
            float gx = (float)ow / fmaxf((float)(Wo - 1), 1.0f);
            float t = fminf(fmaxf(ap[7] * gx + ap[8] * gy, 0.0f), 1.0f);
            float bgr = ap[1] * (1.0f - t) + ap[4] * t;
            float bgg = ap[2] * (1.0f - t) + ap[5] * t;
            float bgb = ap[3] * (1.0f - t) + ap[6] * t;

            r = r * alpha + bgr * (1.0f - alpha);
            g = g * alpha + bgg * (1.0f - alpha);
            b = b * alpha + bgb * (1.0f - alpha);

            float gam = ap[9];
            r = powf(fmaxf(r, 1e-4f), gam);
            g = powf(fmaxf(g, 1e-4f), gam);
            b = powf(fmaxf(b, 1e-4f), gam);

            float con = ap[10];
            r = (r - 0.5f) * con + 0.5f;
            g = (g - 0.5f) * con + 0.5f;
            b = (b - 0.5f) * con + 0.5f;

            r = fminf(fmaxf(r * ap[11] + ap[14], 0.0f), 1.0f);
            g = fminf(fmaxf(g * ap[12] + ap[14], 0.0f), 1.0f);
            b = fminf(fmaxf(b * ap[13] + ap[14], 0.0f), 1.0f);

            float sat = ap[15];
            float luma = 0.299f * r + 0.587f * g + 0.114f * b;
            r = fminf(fmaxf(luma + (r - luma) * sat, 0.0f), 1.0f);
            g = fminf(fmaxf(luma + (g - luma) * sat, 0.0f), 1.0f);
            b = fminf(fmaxf(luma + (b - luma) * sat, 0.0f), 1.0f);

            if (noise_stds != nullptr) {
                float ns = noise_stds[n];
                uint32_t h0 = (uint32_t)idx * 3u ^ (noise_seed * 2654435761u);
                // Approx Gaussian via sum of 2 uniforms - 1 (zero trig, fast!)
                float nr = (hash_u01(h0) + hash_u01(h0 + 17u) - 1.0f) * 1.73205f * ns;
                float ng = (hash_u01(h0 + 1u) + hash_u01(h0 + 31u) - 1.0f) * 1.73205f * ns;
                float nb = (hash_u01(h0 + 2u) + hash_u01(h0 + 47u) - 1.0f) * 1.73205f * ns;
                r = fminf(fmaxf(r + nr, 0.0f), 1.0f);
                g = fminf(fmaxf(g + ng, 0.0f), 1.0f);
                b = fminf(fmaxf(b + nb, 0.0f), 1.0f);
            }
        }
    }

    // 3. ImageNet normalization -> NCHW FP32 output
    int64_t obase = (int64_t)n * 3 * hw_o;
    out_rgb[obase + 0 * hw_o + rem] = (r - 0.485f) * (1.0f / 0.229f);
    out_rgb[obase + 1 * hw_o + rem] = (g - 0.456f) * (1.0f / 0.224f);
    out_rgb[obase + 2 * hw_o + rem] = (b - 0.406f) * (1.0f / 0.225f);
}



// ---------------------------------------------------------------------------
// Fused Linear Blend Skinning (LBS) forward kernel
// ---------------------------------------------------------------------------
extern "C" __global__ void lbs_forward_f32(
    const float* __restrict__ skin,        // [B, J, 3, 4]
    const float* __restrict__ verts,       // [B, V, 3]
    const int64_t* __restrict__ indices,   // [B, V, L]
    const float* __restrict__ weights,     // [B, V, L]
    float* __restrict__ out,               // [B, V, 3]
    int B, int J, int V, int L
) {
    int64_t bv = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * V;
    if (bv >= total) return;
    int b = (int)(bv / V);
    float vx = verts[bv * 3 + 0];
    float vy = verts[bv * 3 + 1];
    float vz = verts[bv * 3 + 2];
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    int64_t base_l = bv * L;
    int64_t skin_batch = (int64_t)b * J * 12;
    for (int l = 0; l < L; ++l) {
        float w = weights[base_l + l];
        if (w == 0.0f) continue;
        int64_t j = indices[base_l + l];
        if (j < 0 || j >= J) continue;
        const float* m = skin + skin_batch + j * 12;
        ox += w * (m[0] * vx + m[1] * vy + m[2] * vz + m[3]);
        oy += w * (m[4] * vx + m[5] * vy + m[6] * vz + m[7]);
        oz += w * (m[8] * vx + m[9] * vy + m[10] * vz + m[11]);
    }
    out[bv * 3 + 0] = ox;
    out[bv * 3 + 1] = oy;
    out[bv * 3 + 2] = oz;
}
