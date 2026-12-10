// Native Blackwell/Ampere front-surface NOCS & camera-depth triangle rasterizer.
// Replaces nvdiffrast with zero external dependencies, exact top-left edge-based pixel
// centers, perspective-correct barycentric interpolation, and atomic 64-bit z-buffer.

#include <stdint.h>

extern "C" {

__device__ __forceinline__ void transform_project(
    const float* __restrict__ v,
    const float* __restrict__ w2c,
    const float* __restrict__ K,
    float sx,
    float sy,
    float& cx, float& cy, float& cz,
    float& u, float& pv
) {
    float vx = v[0], vy = v[1], vz = v[2];
    cx = w2c[0] * vx + w2c[1] * vy + w2c[2] * vz + w2c[3];
    cy = w2c[4] * vx + w2c[5] * vy + w2c[6] * vz + w2c[7];
    cz = w2c[8] * vx + w2c[9] * vy + w2c[10] * vz + w2c[11];
    float inv_z = 1.0f / fmaxf(cz, 1e-6f);
    float px = (K[0] * cx + K[1] * cy + K[2] * cz) * inv_z;
    float py = (K[3] * cx + K[4] * cy + K[5] * cz) * inv_z;
    u = px * sx;
    pv = py * sy;
}

__global__ void nocs_raster_zbuf_f32(
    const float* __restrict__ verts,   // [B, V, 3]
    const int*   __restrict__ faces,   // [F, 3]
    const float* __restrict__ w2c,     // [B*C, 16]
    const float* __restrict__ K,       // [B*C, 9]
    const float* __restrict__ res,     // [B*C, 2]
    const float* __restrict__ near_p,  // [B*C]
    const float* __restrict__ far_p,   // [B*C]
    unsigned long long* __restrict__ zbuf, // [B*C, S, S] initialized to 0xFFFFFFFFFFFFFFFF
    int B, int C, int V, int F, int S, int cull_before_zbuf
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * F;
    if (tid >= total) return;

    int f = tid % F;
    int bv = tid / F;
    int b = bv / C;

    int i0 = faces[f * 3 + 0];
    int i1 = faces[f * 3 + 1];
    int i2 = faces[f * 3 + 2];

    const float* vb = verts + (size_t)b * V * 3;
    const float* wm = w2c + (size_t)bv * 16;
    const float* km = K + (size_t)bv * 9;
    float sx = (float)S / fmaxf(res[bv * 2 + 0], 1.0f);
    float sy = (float)S / fmaxf(res[bv * 2 + 1], 1.0f);
    float near_v = near_p[bv];
    float far_v = far_p[bv];

    float cx0, cy0, cz0, u0, v0;
    float cx1, cy1, cz1, u1, v1;
    float cx2, cy2, cz2, u2, v2;
    transform_project(vb + (size_t)i0 * 3, wm, km, sx, sy, cx0, cy0, cz0, u0, v0);
    transform_project(vb + (size_t)i1 * 3, wm, km, sx, sy, cx1, cy1, cz1, u1, v1);
    transform_project(vb + (size_t)i2 * 3, wm, km, sx, sy, cx2, cy2, cz2, u2, v2);

    if (cz0 <= 1e-4f || cz1 <= 1e-4f || cz2 <= 1e-4f) return;

    if (cull_before_zbuf) {
        float e1x = cx1 - cx0, e1y = cy1 - cy0, e1z = cz1 - cz0;
        float e2x = cx2 - cx0, e2y = cy2 - cy0, e2z = cz2 - cz0;
        float fnx = e1y * e2z - e1z * e2y;
        float fny = e1z * e2x - e1x * e2z;
        float fnz = e1x * e2y - e1y * e2x;
        float mx = (cx0 + cx1 + cx2) * (1.0f / 3.0f);
        float my = (cy0 + cy1 + cy2) * (1.0f / 3.0f);
        float mz = (cz0 + cz1 + cz2) * (1.0f / 3.0f);
        if (fnx * mx + fny * my + fnz * mz >= 0.0f) return;
    }

    float area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
    if (fabsf(area) < 1e-8f) return;
    float inv_area = 1.0f / area;

    int min_x = max(0, (int)floorf(fminf(u0, fminf(u1, u2))));
    int max_x = min(S - 1, (int)floorf(fmaxf(u0, fmaxf(u1, u2))));
    int min_y = max(0, (int)floorf(fminf(v0, fminf(v1, v2))));
    int max_y = min(S - 1, (int)floorf(fmaxf(v0, fmaxf(v1, v2))));
    if (min_x > max_x || min_y > max_y) return;

    float iz0 = 1.0f / cz0;
    float iz1 = 1.0f / cz1;
    float iz2 = 1.0f / cz2;

    unsigned long long* zrow_base = zbuf + (size_t)bv * S * S;
    unsigned long long tri_tag = (unsigned long long)(f + 1);

    for (int iy = min_y; iy <= max_y; ++iy) {
        float py = (float)iy + 0.5f;
        for (int ix = min_x; ix <= max_x; ++ix) {
            float px = (float)ix + 0.5f;
            float e0 = (u2 - u1) * (py - v1) - (v2 - v1) * (px - u1);
            float e1 = (u0 - u2) * (py - v2) - (v0 - v2) * (px - u2);
            float e2 = (u1 - u0) * (py - v0) - (v1 - v0) * (px - u0);
            float l0 = e0 * inv_area;
            float l1 = e1 * inv_area;
            float l2 = e2 * inv_area;
            if (l0 < -1e-6f || l1 < -1e-6f || l2 < -1e-6f) continue;

            float inv_z = l0 * iz0 + l1 * iz1 + l2 * iz2;
            if (inv_z <= 1e-8f) continue;
            float z_pix = 1.0f / inv_z;
            if (z_pix <= near_v || z_pix >= far_v) continue;

            unsigned long long key = ((unsigned long long)__float_as_uint(z_pix) << 32) | tri_tag;
            if (key < zrow_base[iy * S + ix]) {
                atomicMin(&zrow_base[iy * S + ix], key);
            }
        }
    }
}

__global__ void nocs_raster_shade_f32(
    const float* __restrict__ verts,     // [B, V, 3]
    const float* __restrict__ rest_nocs, // [V, 3]
    const int*   __restrict__ faces,     // [F, 3]
    const float* __restrict__ w2c,       // [B*C, 16]
    const float* __restrict__ K,         // [B*C, 9]
    const float* __restrict__ res,       // [B*C, 2]
    const unsigned long long* __restrict__ zbuf, // [B*C, S, S]
    float* __restrict__ out_nocs,        // [B*C, 3, S, S]
    float* __restrict__ out_zabs,        // [B*C, 1, S, S]
    float* __restrict__ out_valid,       // [B*C, 1, S, S]
    int B, int C, int V, int F, int S, int cull_after_zbuf
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int SS = S * S;
    int total = B * C * SS;
    if (tid >= total) return;

    int pix = tid % SS;
    int bv = tid / SS;
    int iy = pix / S;
    int ix = pix % S;

    unsigned long long key = zbuf[tid];
    size_t n_base = (size_t)bv * 3 * SS;
    if (key == 0xFFFFFFFFFFFFFFFFULL) {
        out_nocs[n_base + 0 * SS + pix] = 0.0f;
        out_nocs[n_base + 1 * SS + pix] = 0.0f;
        out_nocs[n_base + 2 * SS + pix] = 0.0f;
        out_zabs[tid] = 0.0f;
        out_valid[tid] = 0.0f;
        return;
    }

    int f = (int)((key & 0xFFFFFFFFULL) - 1ULL);
    int b = bv / C;
    int i0 = faces[f * 3 + 0];
    int i1 = faces[f * 3 + 1];
    int i2 = faces[f * 3 + 2];

    const float* vb = verts + (size_t)b * V * 3;
    const float* wm = w2c + (size_t)bv * 16;
    const float* km = K + (size_t)bv * 9;
    float sx = (float)S / fmaxf(res[bv * 2 + 0], 1.0f);
    float sy = (float)S / fmaxf(res[bv * 2 + 1], 1.0f);

    float cx0, cy0, cz0, u0, v0;
    float cx1, cy1, cz1, u1, v1;
    float cx2, cy2, cz2, u2, v2;
    transform_project(vb + (size_t)i0 * 3, wm, km, sx, sy, cx0, cy0, cz0, u0, v0);
    transform_project(vb + (size_t)i1 * 3, wm, km, sx, sy, cx1, cy1, cz1, u1, v1);
    transform_project(vb + (size_t)i2 * 3, wm, km, sx, sy, cx2, cy2, cz2, u2, v2);

    if (cull_after_zbuf) {
        float e1x = cx1 - cx0, e1y = cy1 - cy0, e1z = cz1 - cz0;
        float e2x = cx2 - cx0, e2y = cy2 - cy0, e2z = cz2 - cz0;
        float fnx = e1y * e2z - e1z * e2y;
        float fny = e1z * e2x - e1x * e2z;
        float fnz = e1x * e2y - e1y * e2x;
        float mx = (cx0 + cx1 + cx2) * (1.0f / 3.0f);
        float my = (cy0 + cy1 + cy2) * (1.0f / 3.0f);
        float mz = (cz0 + cz1 + cz2) * (1.0f / 3.0f);
        if (fnx * mx + fny * my + fnz * mz >= 0.0f) {
            out_nocs[n_base + 0 * SS + pix] = 0.0f;
            out_nocs[n_base + 1 * SS + pix] = 0.0f;
            out_nocs[n_base + 2 * SS + pix] = 0.0f;
            out_zabs[tid] = 0.0f;
            out_valid[tid] = 0.0f;
            return;
        }
    }

    float area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
    float inv_area = 1.0f / (fabsf(area) < 1e-10f ? 1e-10f : area);
    float px = (float)ix + 0.5f;
    float py = (float)iy + 0.5f;
    float l0 = ((u2 - u1) * (py - v1) - (v2 - v1) * (px - u1)) * inv_area;
    float l1 = ((u0 - u2) * (py - v2) - (v0 - v2) * (px - u2)) * inv_area;
    float l2 = ((u1 - u0) * (py - v0) - (v1 - v0) * (px - u0)) * inv_area;
    l0 = fmaxf(l0, 0.0f); l1 = fmaxf(l1, 0.0f); l2 = fmaxf(l2, 0.0f);
    float lsum = fmaxf(l0 + l1 + l2, 1e-8f);
    l0 /= lsum; l1 /= lsum; l2 /= lsum;

    float w0 = l0 / fmaxf(cz0, 1e-6f);
    float w1 = l1 / fmaxf(cz1, 1e-6f);
    float w2 = l2 / fmaxf(cz2, 1e-6f);
    float wsum = fmaxf(w0 + w1 + w2, 1e-8f);
    float b0 = w0 / wsum;
    float b1 = w1 / wsum;
    float b2 = w2 / wsum;
    float z_pix = 1.0f / wsum;

    const float* n0 = rest_nocs + (size_t)i0 * 3;
    const float* n1 = rest_nocs + (size_t)i1 * 3;
    const float* n2 = rest_nocs + (size_t)i2 * 3;
    out_nocs[n_base + 0 * SS + pix] = b0 * n0[0] + b1 * n1[0] + b2 * n2[0];
    out_nocs[n_base + 1 * SS + pix] = b0 * n0[1] + b1 * n1[1] + b2 * n2[1];
    out_nocs[n_base + 2 * SS + pix] = b0 * n0[2] + b1 * n1[2] + b2 * n2[2];
    out_zabs[tid] = z_pix;
    out_valid[tid] = 1.0f;
}

__global__ void nocs_raster_shade_rgb_f32(
    const float* __restrict__ verts,             // [B, V, 3]
    const float* __restrict__ v_rgb,             // [B*C, V, 3]
    const float* __restrict__ bg_rgb,            // [3]
    const int*   __restrict__ faces,             // [F, 3]
    const float* __restrict__ w2c,               // [B*C, 16]
    const float* __restrict__ K,                 // [B*C, 9]
    const float* __restrict__ res,               // [B*C, 2]
    const unsigned long long* __restrict__ zbuf, // [B*C, S, S]
    float* __restrict__ out_rgb,                 // [B*C, 3, S, S]
    float* __restrict__ out_fg,                  // [B*C, 1, S, S]
    int B, int C, int V, int F, int S, int cull_after_zbuf
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int SS = S * S;
    int total = B * C * SS;
    if (tid >= total) return;

    int pix = tid % SS;
    int bv = tid / SS;
    int iy = pix / S;
    int ix = pix % S;

    unsigned long long key = zbuf[tid];
    size_t n_base = (size_t)bv * 3 * SS;
    if (key == 0xFFFFFFFFFFFFFFFFULL) {
        out_rgb[n_base + 0 * SS + pix] = bg_rgb[0];
        out_rgb[n_base + 1 * SS + pix] = bg_rgb[1];
        out_rgb[n_base + 2 * SS + pix] = bg_rgb[2];
        out_fg[tid] = 0.0f;
        return;
    }

    int f = (int)((key & 0xFFFFFFFFULL) - 1ULL);
    int b = bv / C;
    int i0 = faces[f * 3 + 0];
    int i1 = faces[f * 3 + 1];
    int i2 = faces[f * 3 + 2];

    const float* vb = verts + (size_t)b * V * 3;
    const float* wm = w2c + (size_t)bv * 16;
    const float* km = K + (size_t)bv * 9;
    float sx = (float)S / fmaxf(res[bv * 2 + 0], 1.0f);
    float sy = (float)S / fmaxf(res[bv * 2 + 1], 1.0f);

    float cx0, cy0, cz0, u0, v0;
    float cx1, cy1, cz1, u1, v1;
    float cx2, cy2, cz2, u2, v2;
    transform_project(vb + (size_t)i0 * 3, wm, km, sx, sy, cx0, cy0, cz0, u0, v0);
    transform_project(vb + (size_t)i1 * 3, wm, km, sx, sy, cx1, cy1, cz1, u1, v1);
    transform_project(vb + (size_t)i2 * 3, wm, km, sx, sy, cx2, cy2, cz2, u2, v2);

    if (cull_after_zbuf) {
        float e1x = cx1 - cx0, e1y = cy1 - cy0, e1z = cz1 - cz0;
        float e2x = cx2 - cx0, e2y = cy2 - cy0, e2z = cz2 - cz0;
        float fnx = e1y * e2z - e1z * e2y;
        float fny = e1z * e2x - e1x * e2z;
        float fnz = e1x * e2y - e1y * e2x;
        float mx = (cx0 + cx1 + cx2) * (1.0f / 3.0f);
        float my = (cy0 + cy1 + cy2) * (1.0f / 3.0f);
        float mz = (cz0 + cz1 + cz2) * (1.0f / 3.0f);
        if (fnx * mx + fny * my + fnz * mz >= 0.0f) {
            out_rgb[n_base + 0 * SS + pix] = bg_rgb[0];
            out_rgb[n_base + 1 * SS + pix] = bg_rgb[1];
            out_rgb[n_base + 2 * SS + pix] = bg_rgb[2];
            out_fg[tid] = 0.0f;
            return;
        }
    }

    float area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0);
    float inv_area = 1.0f / (fabsf(area) < 1e-10f ? 1e-10f : area);
    float px = (float)ix + 0.5f;
    float py = (float)iy + 0.5f;
    float l0 = ((u2 - u1) * (py - v1) - (v2 - v1) * (px - u1)) * inv_area;
    float l1 = ((u0 - u2) * (py - v2) - (v0 - v2) * (px - u2)) * inv_area;
    float l2 = ((u1 - u0) * (py - v0) - (v1 - v0) * (px - u0)) * inv_area;
    l0 = fmaxf(l0, 0.0f); l1 = fmaxf(l1, 0.0f); l2 = fmaxf(l2, 0.0f);
    float lsum = fmaxf(l0 + l1 + l2, 1e-8f);
    l0 /= lsum; l1 /= lsum; l2 /= lsum;

    float w0 = l0 / fmaxf(cz0, 1e-6f);
    float w1 = l1 / fmaxf(cz1, 1e-6f);
    float w2 = l2 / fmaxf(cz2, 1e-6f);
    float wsum = fmaxf(w0 + w1 + w2, 1e-8f);
    float b0 = w0 / wsum;
    float b1 = w1 / wsum;
    float b2 = w2 / wsum;

    const float* vc = v_rgb + (size_t)bv * V * 3;
    const float* c0 = vc + (size_t)i0 * 3;
    const float* c1 = vc + (size_t)i1 * 3;
    const float* c2 = vc + (size_t)i2 * 3;
    out_rgb[n_base + 0 * SS + pix] = b0 * c0[0] + b1 * c1[0] + b2 * c2[0];
    out_rgb[n_base + 1 * SS + pix] = b0 * c0[1] + b1 * c1[1] + b2 * c2[1];
    out_rgb[n_base + 2 * SS + pix] = b0 * c0[2] + b1 * c1[2] + b2 * c2[2];
    out_fg[tid] = 1.0f;
}

} // extern "C"
