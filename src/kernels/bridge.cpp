#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/GradMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "model_ptx.h"
#include "nocs_ops_ptx.h"
#include "nocs_raster_ptx.h"

using at::Tensor;

static thread_local std::string g_error;

static void check_cu(CUresult r) {
    if (r != CUDA_SUCCESS) {
        const char* text = nullptr;
        cuGetErrorString(r, &text);
        TORCH_CHECK(false, "CUDA driver error: ", text ? text : "unknown");
    }
}

struct KernelModule {
    CUmodule model_mod;
    CUmodule nocs_raster_mod;
    CUmodule nocs_ops_mod;

    CUfunction rope;
    CUfunction rope_bf16;
    CUfunction rope_bf16_to_f32;
    CUfunction qkv_rotary_bf16_fwd;
    CUfunction centered_gelu_f32_fwd;
    CUfunction centered_gelu_bf16_fwd;
    CUfunction ls_ln_f32_fwd;
    CUfunction ls_ln_bf16_fwd;
    CUfunction ls_ln_bf16_out_fwd;

    CUfunction nocs_zbuf_f32;
    CUfunction nocs_shade_f32;
    CUfunction nocs_shade_rgb_f32;

    CUfunction nocs_bilinear2d_f32_fwd;
    CUfunction nocs_bilinear2d_bf16_fwd;
    CUfunction nocs_gn_gelu_f32_fwd;
    CUfunction nocs_gn_gelu_bf16_fwd;
    CUfunction nocs_qkv_split_f32_fwd;
    CUfunction nocs_qkv_split_bf16_fwd;
    CUfunction lbs_fwd;
};

static KernelModule get_module() {
    static std::mutex mutex;
    static std::map<CUcontext, KernelModule> modules;
    CUcontext ctx = nullptr;
    check_cu(cuCtxGetCurrent(&ctx));
    TORCH_CHECK(ctx != nullptr, "Active CUDA context required");

    std::lock_guard<std::mutex> lock(mutex);
    auto it = modules.find(ctx);
    if (it != modules.end()) return it->second;

    KernelModule m{};
    check_cu(cuModuleLoadData(&m.model_mod, model_ptx));
    check_cu(cuModuleGetFunction(&m.rope, m.model_mod, "rotary"));
    check_cu(cuModuleGetFunction(&m.rope_bf16, m.model_mod, "rotary_bf16"));
    check_cu(cuModuleGetFunction(&m.rope_bf16_to_f32, m.model_mod, "rotary_bf16_to_f32"));
    check_cu(cuModuleGetFunction(&m.qkv_rotary_bf16_fwd, m.model_mod, "qkv_rotary_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.centered_gelu_f32_fwd, m.model_mod, "centered_gelu_f32_fwd"));
    check_cu(cuModuleGetFunction(&m.centered_gelu_bf16_fwd, m.model_mod, "centered_gelu_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.ls_ln_f32_fwd, m.model_mod, "layerscale_add_layernorm_f32_fwd"));
    check_cu(cuModuleGetFunction(&m.ls_ln_bf16_fwd, m.model_mod, "layerscale_add_layernorm_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.ls_ln_bf16_out_fwd, m.model_mod, "layerscale_add_layernorm_bf16_out_fwd"));

    check_cu(cuModuleLoadData(&m.nocs_raster_mod, nocs_raster_ptx));
    check_cu(cuModuleGetFunction(&m.nocs_zbuf_f32, m.nocs_raster_mod, "nocs_raster_zbuf_f32"));
    check_cu(cuModuleGetFunction(&m.nocs_shade_f32, m.nocs_raster_mod, "nocs_raster_shade_f32"));
    check_cu(cuModuleGetFunction(&m.nocs_shade_rgb_f32, m.nocs_raster_mod, "nocs_raster_shade_rgb_f32"));

    check_cu(cuModuleLoadData(&m.nocs_ops_mod, nocs_ops_ptx));
    check_cu(cuModuleGetFunction(&m.nocs_bilinear2d_f32_fwd, m.nocs_ops_mod, "nocs_bilinear2d_f32_fwd"));
    check_cu(cuModuleGetFunction(&m.nocs_bilinear2d_bf16_fwd, m.nocs_ops_mod, "nocs_bilinear2d_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.nocs_gn_gelu_f32_fwd, m.nocs_ops_mod, "nocs_groupnorm_gelu_f32_fwd"));
    check_cu(cuModuleGetFunction(&m.nocs_gn_gelu_bf16_fwd, m.nocs_ops_mod, "nocs_groupnorm_gelu_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.nocs_qkv_split_f32_fwd, m.nocs_ops_mod, "nocs_qkv_split_f32_fwd"));
    check_cu(cuModuleGetFunction(&m.nocs_qkv_split_bf16_fwd, m.nocs_ops_mod, "nocs_qkv_split_bf16_fwd"));
    check_cu(cuModuleGetFunction(&m.lbs_fwd, m.nocs_ops_mod, "lbs_forward_f32"));

    modules.emplace(ctx, m);
    return m;
}

static void launch_1d(CUfunction fn, int64_t blocks, unsigned threads, void** args) {
    if (blocks <= 0) return;
    check_cu(cuLaunchKernel(
        fn, static_cast<unsigned>(blocks), 1, 1, threads, 1, 1, 0,
        at::cuda::getCurrentCUDAStream(), args, nullptr
    ));
}

extern "C" const char* movedarig_kernel_error() { return g_error.c_str(); }

extern "C" void movedarig_synchronize() { c10::cuda::device_synchronize(); }

extern "C" Tensor* movedarig_stable_attention(
    const Tensor* q, const Tensor* k, const Tensor* v, double scale
) {
    try {
        c10::NoGradGuard nograd;
        return new Tensor(at::scaled_dot_product_attention(*q, *k, *v, std::nullopt, 0.0, false, scale, false));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

extern "C" Tensor* movedarig_fast_attention(
    const Tensor* q, const Tensor* k, const Tensor* v, double scale
) {
    try {
        c10::NoGradGuard nograd;
        return new Tensor(at::scaled_dot_product_attention(*q, *k, *v, std::nullopt, 0.0, false, scale, false));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

extern "C" int movedarig_rotary(
    const Tensor* q_p, const Tensor* k_p, const Tensor* c_p, const Tensor* s_p,
    Tensor** oq_out, Tensor** ok_out
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(q_p->device());
        auto q = q_p->contiguous(), k = k_p->contiguous(), c = c_p->contiguous(), s = s_p->contiguous();
        auto oq = at::empty_like(q), ok = at::empty_like(k);
        void *qp = q.data_ptr(), *kp = k.data_ptr(), *cp = c.data_ptr(), *sp = s.data_ptr(),
             *oqp = oq.data_ptr(), *okp = ok.data_ptr();
        int total = static_cast<int>(q.numel());
        int tokens = static_cast<int>(q.size(2));
        int prefix = tokens - static_cast<int>(c.size(0));
        int channels = static_cast<int>(q.size(3));
        int adjoint = 0;
        void* args[] = {&qp, &kp, &cp, &sp, &oqp, &okp, &total, &tokens, &prefix, &channels, &adjoint};
        CUfunction fn = (q.scalar_type() == at::kBFloat16) ? get_module().rope_bf16 : get_module().rope;
        launch_1d(fn, (total + 255) / 256, 256, args);
        *oq_out = new Tensor(std::move(oq));
        *ok_out = new Tensor(std::move(ok));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

extern "C" int movedarig_rotary_bf16_to_f32(
    const Tensor* q_p, const Tensor* k_p, const Tensor* c_p, const Tensor* s_p,
    Tensor** oq_out, Tensor** ok_out
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(q_p->device());
        auto q = q_p->contiguous(), k = k_p->contiguous(), c = c_p->contiguous(), s = s_p->contiguous();
        auto oq = at::empty(q.sizes(), q.options().dtype(at::kFloat));
        auto ok = at::empty(k.sizes(), k.options().dtype(at::kFloat));
        void *qp = q.data_ptr(), *kp = k.data_ptr(), *cp = c.data_ptr(), *sp = s.data_ptr(),
             *oqp = oq.data_ptr(), *okp = ok.data_ptr();
        int total = static_cast<int>(q.numel());
        int tokens = static_cast<int>(q.size(2));
        int prefix = tokens - static_cast<int>(c.size(0));
        int channels = static_cast<int>(q.size(3));
        void* args[] = {&qp, &kp, &cp, &sp, &oqp, &okp, &total, &tokens, &prefix, &channels};
        launch_1d(get_module().rope_bf16_to_f32, (total + 255) / 256, 256, args);
        *oq_out = new Tensor(std::move(oq));
        *ok_out = new Tensor(std::move(ok));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

extern "C" Tensor* movedarig_centered_gelu(const Tensor* x_p) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(x_p->device());
        auto x = x_p->contiguous();
        int64_t H = x.size(-1);
        int64_t rows = x.numel() / H;
        TORCH_CHECK(H >= 1 && H <= 512 && rows <= INT32_MAX, "CenteredGelu expects 1 <= H <= 512");
        auto out = at::empty_like(x);
        void *xp = x.data_ptr(), *op = out.data_ptr();
        int r_i = static_cast<int>(rows), h_i = static_cast<int>(H);
        void* args[] = {&xp, &op, &r_i, &h_i};
        CUfunction fn = (x.scalar_type() == at::kBFloat16)
            ? get_module().centered_gelu_bf16_fwd : get_module().centered_gelu_f32_fwd;
        launch_1d(fn, rows, 128, args);
        return new Tensor(std::move(out));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

extern "C" int movedarig_qkv_rotary_bf16(
    const Tensor* qkv_p, const Tensor* c_p, const Tensor* s_p, int64_t heads,
    Tensor** oq_out, Tensor** ok_out, Tensor** ov_out
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(qkv_p->device());
        auto qkv = qkv_p->contiguous(), c = c_p->contiguous(), s = s_p->contiguous();
        TORCH_CHECK(qkv.dim() == 3 && qkv.scalar_type() == at::kBFloat16,
            "qkv_rotary_bf16 expects CUDA BF16 [B, T, 3*H*D]");
        int64_t B = qkv.size(0), T = qkv.size(1), C3 = qkv.size(2);
        int64_t D = C3 / (3 * heads);
        int64_t prefix = T - c.size(0);
        auto oq = at::empty({B, heads, T, D}, qkv.options());
        auto ok = at::empty({B, heads, T, D}, qkv.options());
        auto ov = at::empty({B, heads, T, D}, qkv.options());
        void *qkvp = qkv.data_ptr(), *cp = c.data_ptr(), *sp = s.data_ptr(),
             *oqp = oq.data_ptr(), *okp = ok.data_ptr(), *ovp = ov.data_ptr();
        int bi = static_cast<int>(B), ti = static_cast<int>(T), hi = static_cast<int>(heads),
            di = static_cast<int>(D), pi = static_cast<int>(prefix);
        void* args[] = {&qkvp, &cp, &sp, &oqp, &okp, &ovp, &bi, &ti, &hi, &di, &pi};
        launch_1d(get_module().qkv_rotary_bf16_fwd, (B * heads * T * D + 255) / 256, 256, args);
        *oq_out = new Tensor(std::move(oq));
        *ok_out = new Tensor(std::move(ok));
        *ov_out = new Tensor(std::move(ov));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

static int run_layerscale_add_layernorm(
    const Tensor* residual_p, const Tensor* hidden_p, const Tensor* lambda_p,
    const Tensor* weight_p, const Tensor* bias_p, double eps, bool bf16_norm_out,
    Tensor** out_h, Tensor** out_norm
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(hidden_p->device());
        auto residual = residual_p->contiguous();
        auto hidden = hidden_p->contiguous();
        auto lambda = lambda_p->contiguous();
        auto weight = weight_p->contiguous();
        auto bias = bias_p->contiguous();
        int64_t C = hidden.size(-1);
        int64_t rows = hidden.numel() / C;
        TORCH_CHECK(C >= 1 && C <= 512 && rows <= INT32_MAX, "LayerScaleAddLayerNorm expects 1 <= C <= 512");
        bool is_bf16 = (residual.scalar_type() == at::kBFloat16);
        auto h_new = at::empty_like(hidden);
        auto norm_out = bf16_norm_out
            ? at::empty(hidden.sizes(), hidden.options().dtype(at::kBFloat16))
            : at::empty_like(hidden);
        void *rp = residual.data_ptr(), *hp = hidden.data_ptr(), *lp = lambda.data_ptr(),
             *wp = weight.data_ptr(), *bp = bias.data_ptr(), *hnp = h_new.data_ptr(),
             *nop = norm_out.data_ptr(), *mp = nullptr, *rsp = nullptr;
        int r_i = static_cast<int>(rows), c_i = static_cast<int>(C);
        float eps_f = static_cast<float>(eps);
        void* args[] = {&rp, &hp, &lp, &wp, &bp, &hnp, &nop, &mp, &rsp, &r_i, &c_i, &eps_f};
        CUfunction fn = bf16_norm_out
            ? get_module().ls_ln_bf16_out_fwd
            : (is_bf16 ? get_module().ls_ln_bf16_fwd : get_module().ls_ln_f32_fwd);
        launch_1d(fn, rows, 128, args);
        *out_h = new Tensor(std::move(h_new));
        *out_norm = new Tensor(std::move(norm_out));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

extern "C" int movedarig_layerscale_add_layernorm(
    const Tensor* residual, const Tensor* hidden, const Tensor* lambda,
    const Tensor* weight, const Tensor* bias, double eps,
    Tensor** out_h, Tensor** out_norm
) {
    return run_layerscale_add_layernorm(residual, hidden, lambda, weight, bias, eps, false, out_h, out_norm);
}

extern "C" int movedarig_layerscale_add_layernorm_bf16_out(
    const Tensor* residual, const Tensor* hidden, const Tensor* lambda,
    const Tensor* weight, const Tensor* bias, double eps,
    Tensor** out_h, Tensor** out_norm
) {
    return run_layerscale_add_layernorm(residual, hidden, lambda, weight, bias, eps, true, out_h, out_norm);
}

extern "C" Tensor* movedarig_fused_lbs(
    const Tensor* skin_p, const Tensor* verts_p, const Tensor* indices_p, const Tensor* weights_p
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(skin_p->device());
        auto skin = skin_p->contiguous();
        auto verts = verts_p->contiguous();
        auto indices = indices_p->contiguous();
        auto weights = weights_p->contiguous();
        int64_t B = skin.size(0), J = skin.size(1), V = verts.size(1), L = indices.size(2);
        auto out = at::empty({B, V, 3}, skin.options());
        void *sp = skin.data_ptr(), *vp = verts.data_ptr(), *ip = indices.data_ptr(),
             *wp = weights.data_ptr(), *op = out.data_ptr();
        int bi = static_cast<int>(B), ji = static_cast<int>(J), vi = static_cast<int>(V), li = static_cast<int>(L);
        void* args[] = {&sp, &vp, &ip, &wp, &op, &bi, &ji, &vi, &li};
        launch_1d(get_module().lbs_fwd, (B * V + 255) / 256, 256, args);
        return new Tensor(std::move(out));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

struct CudaGraphRunner {
    int device;
    at::cuda::CUDAStream capture_stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::unique_ptr<c10::cuda::CUDAStreamGuard> active_guard;
    bool captured = false;

    explicit CudaGraphRunner(int dev)
        : device(dev), capture_stream(c10::cuda::getStreamFromPool(false, dev)) {}
};

extern "C" void* movedarig_cuda_graph_new(int device) {
    try {
        c10::cuda::CUDAGuard guard(device);
        return new CudaGraphRunner(device);
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}
extern "C" int movedarig_cuda_graph_enter_warmup(void* handle) {
    try {
        auto* r = static_cast<CudaGraphRunner*>(handle);
        c10::cuda::CUDAGuard guard(r->device);
        at::cuda::getCurrentCUDAStream(r->device).synchronize();
        r->active_guard = std::make_unique<c10::cuda::CUDAStreamGuard>(r->capture_stream);
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}
extern "C" int movedarig_cuda_graph_leave_warmup(void* handle) {
    try {
        auto* r = static_cast<CudaGraphRunner*>(handle);
        c10::cuda::CUDAGuard guard(r->device);
        r->capture_stream.synchronize();
        r->active_guard.reset();
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}
extern "C" int movedarig_cuda_graph_capture_begin(void* handle) {
    try {
        auto* r = static_cast<CudaGraphRunner*>(handle);
        c10::cuda::CUDAGuard guard(r->device);
        at::cuda::getCurrentCUDAStream(r->device).synchronize();
        r->active_guard = std::make_unique<c10::cuda::CUDAStreamGuard>(r->capture_stream);
        r->graph = std::make_unique<at::cuda::CUDAGraph>();
        r->graph->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
        return 0;
    } catch (const std::exception& e) {
        auto* r = static_cast<CudaGraphRunner*>(handle);
        r->active_guard.reset();
        r->graph.reset();
        g_error = e.what();
        return -1;
    }
}
extern "C" int movedarig_cuda_graph_capture_end(void* handle, int ok) {
    auto* r = static_cast<CudaGraphRunner*>(handle);
    try {
        c10::cuda::CUDAGuard guard(r->device);
        if (r->graph) r->graph->capture_end();
        r->capture_stream.synchronize();
        r->active_guard.reset();
        if (ok) {
            r->captured = true;
        } else {
            r->graph.reset();
            r->captured = false;
        }
        return 0;
    } catch (const std::exception& e) {
        r->active_guard.reset();
        r->graph.reset();
        r->captured = false;
        g_error = e.what();
        return -1;
    }
}
extern "C" int movedarig_cuda_graph_replay(void* handle) {
    try {
        auto* r = static_cast<CudaGraphRunner*>(handle);
        TORCH_CHECK(r->captured && r->graph, "CUDA graph not captured");
        c10::cuda::CUDAGuard guard(r->device);
        r->graph->replay();
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}
extern "C" void movedarig_cuda_graph_destroy(void* handle) {
    if (!handle) return;
    auto* r = static_cast<CudaGraphRunner*>(handle);
    try {
        c10::cuda::CUDAGuard guard(r->device);
        r->active_guard.reset();
        if (r->graph) r->graph->reset();
        r->graph.reset();
    } catch (...) {}
    delete r;
}

extern "C" int movedarig_nocs_rasterize(
    const Tensor* verts_p, const Tensor* rest_nocs_p, const Tensor* faces_p,
    const Tensor* w2c_p, const Tensor* K_p, const Tensor* res_p,
    const Tensor* near_p, const Tensor* far_p,
    int out_size, int cull_backfaces,
    Tensor** out_nocs, Tensor** out_zabs, Tensor** out_valid
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(verts_p->device());
        auto verts = verts_p->to(at::kFloat).contiguous();
        auto rnocs = rest_nocs_p->to(at::kFloat).contiguous();
        auto faces = faces_p->to(at::kInt).contiguous();
        auto w2c = w2c_p->to(at::kFloat).contiguous();
        auto K = K_p->to(at::kFloat).contiguous();
        auto res = res_p->to(at::kFloat).contiguous();
        auto near_t = near_p->to(at::kFloat).contiguous();
        auto far_t = far_p->to(at::kFloat).contiguous();

        int B = (int)verts.size(0), V = (int)verts.size(1), F = (int)faces.size(0), C = (int)w2c.size(1);
        int Bv = B * C, S = out_size;
        int cull_before = (cull_backfaces && (V == F * 3)) ? 1 : 0;
        int cull_after  = (cull_backfaces && (V != F * 3)) ? 1 : 0;

        auto opts_l = at::TensorOptions().dtype(at::kLong).device(verts.device());
        auto opts_f = at::TensorOptions().dtype(at::kFloat).device(verts.device());
        auto zbuf = at::full({Bv, S, S}, -1LL, opts_l);
        auto nocs = at::empty({B, C, 3, S, S}, opts_f);
        auto zabs = at::empty({B, C, 1, S, S}, opts_f);
        auto valid = at::empty({B, C, 1, S, S}, opts_f);

        auto m = get_module();
        void *vp = verts.data_ptr(), *rnp = rnocs.data_ptr(), *fp = faces.data_ptr(),
             *wp = w2c.data_ptr(), *kp = K.data_ptr(), *rp = res.data_ptr(),
             *np = near_t.data_ptr(), *farp = far_t.data_ptr(), *zp = zbuf.data_ptr(),
             *onp = nocs.data_ptr(), *ozp = zabs.data_ptr(), *ovp = valid.data_ptr();

        int total_tri = Bv * F;
        if (total_tri > 0) {
            void* args1[] = {&vp, &fp, &wp, &kp, &rp, &np, &farp, &zp, &B, &C, &V, &F, &S, &cull_before};
            launch_1d(m.nocs_zbuf_f32, (total_tri + 255) / 256, 256, args1);
        }
        int total_pix = Bv * S * S;
        if (total_pix > 0) {
            void* args2[] = {&vp, &rnp, &fp, &wp, &kp, &rp, &zp, &onp, &ozp, &ovp, &B, &C, &V, &F, &S, &cull_after};
            launch_1d(m.nocs_shade_f32, (total_pix + 255) / 256, 256, args2);
        }
        *out_nocs = new Tensor(std::move(nocs));
        *out_zabs = new Tensor(std::move(zabs));
        *out_valid = new Tensor(std::move(valid));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

extern "C" int movedarig_nocs_rasterize_rgb(
    const Tensor* verts_p, const Tensor* v_rgb_p, const Tensor* bg_rgb_p,
    const Tensor* faces_p, const Tensor* w2c_p, const Tensor* K_p, const Tensor* res_p,
    const Tensor* near_p, const Tensor* far_p,
    int out_size, int cull_backfaces,
    Tensor** out_rgb, Tensor** out_fg
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(verts_p->device());
        auto verts = verts_p->to(at::kFloat).contiguous();
        auto vrgb = v_rgb_p->to(at::kFloat).contiguous();
        auto bgrgb = bg_rgb_p->to(at::kFloat).contiguous();
        auto faces = faces_p->to(at::kInt).contiguous();
        auto w2c = w2c_p->to(at::kFloat).contiguous();
        auto K = K_p->to(at::kFloat).contiguous();
        auto res = res_p->to(at::kFloat).contiguous();
        auto near_t = near_p->to(at::kFloat).contiguous();
        auto far_t = far_p->to(at::kFloat).contiguous();

        int B = (int)verts.size(0), V = (int)verts.size(1), F = (int)faces.size(0), C = (int)w2c.size(1);
        int Bv = B * C, S = out_size;
        int cull_before = (cull_backfaces && (V == F * 3)) ? 1 : 0;
        int cull_after  = (cull_backfaces && (V != F * 3)) ? 1 : 0;

        auto opts_l = at::TensorOptions().dtype(at::kLong).device(verts.device());
        auto opts_f = at::TensorOptions().dtype(at::kFloat).device(verts.device());
        auto zbuf = at::full({Bv, S, S}, -1LL, opts_l);
        auto rgb = at::empty({B, C, 3, S, S}, opts_f);
        auto fg = at::empty({B, C, 1, S, S}, opts_f);

        auto m = get_module();
        void *vp = verts.data_ptr(), *vrp = vrgb.data_ptr(), *bgp = bgrgb.data_ptr(),
             *fp = faces.data_ptr(), *wp = w2c.data_ptr(), *kp = K.data_ptr(),
             *rp = res.data_ptr(), *np = near_t.data_ptr(), *farp = far_t.data_ptr(),
             *zp = zbuf.data_ptr(), *orp = rgb.data_ptr(), *ofp = fg.data_ptr();

        int total_tri = Bv * F;
        if (total_tri > 0) {
            void* args1[] = {&vp, &fp, &wp, &kp, &rp, &np, &farp, &zp, &B, &C, &V, &F, &S, &cull_before};
            launch_1d(m.nocs_zbuf_f32, (total_tri + 255) / 256, 256, args1);
        }
        int total_pix = Bv * S * S;
        if (total_pix > 0) {
            void* args2[] = {&vp, &vrp, &bgp, &fp, &wp, &kp, &rp, &zp, &orp, &ofp, &B, &C, &V, &F, &S, &cull_after};
            launch_1d(m.nocs_shade_rgb_f32, (total_pix + 255) / 256, 256, args2);
        }
        *out_rgb = new Tensor(std::move(rgb));
        *out_fg = new Tensor(std::move(fg));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}

extern "C" Tensor* movedarig_nocs_bilinear2d(const Tensor* x_p, int64_t ho, int64_t wo) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(x_p->device());
        auto x = x_p->contiguous();
        int64_t n = x.size(0), c = x.size(1), hi = x.size(2), wi = x.size(3);
        bool is_bf16 = (x.scalar_type() == at::kBFloat16);
        auto y = at::empty({n, c, ho, wo}, x.options());
        int nc = (int)(n * c), hi_i = (int)hi, wi_i = (int)wi, ho_i = (int)ho, wo_i = (int)wo;
        void *xp = x.data_ptr(), *yp = y.data_ptr();
        void* args[] = {&xp, &yp, &nc, &hi_i, &wi_i, &ho_i, &wo_i};
        int64_t total = (int64_t)nc * ho * wo;
        CUfunction fn = is_bf16 ? get_module().nocs_bilinear2d_bf16_fwd : get_module().nocs_bilinear2d_f32_fwd;
        launch_1d(fn, (total + 255) / 256, 256, args);
        return new Tensor(std::move(y));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

extern "C" Tensor* movedarig_nocs_groupnorm_gelu(
    const Tensor* x_p, const Tensor* skip_opt, const Tensor* weight_p, const Tensor* bias_p,
    int64_t groups, double eps
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(x_p->device());
        auto x = x_p->contiguous();
        bool has_skip = (skip_opt != nullptr);
        Tensor skip = has_skip
            ? (skip_opt->scalar_type() != x.scalar_type() ? skip_opt->to(x.scalar_type()) : *skip_opt).contiguous()
            : Tensor();
        auto weight = weight_p->to(at::kFloat).contiguous();
        auto bias = bias_p->to(at::kFloat).contiguous();
        bool is_bf16 = (x.scalar_type() == at::kBFloat16);
        int64_t n = x.size(0), c = x.size(1), hw = x.size(2) * x.size(3);
        auto out = at::empty_like(x);
        void *xp = x.data_ptr(), *sp = has_skip ? skip.data_ptr() : nullptr,
             *wp = weight.data_ptr(), *bp = bias.data_ptr(), *op = out.data_ptr(),
             *mp = nullptr, *rp = nullptr;
        int n_i = (int)n, c_i = (int)c, hw_i = (int)hw, g_i = (int)groups;
        float eps_f = (float)eps;
        void* args[] = {&xp, &sp, &wp, &bp, &op, &mp, &rp, &n_i, &c_i, &hw_i, &g_i, &eps_f};
        CUfunction fn = is_bf16 ? get_module().nocs_gn_gelu_bf16_fwd : get_module().nocs_gn_gelu_f32_fwd;
        launch_1d(fn, n * groups, 256, args);
        return new Tensor(std::move(out));
    } catch (const std::exception& e) { g_error = e.what(); return nullptr; }
}

extern "C" int movedarig_nocs_qkv_split(
    const Tensor* qkv_p, int64_t heads, Tensor** oq_out, Tensor** ok_out, Tensor** ov_out
) {
    try {
        c10::NoGradGuard nograd;
        c10::cuda::CUDAGuard guard(qkv_p->device());
        auto qkv = qkv_p->contiguous();
        int64_t b = qkv.size(0), t = qkv.size(1), c3 = qkv.size(2);
        int64_t d = (c3 / 3) / heads;
        bool is_bf16 = (qkv.scalar_type() == at::kBFloat16);
        auto oq = at::empty({b, heads, t, d}, qkv.options());
        auto ok = at::empty({b, heads, t, d}, qkv.options());
        auto ov = at::empty({b, heads, t, d}, qkv.options());
        void *ip = qkv.data_ptr(), *qp = oq.data_ptr(), *kp = ok.data_ptr(), *vp = ov.data_ptr();
        int bi = (int)b, ti = (int)t, hi = (int)heads, di = (int)d;
        void* args[] = {&ip, &qp, &kp, &vp, &bi, &ti, &hi, &di};
        int64_t total = b * heads * t * d;
        CUfunction fn = is_bf16 ? get_module().nocs_qkv_split_bf16_fwd : get_module().nocs_qkv_split_f32_fwd;
        launch_1d(fn, (total + 255) / 256, 256, args);
        *oq_out = new Tensor(std::move(oq));
        *ok_out = new Tensor(std::move(ok));
        *ov_out = new Tensor(std::move(ov));
        return 0;
    } catch (const std::exception& e) { g_error = e.what(); return -1; }
}
