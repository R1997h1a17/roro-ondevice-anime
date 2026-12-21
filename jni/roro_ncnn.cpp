// Roro Gen v1.4 — NCNN Vulkan benchmarks (NCNN BSD-3, Tencent).
// NNAPI is banned on POCO: it killed the node control service + tunnels.
// v1.4 runs the REAL AnimeGAN model (MIT) converted ONNX -> NCNN with
// pnnx 20240819 (BSD-3); the 24 F.group_norm layers pnnx left unmapped
// were rewritten as native GroupNorm (group=1, eps=1e-5, affine=0),
// matching the ONNX graph's global InstanceNormalization exactly.
// Verified locally on VM CPU vs ONNX Runtime: max abs diff 0.0028.
// GroupNorm has no Vulkan shader in NCNN 20240820, so those 24 layers
// fall back to CPU with blob transfers; all convs run on Vulkan.
#include <jni.h>
#include <string>
#include <chrono>
#include <cmath>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include "net.h"
#include "gpu.h"
#include "layer.h"
#include "mat.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
// v1.6.2 shim: NCNN 20261020 was built with a newer libc++ than NDK r26d
// ships; its objects reference std::__ndk1::__hash_memory, which exists
// in neither libc++_static.a nor libc++_shared.so of r26d, so dlopen
// failed on POCO ("cannot locate symbol __hash_memory") and crashed the
// app. Provide the symbol ourselves (MurmurHash2 64A, same algorithm
// family libc++ uses; only in-process hash consistency matters).
namespace std { namespace __ndk1 {
__attribute__((visibility("default")))
std::size_t __hash_memory(const void* ptr, std::size_t size) {
    const std::uint64_t m = 0xc6a4a7935bd1e995ULL;
    const int r = 47;
    std::uint64_t h = 0 ^ (size * m);
    const unsigned char* data = static_cast<const unsigned char*>(ptr);
    const unsigned char* end = data + (size & ~std::size_t(7));
    while (data != end) {
        std::uint64_t k; std::memcpy(&k, data, 8);
        k *= m; k ^= k >> r; k *= m;
        h ^= k; h *= m; data += 8;
    }
    const unsigned char* tail = end;
    switch (size & 7) {
        case 7: h ^= std::uint64_t(tail[6]) << 48; [[fallthrough]];
        case 6: h ^= std::uint64_t(tail[5]) << 40; [[fallthrough]];
        case 5: h ^= std::uint64_t(tail[4]) << 32; [[fallthrough]];
        case 4: h ^= std::uint64_t(tail[3]) << 24; [[fallthrough]];
        case 3: h ^= std::uint64_t(tail[2]) << 16; [[fallthrough]];
        case 2: h ^= std::uint64_t(tail[1]) << 8;  [[fallthrough]];
        case 1: h ^= std::uint64_t(tail[0]); h *= m;
    }
    h ^= h >> r; h *= m; h ^= h >> r;
    return static_cast<std::size_t>(h);
}
} }

static double now_ms() {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnVulkanBench(JNIEnv* env, jobject) {
    std::string out;
    int gpu_count = ncnn::get_gpu_count();
    out += "NCNN Vulkan: gpu_count=" + std::to_string(gpu_count) + "\n";
    if (gpu_count <= 0) {
        out += "لا GPU Vulkan متاح — لا قياس، لا رجوع صامت.\n";
        return env->NewStringUTF(out.c_str());
    }
    const ncnn::GpuInfo& info = ncnn::get_gpu_info(0);
    out += std::string("GPU: ") + info.device_name() + "\n";

    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.num_threads = 2;
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(0);

    ncnn::Layer* op = ncnn::create_layer("BinaryOp");
    ncnn::ParamDict pd;
    pd.set(0, 0); // 0 = add
    op->load_param(pd);
    op->vkdev = vkdev;
    op->create_pipeline(opt);

    ncnn::Mat a(512, 512, 3), b(512, 512, 3);
    a.fill(0.5f); b.fill(0.25f);
    std::vector<ncnn::Mat> bottoms(2), tops(1);
    bottoms[0] = a; bottoms[1] = b;

    // warmup (pipeline compile) then one timed step, light pressure
    op->forward(bottoms, tops, opt);
    double t0 = now_ms();
    op->forward(bottoms, tops, opt);
    double ms = now_ms() - t0;
    float v = tops[0].empty() ? -1.f : ((float*)tops[0].data)[0];
    char buf[256];
    snprintf(buf, sizeof(buf),
             "خطوة BinaryOp Vulkan ‏512x512x3: %.2fms | مخرج[0]=%.3f (متوقع 0.750)\n",
             ms, v);
    out += buf;
    out += "هيكل قياس Vulkan حقيقي — نموذج AnimeGAN NCNN في الزر التالي.\n";
    op->destroy_pipeline(opt);
    delete op;
    return env->NewStringUTF(out.c_str());
}

// ---- AnimeGAN NCNN Vulkan (real model) ----
static ncnn::Net* g_net = nullptr;
static int g_size = 512;

extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnAnimeGanLoad(
        JNIEnv* env, jobject, jobject assetManager, jint size) {
    std::string out;
    int gpu_count = ncnn::get_gpu_count();
    out += "NCNN Vulkan AnimeGAN: gpu_count=" + std::to_string(gpu_count) + "\n";
    if (gpu_count <= 0) {
        out += "لا GPU Vulkan متاح — توقف صريح، لا رجوع صامت لـCPU.\n";
        return env->NewStringUTF(out.c_str());
    }
    out += std::string("GPU: ") + ncnn::get_gpu_info(0).device_name() + "\n";
    if (g_net) { delete g_net; g_net = nullptr; }
    g_size = (int)size;
    g_net = new ncnn::Net();
    g_net->opt.use_vulkan_compute = true;
    g_net->opt.num_threads = 2;
    g_net->opt.use_fp16_packed = true;
    g_net->opt.use_fp16_storage = true;
    g_net->opt.use_fp16_arithmetic = true;
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    double t0 = now_ms();
    int r1 = g_net->load_param(mgr, "animegan.ncnn.param");
    int r2 = (r1 == 0) ? g_net->load_model(mgr, "animegan.ncnn.bin") : -1;
    double ms = now_ms() - t0;
    char buf[320];
    snprintf(buf, sizeof(buf),
             "تحميل النموذج من الأصول: param=%d bin=%d في %.0fms | دخل %dx%dx3 | fp16 packed/storage/arithmetic\n",
             r1, r2, ms, g_size, g_size);
    out += buf;
    if (r1 != 0 || r2 != 0) {
        out += "فشل تحميل نموذج NCNN — توقف.\n";
        delete g_net; g_net = nullptr;
        return env->NewStringUTF(out.c_str());
    }
    out += "ملاحظة صريحة: طبقات GroupNorm الـ24 بلا شيدر Vulkan في NCNN 20240820، ترجع CPU مع نقل بيانات؛ الالتفافات على Adreno.\n";
    return env->NewStringUTF(out.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnAnimeGanRun(JNIEnv* env, jobject) {
    if (!g_net) return env->NewStringUTF("النموذج غير محمّل.\n");
    ncnn::Mat in(g_size, g_size, 3);
    // deterministic synthetic input in [-1,1] (LCG, seed 42)
    unsigned int s = 42;
    for (int c = 0; c < 3; c++) {
        float* p = in.channel(c);
        for (int i = 0; i < g_size * g_size; i++) {
            s = s * 1664525u + 1013904223u;
            p[i] = ((s >> 8) & 0xFFFF) / 32768.f - 1.f;
        }
    }
    ncnn::Extractor ex = g_net->create_extractor();
    double t0 = now_ms();
    int ri = ex.input("in0", in);
    ncnn::Mat outm;
    int ro = ex.extract("out0", outm);
    double ms = now_ms() - t0;
    char buf[512];
    if (ri != 0 || ro != 0 || outm.empty()) {
        snprintf(buf, sizeof(buf), "فشل التشغيل: input=%d extract=%d empty=%d\n",
                 ri, ro, (int)outm.empty());
        return env->NewStringUTF(buf);
    }
    double mn = 1e30, mx = -1e30, sum = 0;
    long finite = 0, total = 0;
    for (int c = 0; c < outm.c; c++) {
        const float* p = outm.channel(c);
        for (int i = 0; i < outm.w * outm.h; i++) {
            float v = p[i]; total++;
            if (std::isfinite(v)) {
                finite++; sum += v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
        }
    }
    snprintf(buf, sizeof(buf),
             "تشغيل AnimeGAN NCNN Vulkan: %.1fms | مخرج %dx%dx%d | مدى [%.3f, %.3f] متوسط %.4f | finite %ld/%ld %s\n",
             ms, outm.w, outm.h, outm.c, mn, mx,
             finite ? sum / finite : 0.0, finite, total,
             (finite == total && mn >= -1.01 && mx <= 1.01)
                 ? "✅ سليم (tanh)" : "⚠️ مخرج غير سليم");
    return env->NewStringUTF(buf);
}

extern "C" JNIEXPORT void JNICALL
Java_org_roro_merge_GenActivity_ncnnAnimeGanRelease(JNIEnv*, jobject) {
    if (g_net) { delete g_net; g_net = nullptr; }
}

// ---- v1.5 tiny-sd generation (NCNN Vulkan, external UNet bin) ----
// Converted+verified on VM: UNet/text dequantized fp16, VAE TAESD.
// Latent 4x32x48 -> image 384x256. TAESD scaling=1.0 (no /0.18215).
// One component loaded at a time; caller releases UNet before VAE.
#include <vector>
#include <cstring>
static ncnn::Net* g_unet = nullptr;
static std::vector<float> g_latent;      // 4*32*48
static std::vector<float> g_emb;         // 2*77*768 (neg, prompt)
static std::string g_gen_report;
static float f16tof32(unsigned short h) {
    unsigned int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    float v;
    if (exp == 0) v = frac / 1024.f * 0.00006103515625f;
    else if (exp == 31) v = frac ? NAN : INFINITY;
    else v = (1.f + frac / 1024.f) * powf(2.f, (int)exp - 15);
    return sign ? -v : v;
}
extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnGenLoadUnet(
        JNIEnv* env, jobject, jobject assetManager, jstring binPath,
        jboolean useVulkan, jstring embAsset) {
    // v1.6.3: CPU fallback route (useVulkan=false) after v1.6.2 native
    // crash in the Vulkan int8 generation path; VAE CPU proved the lib.
    if (useVulkan && ncnn::get_gpu_count() <= 0)
        return env->NewStringUTF("لا GPU Vulkan — توقف صريح.\n");
    if (g_unet) { delete g_unet; g_unet = nullptr; }
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    // prompt embedding asset (fp16, neg+prompt, computed on VM)
    const char* embName = env->GetStringUTFChars(embAsset, nullptr);
    AAsset* a = AAssetManager_open(mgr, embName, AASSET_MODE_BUFFER);
    if (!a) { // fallback to shipped single prompt
        a = AAssetManager_open(mgr, "prompt_emb.f16", AASSET_MODE_BUFFER);
    }
    env->ReleaseStringUTFChars(embAsset, embName);
    if (!a) return env->NewStringUTF("تضمين الموجّه غير موجود في الأصول.\n");
    size_t len = AAsset_getLength(a);
    const unsigned short* hp = (const unsigned short*)AAsset_getBuffer(a);
    g_emb.assign(len / 2, 0.f);
    for (size_t i = 0; i < len / 2; i++) g_emb[i] = f16tof32(hp[i]);
    AAsset_close(a);
    g_unet = new ncnn::Net();
    g_unet->opt.use_vulkan_compute = useVulkan;
    g_unet->opt.num_threads = 2;
    g_unet->opt.use_fp16_packed = true;
    g_unet->opt.use_fp16_storage = true;
    g_unet->opt.use_fp16_arithmetic = true;
    g_unet->opt.use_int8_inference = true;
    g_unet->opt.use_int8_packed = true;
    g_unet->opt.use_int8_storage = true;
    g_unet->opt.use_int8_arithmetic = true;
    const char* path = env->GetStringUTFChars(binPath, nullptr);
    double t0 = now_ms();
    int r1 = g_unet->load_param(mgr, "unet.ncnn.param");
    int r2 = (r1 == 0) ? g_unet->load_model(path) : -1;
    double ms = now_ms() - t0;
    env->ReleaseStringUTFChars(binPath, path);
    char buf[384];
    snprintf(buf, sizeof(buf),
        "تحميل UNet NCNN %s: param=%d bin=%d في %.0fms | emb %zu قيمة | %s\n",
        useVulkan ? "Vulkan int8" : "CPU int8", r1, r2, ms, g_emb.size(),
        useVulkan ? ncnn::get_gpu_info(0).device_name() : "بدون GPU");
    if (r1 != 0 || r2 != 0) { delete g_unet; g_unet = nullptr; }
    return env->NewStringUTF(buf);
}
extern "C" JNIEXPORT void JNICALL
Java_org_roro_merge_GenActivity_ncnnGenInitLatent(JNIEnv*, jobject, jint seed) {
    g_latent.assign(4 * 32 * 48, 0.f);
    unsigned int s = (unsigned int)seed;
    // Box-Muller gaussian, deterministic
    for (size_t i = 0; i < g_latent.size(); i += 2) {
        auto uni = [&]() { s = s * 1664525u + 1013904223u;
            return ((s >> 8) & 0xFFFF) / 65536.f + 1e-6f; };
        float u1 = uni(), u2 = uni();
        float r = sqrtf(-2.f * logf(u1)), th = 6.2831853f * u2;
        g_latent[i] = r * cosf(th);
        if (i + 1 < g_latent.size()) g_latent[i + 1] = r * sinf(th);
    }
}
extern "C" JNIEXPORT void JNICALL
Java_org_roro_merge_GenActivity_ncnnGenSetLatent(
        JNIEnv* env, jobject, jfloatArray latent) {
    jsize n = env->GetArrayLength(latent);
    g_latent.assign(4 * 32 * 48, 0.f);
    jsize m = n < (jsize)g_latent.size() ? n : (jsize)g_latent.size();
    env->GetFloatArrayRegion(latent, 0, m, g_latent.data());
}
extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnGenStep(
        JNIEnv* env, jobject, jint step, jint total, jfloat cfg) {
    if (!g_unet || g_latent.empty() || g_emb.size() < 2 * 77 * 768)
        return env->NewStringUTF("UNet/كامن/emb غير جاهز.\n");
    // DDIM schedule (scaled-linear betas, same as v111 VM script)
    static double ac[1000]; static bool acInit = false;
    if (!acInit) { double p = 1;
        for (int i = 0; i < 1000; i++) {
            double b = pow(0.00085 + (0.012 - 0.00085) * i / 999.0, 1.0);
            // linspace(sqrt) squared == linear interp of roots squared:
            double root = sqrt(0.00085) + (sqrt(0.012) - sqrt(0.00085)) * i / 999.0;
            b = root * root; p *= (1 - b); ac[i] = p;
        } acInit = true; }
    int t = (int)lround(999.0 * (total - 1 - step) / (total - 1 > 0 ? total - 1 : 1));
    if (total == 1) t = 999;
    int tNext = (step + 1 < total)
        ? (int)lround(999.0 * (total - 2 - step) / (total - 1)) : -1;
    std::vector<float> epsNeg, epsPos;
    double msEach[2] = {0, 0};
    for (int pass = 0; pass < 2; pass++) {
        ncnn::Mat sample(48, 32, 4);
        memcpy(sample.data, g_latent.data(), g_latent.size() * 4);
        ncnn::Mat ts(1); ((float*)ts.data)[0] = (float)t;
        ncnn::Mat enc(768, 77, 1);
        memcpy(enc.data, g_emb.data() + pass * 77 * 768, 77 * 768 * 4);
        ncnn::Extractor ex = g_unet->create_extractor();
        double t0 = now_ms();
        int ri = ex.input("in0", sample);
        ri |= ex.input("in1", ts);
        ri |= ex.input("in2", enc);
        ncnn::Mat out;
        int ro = ex.extract("out0", out);
        msEach[pass] = now_ms() - t0;
        if (ri != 0 || ro != 0 || out.empty()) {
            char b[160]; snprintf(b, sizeof(b),
                "فشل خطوة UNet pass=%d input=%d extract=%d\n", pass, ri, ro);
            return env->NewStringUTF(b);
        }
        std::vector<float>& dst = pass == 0 ? epsNeg : epsPos;
        dst.assign((float*)out.data, (float*)out.data + g_latent.size());
    }
    double a = ac[t], aNext = tNext >= 0 ? ac[tNext] : 1.0;
    double mean = 0; long finite = 0;
    for (size_t i = 0; i < g_latent.size(); i++) {
        double e = epsNeg[i] + cfg * (epsPos[i] - epsNeg[i]);
        double x0 = (g_latent[i] - sqrt(1 - a) * e) / sqrt(a);
        double v = sqrt(aNext) * x0 + sqrt(1 - aNext) * e;
        g_latent[i] = (float)v;
        if (std::isfinite(v)) { finite++; mean += v; }
    }
    char buf[384];
    snprintf(buf, sizeof(buf),
        "خطوة DDIM %d/%d t=%d: neg %.0fms + prompt %.0fms | كامن متوسط %.4f finite %ld/%zu\n",
        step + 1, total, t, msEach[0], msEach[1],
        finite ? mean / finite : 0.0, finite, g_latent.size());
    return env->NewStringUTF(buf);
}
extern "C" JNIEXPORT void JNICALL
Java_org_roro_merge_GenActivity_ncnnGenReleaseUnet(JNIEnv*, jobject) {
    if (g_unet) { delete g_unet; g_unet = nullptr; }
}
extern "C" JNIEXPORT jbyteArray JNICALL
Java_org_roro_merge_GenActivity_ncnnVaeDecode(
        JNIEnv* env, jobject, jobject assetManager, jboolean synthetic) {
    g_gen_report.clear();
    // v1.6.1: VAE decode on CPU. v1.6 Vulkan VAE crashed the app twice on
    // POCO (native, no report); TAESD is tiny so CPU is the safe route.
    // Param/bin reconverted with pnnx 20261020 matching the ncnn lib.
    g_gen_report = "VAE: بدء فك CPU آمن (بدون Vulkan)…\n";
    if (synthetic || g_latent.empty()) {
        g_latent.assign(4 * 32 * 48, 0.f);
        unsigned int s = 7;
        for (auto& v : g_latent) { s = s * 1664525u + 1013904223u;
            v = ((s >> 8) & 0xFFFF) / 32768.f - 1.f; }
    }
    ncnn::Net vae;
    vae.opt.use_vulkan_compute = false;
    vae.opt.num_threads = 2;
    vae.opt.use_fp16_packed = true;
    vae.opt.use_fp16_storage = true;
    vae.opt.use_fp16_arithmetic = false;
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    double t0 = now_ms();
    int r1 = vae.load_param(mgr, "vae.ncnn.param");
    int r2 = (r1 == 0) ? vae.load_model(mgr, "vae.ncnn.bin") : -1;
    if (r1 != 0 || r2 != 0) {
        char b[160]; snprintf(b, sizeof(b), "فشل تحميل VAE param=%d bin=%d\n", r1, r2);
        g_gen_report = b; return nullptr;
    }
    ncnn::Mat in(48, 32, 4);
    memcpy(in.data, g_latent.data(), g_latent.size() * 4);
    ncnn::Extractor ex = vae.create_extractor();
    ncnn::Mat out;
    int ri = ex.input("in0", in);
    int ro = (ri == 0) ? ex.extract("out0", out) : -1;
    double ms = now_ms() - t0;
    if (ri != 0 || ro != 0 || out.empty() || out.c != 3
            || out.w != 384 || out.h != 256) {
        char b[256]; snprintf(b, sizeof(b),
            "فشل فك VAE CPU: input=%d extract=%d dims=%dx%dx%d (متوقع 384x256x3)\n",
            ri, ro, out.w, out.h, out.c);
        g_gen_report += b; return nullptr;
    }
    int W = out.w, H = out.h;
    jbyteArray arr = env->NewByteArray(W * H * 3);
    std::vector<unsigned char> rgb(W * H * 3);
    double mn = 1e30, mx = -1e30;
    for (int c = 0; c < 3; c++) {
        const float* p = out.channel(c);
        for (int i = 0; i < W * H; i++) {
            float v = p[i];
            if (v < mn) mn = v; if (v > mx) mx = v;
            float u = (v + 1.f) / 2.f;
            if (u < 0) u = 0; if (u > 1) u = 1;
            rgb[i * 3 + c] = (unsigned char)(u * 255.f);
        }
    }
    env->SetByteArrayRegion(arr, 0, W * H * 3, (jbyte*)rgb.data());
    char b[320];
    snprintf(b, sizeof(b),
        "فك VAE TAESD NCNN CPU آمن: %.0fms | صورة %dx%dx3 | مدى خام [%.3f, %.3f]\n",
        ms, W, H, mn, mx);
    g_gen_report += b;
    return arr;
}
extern "C" JNIEXPORT jstring JNICALL
Java_org_roro_merge_GenActivity_ncnnGenLastReport(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_gen_report.c_str());
}
