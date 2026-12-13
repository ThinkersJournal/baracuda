// SPDX-FileCopyrightText: 2026 Eric Evans
// SPDX-License-Identifier: MIT OR Apache-2.0
// Device behaviour of the kernel helper headers that no kernel includes (SA-29).
// Launches each helper and compares with a host computation. Run by
// `tools/check-helper-instantiation.py --device`, under the gpu-run lock.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "baracuda_block_atomic.cuh"
#include "baracuda_coord_unravel.cuh"
#include "baracuda_hmath.cuh"
#include "baracuda_smem_row_stager.cuh"
#include "baracuda_smem_scan.cuh"
#include "baracuda_smem_tile.cuh"

static int g_checks = 0;
static int g_failures = 0;

static void report(const char* name, long long bad) {
    ++g_checks;
    if (bad != 0) ++g_failures;
    std::printf("%s %s (%lld wrong)\n", bad ? "FAIL" : "ok  ", name, bad);
}

#define CUDA(call)                                                                    \
    do {                                                                              \
        const cudaError_t e_ = (call);                                                \
        if (e_ != cudaSuccess) {                                                      \
            std::printf("FAIL %s:%d %s: %s\n", __FILE__, __LINE__, #call,             \
                        cudaGetErrorString(e_));                                      \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

// Waits for the launch just made; a device fault ends the run here.
#define LAUNCHED()                    \
    do {                              \
        CUDA(cudaGetLastError());     \
        CUDA(cudaDeviceSynchronize()); \
    } while (0)

template <typename T>
struct Buf {
    T* d = nullptr;
    size_t n;
    explicit Buf(const std::vector<T>& h) : n(h.size()) {
        CUDA(cudaMalloc(&d, n * sizeof(T)));
        CUDA(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buf() { cudaFree(d); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        CUDA(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

// ── smem_row_stager ─────────────────────────────────────────────────────────

template <typename S, typename G>
__global__ void stage_kernel(const G* x, G* y, int64_t n) {
    extern __shared__ __align__(8) unsigned char raw[];
    S* smem = reinterpret_cast<S*>(raw);
    baracuda::smem_stage_row(smem, x, n);
    baracuda::smem_unstage_row(y, smem, n);
}

template <typename S, typename G>
__global__ void stage_strided_kernel(const G* x, G* y, int64_t n, int64_t stride) {
    extern __shared__ __align__(8) unsigned char raw[];
    S* smem = reinterpret_cast<S*>(raw);
    baracuda::smem_stage_row_strided(smem, x, n, stride);
    baracuda::smem_unstage_row_strided(y, smem, n, stride);
}

// Values are integers below 128, exact in every element type.
template <typename S, typename G, typename Make, typename Value>
static void check_stager(const char* name, Make make, Value value) {
    const int64_t n = 1000, stride = 3;
    std::vector<G> x(n * stride), zero(n * stride, make(0));
    for (size_t i = 0; i < x.size(); ++i) x[i] = make(static_cast<int>(i % 127) + 1);
    long long bad = 0;
    {
        Buf<G> dx(x), dy(zero);
        stage_kernel<S, G><<<1, 256, n * sizeof(S)>>>(dx.d, dy.d, n);
        LAUNCHED();
        const std::vector<G> y = dy.get();
        for (int64_t i = 0; i < n * stride; ++i)
            bad += value(y[i]) != (i < n ? value(x[i]) : 0.0);
    }
    {
        Buf<G> dx(x), dy(zero);
        stage_strided_kernel<S, G><<<1, 256, n * sizeof(S)>>>(dx.d, dy.d, n, stride);
        LAUNCHED();
        const std::vector<G> y = dy.get();
        for (int64_t i = 0; i < n * stride; ++i)
            bad += value(y[i]) != (i % stride == 0 ? value(x[i]) : 0.0);
    }
    report(name, bad);
}

// ── coord_unravel ───────────────────────────────────────────────────────────

using baracuda::coord::DimsI32;
using baracuda::coord::DimsI64;

__global__ void unravel_kernel(int64_t n, int32_t rank, DimsI32 shape, DimsI64 a, DimsI64 b,
                               DimsI64 c, DimsI64 d, int64_t* out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t* o = out + i * 10;
    o[0] = baracuda::coord::unravel_offset_1(i, rank, shape, a);
    baracuda::coord::unravel_offsets_2(i, rank, shape, a, b, o[1], o[2]);
    baracuda::coord::unravel_offsets_3(i, rank, shape, a, b, c, o[3], o[4], o[5]);
    baracuda::coord::unravel_offsets_4(i, rank, shape, a, b, c, d, o[6], o[7], o[8], o[9]);
}

static void check_unravel() {
    // Rank 4; the strides include a broadcast (0) and a negative one.
    const int32_t rank = 4;
    DimsI32 shape = {{3, 5, 7, 11}};
    DimsI64 s[4] = {{{385, 77, 11, 1}}, {{0, 11, 0, 1}}, {{-1155, 1, 13, 99}}, {{1, 0, 0, 0}}};
    const int64_t n = 3 * 5 * 7 * 11;
    Buf<int64_t> out(std::vector<int64_t>(n * 10, -1));
    unravel_kernel<<<(n + 255) / 256, 256>>>(n, rank, shape, s[0], s[1], s[2], s[3], out.d);
    LAUNCHED();
    const std::vector<int64_t> o = out.get();
    const int which[10] = {0, 0, 1, 0, 1, 2, 0, 1, 2, 3};
    long long bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t c[4] = {i / 385, (i / 77) % 5, (i / 11) % 7, i % 11};
        int64_t want[4] = {0, 0, 0, 0};
        for (int k = 0; k < 4; ++k)
            for (int d = 0; d < rank; ++d) want[k] += c[d] * s[k].v[d];
        for (int k = 0; k < 10; ++k) bad += o[i * 10 + k] != want[which[k]];
    }
    report("coord_unravel offsets_1..4", bad);
}

// ── smem_scan ───────────────────────────────────────────────────────────────

__global__ void scan_kernel(const float* x, const double* xd, float* out, double* outd,
                            int n) {
    __shared__ float buf[32];
    __shared__ double bufd[32];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = x[i];
    out[i] = baracuda::scan::block_scan_inclusive_sum_f32(v, buf);
    __syncthreads();
    out[n + i] = baracuda::scan::block_scan_inclusive_max_f32(v, buf);
    __syncthreads();
    out[2 * n + i] = baracuda::scan::block_scan_inclusive_min_f32(v, buf);
    __syncthreads();
    out[3 * n + i] = baracuda::scan::block_scan_exclusive_sum_f32(v, buf);
    outd[i] = baracuda::scan::block_scan_inclusive_sum_f64(xd[i], bufd);
    __syncthreads();
    outd[n + i] = baracuda::scan::block_scan_exclusive_sum_f64(xd[i], bufd);
}

static void check_scan(int block) {
    const int blocks = 3, n = blocks * block;
    std::vector<float> x(n);
    std::vector<double> xd(n);
    for (int i = 0; i < n; ++i) {
        const int v = (i * 37) % 23 - 11;  // small integers: every sum is exact
        x[i] = static_cast<float>(v);
        xd[i] = v;
    }
    Buf<float> dx(x), out(std::vector<float>(4 * n, -12345.f));
    Buf<double> dxd(xd), outd(std::vector<double>(2 * n, -12345.0));
    scan_kernel<<<blocks, block>>>(dx.d, dxd.d, out.d, outd.d, n);
    LAUNCHED();
    const std::vector<float> o = out.get();
    const std::vector<double> od = outd.get();
    long long bad = 0;
    for (int b = 0; b < blocks; ++b) {
        float sum = 0, mx = -INFINITY, mn = INFINITY;
        for (int t = 0; t < block; ++t) {
            const int i = b * block + t;
            bad += o[3 * n + i] != sum;
            bad += od[n + i] != static_cast<double>(sum);
            sum += x[i];
            mx = fmaxf(mx, x[i]);
            mn = fminf(mn, x[i]);
            bad += o[i] != sum;
            bad += o[n + i] != mx;
            bad += o[2 * n + i] != mn;
            bad += od[i] != static_cast<double>(sum);
        }
    }
    char name[64];
    std::snprintf(name, sizeof name, "smem_scan, block of %d", block);
    report(name, bad);
}

// ── smem_tile ───────────────────────────────────────────────────────────────

constexpr int ROWS = 8, COLS = 16, THREADS = 64;

__global__ void tile_row_kernel(const float* src, int src_stride, float* dst, int dst_stride) {
    __shared__ baracuda::tile::SmemTile2D<float, ROWS, COLS> tile;
    baracuda::tile::tile_load_row_major<THREADS>(tile, src, src_stride);
    baracuda::tile::tile_store_row_major<THREADS>(dst, tile, dst_stride);
}

__global__ void tile_col_kernel(const float* src, int src_stride, float* dst) {
    __shared__ baracuda::tile::SmemTile2D<float, ROWS, COLS> tile;
    baracuda::tile::tile_load_col_major<THREADS>(tile, src, src_stride);
    baracuda::tile::tile_store_row_major<THREADS>(dst, tile, COLS);
}

// `offset` moves both base pointers off their 16-byte alignment.
static void check_tile_row(const char* name, int offset, int src_stride, int dst_stride) {
    std::vector<float> src(offset + ROWS * src_stride), dst(offset + ROWS * dst_stride, -1.f);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);
    Buf<float> ds(src), dd(dst);
    tile_row_kernel<<<1, THREADS>>>(ds.d + offset, src_stride, dd.d + offset, dst_stride);
    LAUNCHED();
    const std::vector<float> o = dd.get();
    std::vector<float> want = dst;
    for (int r = 0; r < ROWS; ++r)
        for (int c = 0; c < COLS; ++c)
            want[offset + r * dst_stride + c] = src[offset + r * src_stride + c];
    long long bad = 0;
    for (size_t i = 0; i < o.size(); ++i) bad += o[i] != want[i];
    report(name, bad);
}

static void check_tile_col() {
    const int stride = 11;
    std::vector<float> src(COLS * stride);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);
    Buf<float> ds(src), dd(std::vector<float>(ROWS * COLS, -1.f));
    tile_col_kernel<<<1, THREADS>>>(ds.d, stride, dd.d);
    LAUNCHED();
    const std::vector<float> o = dd.get();
    long long bad = 0;
    for (int r = 0; r < ROWS; ++r)
        for (int c = 0; c < COLS; ++c) bad += o[r * COLS + c] != src[c * stride + r];
    report("smem_tile load_col_major", bad);
}

// ── atomics ─────────────────────────────────────────────────────────────────

constexpr int CELLS = 64, PER_CELL = 64;

template <typename T>
__global__ void atomic_kernel(T* cells, const T* vals, int op) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    T* cell = cells + i % CELLS;
    switch (op) {
        case 0: baracuda::atomic::add<T>(cell, vals[i]); break;
        case 1: baracuda::atomic::max<T>(cell, vals[i]); break;
        case 2: baracuda::atomic::min<T>(cell, vals[i]); break;
        default: baracuda::atomic::mul<T>(cell, vals[i]); break;
    }
}

// Every value and every result is an integer exact in bf16 (at most 256 in
// magnitude), so no result depends on the order of the updates.
template <typename T, typename Make, typename Value>
static void check_atomic(const char* type, Make make, Value value, bool is_signed) {
    const char* ops[4] = {"add", "max", "min", "mul"};
    const int n = CELLS * PER_CELL;
    for (int op = 0; op < 4; ++op) {
        std::vector<int> v(n);
        std::vector<int> want(CELLS, op == 0 ? 2 : op == 1 ? 3 : op == 2 ? 60 : 1);
        std::vector<T> vals(n), cells(CELLS);
        for (int c = 0; c < CELLS; ++c) cells[c] = make(want[c]);
        for (int i = 0; i < n; ++i) {
            const int round = i / CELLS, cell = i % CELLS;
            int x = (round * 29 + cell) % 101;
            if (is_signed && (op == 1 || op == 2)) x -= 50;
            if (op == 0) x = 1 + (cell % 3);
            if (op == 3) x = round < cell % 8 ? 2 : 1;
            v[i] = x;
            vals[i] = make(x);
            int& w = want[cell];
            w = op == 0 ? w + x : op == 1 ? (x > w ? x : w) : op == 2 ? (x < w ? x : w) : w * x;
        }
        Buf<T> dc(cells), dv(vals);
        atomic_kernel<T><<<n / 256, 256>>>(dc.d, dv.d, op);
        LAUNCHED();
        const std::vector<T> o = dc.get();
        long long bad = 0;
        for (int c = 0; c < CELLS; ++c) bad += value(o[c]) != static_cast<double>(want[c]);
        char name[64];
        std::snprintf(name, sizeof name, "atomic::%s<%s>", ops[op], type);
        report(name, bad);
    }
}

// ── hmath ───────────────────────────────────────────────────────────────────

constexpr int PATTERNS = 1 << 16;

template <typename H>
__host__ __device__ H from_bits(unsigned short b) {
    H h;
    std::memcpy(&h, &b, sizeof h);
    return h;
}
template <typename H>
static unsigned short to_bits(H h) {
    unsigned short b;
    std::memcpy(&b, &h, sizeof b);
    return b;
}

// Second and third operands, spread over all patterns.
__host__ __device__ inline unsigned short mix_b(int i) { return static_cast<unsigned short>(i * 40503u + 12345u); }
__host__ __device__ inline unsigned short mix_c(int i) { return static_cast<unsigned short>(i * 25173u + 13849u); }

template <typename H, typename H2>
__global__ void hmath_kernel(H* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const H a = from_bits<H>(static_cast<unsigned short>(i));
    const H b = from_bits<H>(mix_b(i));
    const H c = from_bits<H>(mix_c(i));
    const H r[9] = {
        baracuda::hmath::hexp(a),    baracuda::hmath::hlog(a),    baracuda::hmath::htanh(a),
        baracuda::hmath::hsigmoid(a), baracuda::hmath::hsqrt(a),  baracuda::hmath::hadd(a, b),
        baracuda::hmath::hsub(a, b), baracuda::hmath::hmul(a, b), baracuda::hmath::hfma(a, b, c)};
    for (int k = 0; k < 9; ++k) out[k * PATTERNS + i] = r[k];
    H2 pa, pb, pc;
    pa.x = a; pa.y = b;
    pb.x = b; pb.y = c;
    pc.x = c; pc.y = a;
    const H2 p[3] = {baracuda::hmath::hadd2(pa, pb), baracuda::hmath::hmul2(pa, pb),
                     baracuda::hmath::hfma2(pa, pb, pc)};
    for (int k = 0; k < 3; ++k) {
        out[(9 + 2 * k) * PATTERNS + i] = p[k].x;
        out[(10 + 2 * k) * PATTERNS + i] = p[k].y;
    }
}

// Within `ulps` steps of the expected value; any NaN matches any NaN.
static bool near_bits(unsigned short got, unsigned short want, float g, float w, int ulps) {
    if (std::isnan(g) || std::isnan(w)) return std::isnan(g) && std::isnan(w);
    auto order = [](unsigned short b) { return (b & 0x8000) ? -(int)(b & 0x7fff) : (int)(b & 0x7fff); };
    const int d = order(got) - order(want);
    return d <= ulps && d >= -ulps;
}

template <typename H, typename H2, typename To, typename From>
static void check_hmath(const char* type, To to_f, From from_f) {
    Buf<H> out(std::vector<H>(15 * PATTERNS, from_f(0.f)));
    hmath_kernel<H, H2><<<PATTERNS / 256, 256>>>(out.d);
    LAUNCHED();
    const std::vector<H> o = out.get();
    const char* names[15] = {"hexp", "hlog", "htanh", "hsigmoid", "hsqrt", "hadd", "hsub", "hmul",
                             "hfma", "hadd2.x", "hadd2.y", "hmul2.x", "hmul2.y", "hfma2.x", "hfma2.y"};
    for (int k = 0; k < 15; ++k) {
        long long bad = 0;
        for (int i = 0; i < PATTERNS; ++i) {
            const float a = to_f(from_bits<H>(static_cast<unsigned short>(i)));
            const float b = to_f(from_bits<H>(mix_b(i)));
            const float c = to_f(from_bits<H>(mix_c(i)));
            const float want[15] = {std::exp(a), std::log(a), std::tanh(a), 1.f / (1.f + std::exp(-a)),
                                    std::sqrt(a), a + b, a - b, a * b, std::fma(a, b, c),
                                    a + b, b + c, a * b, b * c, std::fma(a, b, c), std::fma(b, c, a)};
            const H w = from_f(want[k]);
            const H g = o[k * PATTERNS + i];
            // Add, sub, mul are exact. The host and device libm differ by an
            // ulp of f32, and fma rounds once on the device.
            const int ulps = (k < 4 || k == 8 || k >= 13) ? 1 : 0;
            // bf16 subnormal results may be flushed by the native instructions.
            const bool flushed = std::fabs(want[k]) < 1.1754944e-38f && to_f(g) == 0.f;
            bad += !flushed && !near_bits(to_bits(g), to_bits(w), to_f(g), to_f(w), ulps);
        }
        char name[64];
        std::snprintf(name, sizeof name, "hmath::%s<%s>", names[k], type);
        report(name, bad);
    }
}

int main() {
    auto mf = [](int v) { return static_cast<float>(v); };
    auto md = [](int v) { return static_cast<double>(v); };
    auto mh = [](int v) { return __float2half(static_cast<float>(v)); };
    auto mb = [](int v) { return __float2bfloat16(static_cast<float>(v)); };
    auto vf = [](float v) { return static_cast<double>(v); };
    auto vd = [](double v) { return v; };
    auto vh = [](__half v) { return static_cast<double>(__half2float(v)); };
    auto vb = [](__nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); };

    check_stager<float, float>("smem_row_stager f32", mf, vf);
    check_stager<float, __half>("smem_row_stager f16", mh, vh);
    check_stager<float, __nv_bfloat16>("smem_row_stager bf16", mb, vb);
    check_stager<double, double>("smem_row_stager f64", md, vd);
    check_unravel();
    for (int block : {32, 64, 256, 1024}) check_scan(block);
    check_tile_row("smem_tile row major, aligned", 0, 20, 24);
    check_tile_row("smem_tile row major, odd strides", 0, 19, 17);
    check_tile_row("smem_tile row major, unaligned base", 1, 20, 24);
    check_tile_col();
    check_atomic<float>("f32", mf, vf, true);
    check_atomic<double>("f64", md, vd, true);
    check_atomic<__half>("f16", mh, vh, true);
    check_atomic<__nv_bfloat16>("bf16", mb, vb, true);
    check_atomic<int>("i32", [](int v) { return v; }, [](int v) { return (double)v; }, true);
    check_atomic<unsigned>("u32", [](int v) { return (unsigned)v; }, [](unsigned v) { return (double)v; }, false);
    check_atomic<long long>("i64", [](int v) { return (long long)v; }, [](long long v) { return (double)v; }, true);
    check_atomic<unsigned long long>("u64", [](int v) { return (unsigned long long)v; },
                                     [](unsigned long long v) { return (double)v; }, false);
    check_hmath<__half, __half2>(
        "f16", [](__half h) { return __half2float(h); }, [](float f) { return __float2half(f); });
    check_hmath<__nv_bfloat16, __nv_bfloat162>(
        "bf16", [](__nv_bfloat16 h) { return __bfloat162float(h); },
        [](float f) { return __float2bfloat16(f); });

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
