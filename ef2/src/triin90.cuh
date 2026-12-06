// triin90.cuh - ESMFold2's triangle input kernel on Hopper (sm_90a), for an H100/H200 in place of triIn256K (af3/src/fused256.cuh), with its
// contract: the pair (bf16, the fused trunk's PAIR16, or f32) LayerNormed, the a and b projections gated and masked into the channel-major
// bf16 planes the contraction reads (a = sigmoid(x Wag) (x Wap) mask, b likewise), and the output gate's raw projection x Wog into t2,
// [Lp][Lp][C] f16 rows. Persistent CTAs of three warpgroups: one producer issuing TMA (the 128-token pair tile, then a 4-slot ring of the
// weight blocks), two consumers of 64 tokens each (LayerNorm into f16 A fragments in registers, wgmma m64n64k16 against the weight block in
// shared memory, the epilogue staged by stmatrix and stored by TMA). 20 weight blocks of 64 outputs: 16 for the a/b planes (32 gates, then
// the 32 projections they gate), 4 for t2. The design follows biohub's esm 3.5.1 "fast" Hopper kernels (opt_core's trimul_native K1).
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <utility>

namespace tri90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TRI90 1
#else
#define LF_TRI90 0
#endif

constexpr int CZ = 256, KS = CZ / 16;                    // channels; k-steps of 16
constexpr int BI = 2, BJ = 64, BMT = BI * BJ;            // a tile: 2 pair rows x 64 tokens (each consumer warpgroup one row's 64)
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);         // consumer warpgroups; threads (+ the producer warpgroup)
constexpr int PROD_REGS = 40, CONS_REGS = 232;           // setmaxnreg split of 384 x 168 registers
constexpr int CHUNK_BYTES = BMT * 128;                   // the tile in chunks of [128 tokens][128 bytes] (64 bf16 or 32 f32 channels), swizzled rows
constexpr int NKC = CZ / 64, SKCH = 2, SPB = NKC / SKCH; // weight k-chunks of [64 n][64 k] f16 (8 KB); 2 a slot; 2 slots a block
constexpr int SLOT_BYTES = SKCH * 8192, NSLOT = 4;
constexpr int NAB = 2 * CZ / 32, NG = CZ / 64, NBLK = NAB + NG;   // 16 a/b blocks (32 plane channels each), 4 gate blocks (64 t2 channels)
template <bool ZF32> struct Tile { static constexpr int CH = ZF32 ? 32 : 64, NKCA = CZ / CH, BYTES = NKCA * CHUNK_BYTES; };
constexpr int SMEM_W = NSLOT * SLOT_BYTES;
constexpr int STAGE_WG = 16384;                          // a consumer warpgroup's two staging buffers of 8 KB (a/b: [32 ch][64 tok]; t2: [64 tok][64 ch])
constexpr int SMEM_STAGE = NCWG * STAGE_WG, SMEM_GB = 2 * CZ * 4;
constexpr int NBAR = 2 + 2 * NSLOT + 1, SMEM_BAR = 128;
template <bool ZF32> constexpr int smemOf() { return Tile<ZF32>::BYTES + SMEM_W + SMEM_STAGE + SMEM_GB + SMEM_BAR; }
static_assert(smemOf<true>() <= 232448 && smemOf<false>() <= 232448, "shared memory over sm_90's 227 KB");
static_assert(NBAR * 8 <= SMEM_BAR, "barriers");

struct Params {
  CUtensorMap tm_z;      // pair bf16 | f32 [n (i)][n (j)][CZ]: dims {CZ, n, n}, box {64 | 32, BJ, BI}, SW128, out of bounds -> 0
  CUtensorMap tm_w;      // packed weights f16 [NBLK * 64 (n)][CZ (k)]: dims {CZ, NBLK * 64, 1}, box {64, 64, 1}, SW128
  CUtensorMap tm_ab;     // planes bf16 [2 CZ (ch)][np (i)][np (j)]: dims {np, np, 2 CZ}, box {64, 1, 32}, SW128
  CUtensorMap tm_t2;     // t2 f16 [np (i)][np (j)][CZ]: dims {CZ, np, np}, box {64, 64, 1}, SW128
  const float* mask;     // [n][n] f32 or null
  const float* gamma; const float* beta;
  int n, np, tiles_j, num_tiles;
  float eps;
};

#define T90_DEVI __device__ __forceinline__
#if LF_TRI90
T90_DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
T90_DEVI void stsm_x4_t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI void stsm_x4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
T90_DEVI float2 lds64f(uint32_t a) { float2 v; asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a)); return v; }
T90_DEVI float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rcpf(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float rsqrtf_(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
T90_DEVI float sigm(float g) { return rcpf(__fadd_rn(1.f, ex2f(__fmul_rn(-1.4426950408889634f, g)))); }
T90_DEVI uint32_t pack_bf16(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI uint32_t pack_h2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
T90_DEVI void mbar_init(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(b)), "r"(c) : "memory"); }
T90_DEVI void fence_barrier_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
T90_DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
T90_DEVI void mbar_arrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(smem_u32(b)) : "memory"); }
T90_DEVI void mbar_expect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
T90_DEVI void mbar_wait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(phase) : "memory");
}
T90_DEVI void tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
T90_DEVI void tma_store_3d(const CUtensorMap* m, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
               :: "l"(m), "r"(smem_u32(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
T90_DEVI void tma_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
T90_DEVI void tma_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
T90_DEVI void tma_wait_all() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
T90_DEVI void prefetch_map(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> T90_DEVI void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> T90_DEVI void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
T90_DEVI void named_bar_sync(int id, int n) { __syncwarp(); asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
T90_DEVI uint64_t smem_desc(uint32_t a) {        // K-major, 128B swizzle: leading byte offset 16 (unused), stride 1024 (8 rows of 128 B)
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
T90_DEVI void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
T90_DEVI void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
T90_DEVI void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
T90_DEVI void wgmma_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
T90_DEVI void fence_reg(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
T90_DEVI void fence_reg(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
template <int N> T90_DEVI void fence_regs(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(a[i]);
}
template <int N> T90_DEVI void fence_regs(uint32_t (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) fence_reg(a[i]);
}
// D[64x256 f32] (+)= A[64x16 f16, registers] B[16x256 f16, smem descriptor]
T90_DEVI void wgmma_rs_n256(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// D[64x64 f32] (+)= A[64x16 f16, registers] B[16x64 f16, smem descriptor]
T90_DEVI void wgmma_rs_n64d(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
// D[64x64 f32] (+)= A[64x16 f16, smem descriptor] B[16x64 f16, smem descriptor]
T90_DEVI void wgmma_ss_n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}

T90_DEVI uint32_t swz128(uint32_t row, uint32_t col_byte) { return row * 128u + ((((col_byte >> 4) ^ (row & 7u)) << 4) | (col_byte & 15u)); }
T90_DEVI float quad_sum(float v) { v += __shfl_xor_sync(0xffffffffu, v, 1); v += __shfl_xor_sync(0xffffffffu, v, 2); return v; }

T90_DEVI void ldsm_x4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
T90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
T90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
// this warp's 16 rows of the bf16 tile as the m64k256 A fragment (k = 16 ks + 2 q (+1) (+8); [0] row A, [1] row B, [2] A + 8 k, [3] B + 8 k),
// then the LayerNorm in registers (fp32 statistics, two passes, centred variance), the output rounded once to f16 in place
T90_DEVI void ln_regs(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps);
T90_DEVI void ln_frag(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* sG, const float* sB, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  ln_regs(fa, sG, sB, lane, eps);
}
// the LayerNorm of a bf16 A fragment already in registers (pair90.cuh's output kernel takes its fragments by ldmatrix.trans)
T90_DEVI void ln_regs(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
// the same LayerNorm for an f32 tile: statistics and normalisation read the f32 values from shared memory (chunk ks / 2, byte column
// ((ks & 1) 16 + 2 q (+8)) 4), only the output rounded to f16 into the fragment
T90_DEVI void ln_rows32(uint32_t (&fa)[KS][4], uint32_t sA, int rowA, int rowB, const float* sG, const float* sB, int lane, float eps) {
  const int q = lane & 3;
  auto addr = [&](int row, int ks, int hi8) -> uint32_t {
    return sA + (uint32_t)(ks >> 1) * (uint32_t)CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 1) * 16 + 2 * q + 8 * hi8) * 4));
  };
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    sa += (a0.x + a0.y) + (a1.x + a1.y); sb += (b0.x + b0.y) + (b1.x + b1.y);
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    float d;
    d = a0.x - mA; va = fmaf(d, d, va); d = a0.y - mA; va = fmaf(d, d, va); d = a1.x - mA; va = fmaf(d, d, va); d = a1.y - mA; va = fmaf(d, d, va);
    d = b0.x - mB; vb = fmaf(d, d, vb); d = b0.y - mB; vb = fmaf(d, d, vb); d = b1.x - mB; vb = fmaf(d, d, vb); d = b1.y - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = lds64f(smem_u32(sG) + 4u * k0), c0 = lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = lds64f(smem_u32(sB) + 4u * k0 + 32u);
    const float2 a0 = lds64f(addr(rowA, ks, 0)), a1 = lds64f(addr(rowA, ks, 1)), b0 = lds64f(addr(rowB, ks, 0)), b1 = lds64f(addr(rowB, ks, 1));
    fa[ks][0] = pack_h2(fmaf((a0.x - mA) * rA, g0.x, c0.x), fmaf((a0.y - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((b0.x - mB) * rB, g0.x, c0.x), fmaf((b0.y - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((a1.x - mA) * rA, g1.x, c1.x), fmaf((a1.y - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((b1.x - mB) * rB, g1.x, c1.x), fmaf((b1.y - mB) * rB, g1.y, c1.y));
  }
}
#endif

template <bool HAS_MASK, bool ZF32>
__global__ void __launch_bounds__(NTHR, 1) triIn90K(const __grid_constant__ Params p) {
#if LF_TRI90
  using TL = Tile<ZF32>;
  constexpr int SMEM_A = TL::BYTES, NKCA = TL::NKCA, CHUNK_CH = TL::CH;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sA = smem;
  uint8_t* sW = smem + SMEM_A;
  uint8_t* sStage = sW + SMEM_W;
  float* sG = reinterpret_cast<float*>(sStage + SMEM_STAGE);
  float* sBt = sG + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sG) + SMEM_GB);
  uint64_t *aFull = bars, *aEmpty = bars + 1, *wFull = bars + 2, *wEmpty = bars + 2 + NSLOT, *go = bars + 2 + 2 * NSLOT;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) { sG[i] = p.gamma[i]; sBt[i] = p.beta[i]; }
  if (tid == 0) {
    mbar_init(aFull, 1); mbar_init(aEmpty, 4 * NCWG);
    for (int s = 0; s < NSLOT; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    mbar_init(go, 1);
    fence_barrier_init();
    prefetch_map(&p.tm_z); prefetch_map(&p.tm_w); prefetch_map(&p.tm_ab); prefetch_map(&p.tm_t2);
  }
  __syncthreads();

  if (wg == 0) {                          // ---- the producer: the pair tile, then the weight ring (the same 40 slot loads every tile, L2-resident)
    setmaxnreg_dec<PROD_REGS>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        const int tile = (int)blockIdx.x + it * (int)gridDim.x;
        if (it > 0) mbar_wait(aEmpty, (it - 1) & 1);
        const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
        mbar_expect(aFull, SMEM_A);
#pragma unroll
        for (int kc = 0; kc < NKCA; ++kc) tma_load_3d(sA + kc * CHUNK_BYTES, &p.tm_z, aFull, kc * CHUNK_CH, j0, i0);
      }
    } else if (warp == 1 && lane == 0) {
      const uint32_t perTile = NBLK * SPB, total = (uint32_t)nIter * perTile;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % NSLOT; const uint32_t u = w / NSLOT;
        if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
        mbar_expect(wFull + s, SLOT_BYTES);
        const int hb = w % perTile, b = hb / SPB, h = hb % SPB;
#pragma unroll
        for (int kk = 0; kk < SKCH; ++kk) tma_load_3d(sW + s * SLOT_BYTES + kk * 8192, &p.tm_w, wFull + s, (h * SKCH + kk) * 64, 64 * b, 0);
      }
    }
    __syncwarp();
    return;
  }

  // ---- the consumers: warpgroup cw takes the tile's pair row i0 + cw, tokens j0 .. j0 + 63
  setmaxnreg_inc<CONS_REGS>();
  const int cw = wg - 1, wiw = warp & 3;
  const uint32_t sA_u = smem_u32(sA), sW_u = smem_u32(sW), stage_u = smem_u32(sStage) + (uint32_t)(cw * STAGE_WG);
  const int rho0 = 64 * cw + 16 * wiw, rowA = rho0 + (lane >> 2), rowB = rowA + 8;
  // the a/b staging buffer is [32 channels][64 tokens] bf16 (128-byte rows, swizzled): the accumulators' (token, channel) pairs go in
  // transposed by stmatrix.trans - this lane addresses row r8 of 8x8 matrix mi, i.e. channel 8 (mi / 2) + r8 (+16 for the second
  // store), tokens of granule 2 wiw + mi % 2
  const int idx = lane >> 3, rr = lane & 7, chRow = 8 * (idx >> 1) + rr, tokGran = 2 * wiw + (idx & 1);
  const uint32_t sts0 = swz128((uint32_t)chRow, (uint32_t)tokGran * 16), sts1 = swz128((uint32_t)chRow + 16, (uint32_t)tokGran * 16);
  // t2 staging, plain stmatrix ([64 tok][64 ch] f16 rows of 128 B): matrix idx = (row half idx & 1, column granule pair idx >> 1)
  const int tRow = 16 * wiw + 8 * (idx & 1) + rr;
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  uint32_t w = 0;
  if (cw == 1 && nIter > 0) mbar_wait(go, 0);   // warpgroup 1 starts a block behind: the two warpgroups' MMA bursts and epilogues interleave
  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const int i0 = (tile / p.tiles_j) * BI, j0 = (tile % p.tiles_j) * BJ;
    const int iA = i0 + rowA / BJ, jA = j0 + rowA % BJ, iB = i0 + rowB / BJ, jB = j0 + rowB % BJ;
    const bool vA = iA < p.n && jA < p.n, vB = iB < p.n && jB < p.n;
    float mA = vA ? 1.f : 0.f, mB = vB ? 1.f : 0.f;
    if (HAS_MASK) {
      if (vA) mA = __ldg(p.mask + (size_t)iA * p.n + jA);
      if (vB) mB = __ldg(p.mask + (size_t)iB * p.n + jB);
    }
    const int iw = i0 + cw, jw = j0;
    mbar_wait(aFull, t & 1);
    uint32_t fa[KS][4];
    if constexpr (ZF32) ln_rows32(fa, sA_u, rowA, rowB, sG, sBt, lane, p.eps);
    else ln_frag(fa, sA_u, rho0, sG, sBt, lane, p.eps);
    fence_proxy_async();                  // the generic-proxy reads above before the producer's TMA refill of the tile
    __syncwarp();
    if (lane == 0) mbar_arrive(aEmpty);
    float acc[32];
#pragma unroll 1
    for (int b = 0; b < NBLK; ++b, w += SPB) {
      // the block's two slots, each waited for right before its k-steps; then retired and both released before the epilogue
      {
        const int s0 = w % NSLOT; mbar_wait(wFull + s0, (w / NSLOT) & 1);
        const uint32_t w0 = sW_u + s0 * SLOT_BYTES;
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.f;
        fence_regs(acc);
        wgmma_fence();                    // k-steps 0-7 from the block's first slot: k-chunk ks / 4 (8 KB apart), 32 bytes a k-step inside it
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) wgmma_rs_n64d(acc, fa[ks], smem_desc(w0 + (ks >> 2) * 8192 + (ks & 3) * 32), 1);
        wgmma_commit();
        const int s1 = (w + 1) % NSLOT; mbar_wait(wFull + s1, ((w + 1) / NSLOT) & 1);
        const uint32_t w1 = sW_u + s1 * SLOT_BYTES;
        wgmma_fence();                    // ...and 8-15 from its second
#pragma unroll
        for (int ks = 8; ks < 16; ++ks) wgmma_rs_n64d(acc, fa[ks], smem_desc(w1 + ((ks - 8) >> 2) * 8192 + (ks & 3) * 32), 1);
        wgmma_commit();
      }
      wgmma_wait0();
      __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + w % NSLOT);
      __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + (w + 1) % NSLOT);
      fence_regs(acc);
      if (cw == 0 && t == 0 && b == 0 && elect) mbar_arrive(go);
      const uint32_t sbuf = stage_u + (uint32_t)((b & 1) * 8192);
      uint8_t* sbufp = sStage + cw * STAGE_WG + (b & 1) * 8192;
      if (b < NAB) {                      // plane channels 32 b .. 32 b + 31: columns 0-31 the gates, 32-63 the projections
        uint32_t pk[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float a0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 0]), acc[4 * (q + 4) + 0]), mA), a1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 1]), acc[4 * (q + 4) + 1]), mA);
          float b0 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 2]), acc[4 * (q + 4) + 2]), mB), b1 = __fmul_rn(__fmul_rn(sigm(acc[4 * q + 3]), acc[4 * (q + 4) + 3]), mB);
          if (!vA) { a0 = 0.f; a1 = 0.f; }
          if (!vB) { b0 = 0.f; b1 = 0.f; }
          pk[q][0] = pack_bf16(a0, a1); pk[q][1] = pack_bf16(b0, b1);
        }
        stsm_x4_t(sbuf + sts0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
        stsm_x4_t(sbuf + sts1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        fence_proxy_async();
        if (elect) tma_wait_read0();      // the store two blocks back has read this buffer (waited a block ago: normally done)
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_ab, sbufp, jw, iw, 32 * b); tma_commit(); }
      } else {                            // t2 channels 64 g .. 64 g + 63, raw (the output kernel takes their sigmoid)
        const int g = b - NAB;
        uint32_t hA[8], hB[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) { hA[c] = pack_h2(acc[4 * c + 0], acc[4 * c + 1]); hB[c] = pack_h2(acc[4 * c + 2], acc[4 * c + 3]); }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {  // matrices: (rows 0-7, granule 2 c2), (rows 8-15, 2 c2), (rows 0-7, 2 c2 + 1), (rows 8-15, 2 c2 + 1)
          const uint32_t gran = (uint32_t)(2 * c2 + (idx >> 1));
          stsm_x4(sbuf + (uint32_t)tRow * 128 + ((gran ^ (uint32_t)(tRow & 7)) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
        }
        fence_proxy_async();
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(&p.tm_t2, sbufp, 64 * g, jw, iw); tma_commit(); }
      }
    }
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();          // built without sm_90a (build.sh compiles an H100 as sm_90a): never launched there
#endif
}

// the weights packed for the kernel: [NBLK * 64 (n)][CZ (k)] f16, k contiguous. Block b < 16: rows 0-31 plane channels 32 b .. +31's gates,
// rows 32-63 their projections (plane channel ch < CZ is a's ch, else b's ch - CZ; Wpg's columns are the projection then the gate, a and b
// interleaved: column 2 c + {0 a, 1 b}). Block 16 + g: the gating linear's (Wg) output channels 64 g .. +63.
__global__ void packK(const half* __restrict__ Wpg, const half* __restrict__ Wg, half* __restrict__ out) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (size_t)NBLK * 64 * CZ) return;
  const int k = (int)(e % CZ), n = (int)(e / CZ);
  half v;
  if (n < NAB * 64) {
    const int b = n / 64, r = n % 64, ch = 32 * b + (r & 31), ab = ch >= CZ, c = ch & (CZ - 1);
    const int col = 2 * c + ab + (r < 32 ? 2 * CZ : 0);
    v = Wpg[(size_t)k * 4 * CZ + col];
  } else {
    v = Wg[(size_t)k * CZ + (n - NAB * 64)];
  }
  out[e] = v;
}

// ---------------------------------------------------------------- host
// From 256 tokens on a compute capability 9.0 card (an H100, H200, GH200); the pair bf16 (PAIR16: the fused trunk's, ef2Pair16) or f32
inline bool use(int L) {
  static const bool hopper = ccOf() == 90;
  return hopper && L >= 256;
}
// ab: a's CZ planes then b's (each np * np, channel-major bf16); t2: [np * np][CZ] f16. Every plane row is written, the pad with zeros.
inline void triIn(const float* pair, const float* mask, const std::string& Tn, __nv_bfloat16* ab, half* t2, int n, int np) {
  static std::map<std::string, half*> packed;
  static const bool hook = (FORGET_HOOKS.push_back([] { packed.clear(); }), true);
  (void)hook;
  half*& wp = packed[Tn];
  if (!wp) {
    std::string pg = concatColumns("f/" + Tn + "projectionGate~", CZ, {{"f/" + Tn + "projection", 2 * CZ, false},
                                                                      {"f/" + Tn + "gate", 2 * CZ, false}});
    wp = wpool<half>((size_t)NBLK * 64 * CZ);
    const size_t e = (size_t)NBLK * 64 * CZ;
    packK<<<(unsigned)((e + 255) / 256), 256, 0, STREAM>>>(Wh(pg), Fh(Tn + "gatingLinear"), wp);
  }
  using tc5a::map3;
  const uint64_t N = (uint64_t)n, NP = (uint64_t)np;
  Params p;
  const bool z16 = PAIR16;
  const uint64_t es = z16 ? 2 : 4;
  p.tm_z = map3(z16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, pair, {(uint64_t)CZ, N, N}, {(uint64_t)CZ * es, N * CZ * es},
                {(uint32_t)(128 / es), BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)NBLK * 64, 1}, {(uint64_t)CZ * 2, (uint64_t)NBLK * 64 * CZ * 2},
                {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_ab = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {NP, NP, (uint64_t)2 * CZ}, {NP * 2, NP * NP * 2}, {64, 1, 32}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_t2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, {(uint64_t)CZ, NP, NP}, {(uint64_t)CZ * 2, NP * CZ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mask = mask; p.gamma = F(Tn + "leftNormInputScale"); p.beta = F(Tn + "leftNormInputOffset");
  p.n = n; p.np = np; p.tiles_j = (np + BJ - 1) / BJ; p.num_tiles = (np + BI - 1) / BI * p.tiles_j; p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  const unsigned grid = (unsigned)std::min(p.num_tiles, sms);
  auto launch = [&](auto kernel, int smem) {
    static std::set<const void*> attrs;
    if (attrs.insert((const void*)kernel).second) smemAttrNamed(kernel, (size_t)smem, "tri90::triIn90K");
    kernel<<<grid, NTHR, smem, STREAM>>>(p);
  };
  if (z16) { if (mask) launch(triIn90K<true, false>, smemOf<false>()); else launch(triIn90K<false, false>, smemOf<false>()); }
  else { if (mask) launch(triIn90K<true, true>, smemOf<true>()); else launch(triIn90K<false, true>, smemOf<true>()); }
}
}  // namespace tri90
