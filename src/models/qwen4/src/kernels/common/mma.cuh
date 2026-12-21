// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner (sm_89 / sm_120a).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwunner::kernels {

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
  return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

template <typename T>
__device__ __forceinline__ T load_vec(const void* ptr) {
  return *reinterpret_cast<const T*>(ptr);
}

template <typename T>
__device__ __forceinline__ void store_vec(void* ptr, const T& val) {
  *reinterpret_cast<T*>(ptr) = val;
}

enum class CpCache : std::uint8_t { ca = 0, cg = 1 };

template <int Bytes, CpCache C = CpCache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned dst = smem_addr(smem_dst);
  if constexpr (Bytes == 16) {
    if constexpr (C == CpCache::cg) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
    } else {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
    }
  } else if constexpr (Bytes == 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" : : "r"(dst), "l"(gmem_src));
  } else if constexpr (Bytes == 4) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" : : "r"(dst), "l"(gmem_src));
  }
#else
  if constexpr (Bytes == 16) {
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
  } else if constexpr (Bytes == 8) {
    *reinterpret_cast<uint2*>(smem_dst) = *reinterpret_cast<const uint2*>(gmem_src);
  } else if constexpr (Bytes == 4) {
    *reinterpret_cast<std::uint32_t*>(smem_dst) = *reinterpret_cast<const std::uint32_t*>(gmem_src);
  }
#endif
}

template <CpCache C = CpCache::cg>
__device__ __forceinline__ void cp_async16_z(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned dst = smem_addr(smem_dst);
  if constexpr (C == CpCache::cg) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes));
  } else {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(dst), "l"(gmem_src), "r"(src_bytes));
  }
#else
  auto* d = static_cast<std::uint8_t*>(smem_dst);
  const auto* s = static_cast<const std::uint8_t*>(gmem_src);
  for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : 0;
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n");
#endif
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  r0 = r1 = 0;
  (void)addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0;
  (void)addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
#else
  r0 = r1 = 0;
  (void)addr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0;
  (void)addr;
#endif
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_f16_f16acc(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1,
                                               unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
               "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
               : "=r"(d0), "=r"(d1)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0u));
#else
  d0 = d1 = 0u;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_f16_f16acc(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1,
                                               unsigned a2, unsigned a3, unsigned b0, unsigned b1,
                                               unsigned c0, unsigned c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
               "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
               : "=r"(d0), "=r"(d1)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
#else
  d0 = d1 = 0u;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)c0; (void)c1;
  __trap();
#endif
}

__device__ __forceinline__ unsigned pack_f16x2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float2 half2_bits_to_float2(unsigned bits) {
  const __half2 h = *reinterpret_cast<const __half2*>(&bits);
  return __half22float2(h);
}

__device__ __forceinline__ unsigned fp8x2_e4m3_to_half2_bits(std::uint16_t packed) {
  __nv_fp8x2_e4m3 fp8;
  fp8.__x = packed;
  const __half2 h = static_cast<__half2>(fp8);
  return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  constexpr unsigned short kScaleBlockId = 0;
  constexpr unsigned short kScaleThreadId = 0;
  asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
               "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
               "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
               : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                 "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleBlockId),
                 "h"(kScaleThreadId));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
  __trap();
#endif
}

// Fast FP8 E4M3x2 -> packed BF16x2 bits (hardware cvt.rn.f16x2.e4m3x2 on sm_89+ / sm_120a).
__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  __nv_fp8x2_e4m3 fp8;
  fp8.__x = static_cast<std::uint16_t>(packed);
  const __half2 h = static_cast<__half2>(fp8);
  const __nv_bfloat162 b = __halves2bfloat162(__nv_bfloat16(__low2half(h)),
                                             __nv_bfloat16(__high2half(h)));
  return *reinterpret_cast<const unsigned*>(&b);
#else
  __nv_fp8x2_e4m3 fp8;
  fp8.__x = static_cast<std::uint16_t>(packed);
  const float2 f = static_cast<float2>(fp8);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const unsigned*>(&b);
#endif
}

__device__ __forceinline__ void cp_async16_cg_policy(void* smem_dst, const void* gmem_src,
                                                     std::uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const unsigned dst = smem_addr(smem_dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               :
               : "r"(dst), "l"(gmem_src), "l"(policy));
#else
  (void)policy;
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ __nv_bfloat162 ld_bf162_cg(const __nv_bfloat16* p) {
  unsigned int v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return *reinterpret_cast<const __nv_bfloat162*>(&v);
}

__device__ __forceinline__ float4 ld_f4_cg_256B(const float* p) {
  float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.cg.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
#else
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
#endif
  return v;
}

__device__ __forceinline__ void warp_sum2(float& a, float& b) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, off);
    b += __shfl_xor_sync(0xffffffffu, b, off);
  }
}

__device__ __forceinline__ void warp_sum4(float& a, float& b, float& c, float& d) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_xor_sync(0xffffffffu, a, off);
    b += __shfl_xor_sync(0xffffffffu, b, off);
    c += __shfl_xor_sync(0xffffffffu, c, off);
    d += __shfl_xor_sync(0xffffffffu, d, off);
  }
}

}  // namespace qwunner::kernels
