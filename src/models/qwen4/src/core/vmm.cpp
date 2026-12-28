// Adapted from satellitedown/qwengine (Apache-2.0) for Qwunner.
#include "core/vmm.h"

#include "core/device.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwunner {
namespace {

constexpr std::size_t align_up_to(std::size_t v, std::size_t a) noexcept {
  return ((v + a - 1) / a) * a;
}

struct VmmApi {
  using FnDeviceGetAttr = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
  using FnGetGran = CUresult(CUDAAPI*)(std::size_t*, const CUmemAllocationProp*,
                                       CUmemAllocationGranularity_flags);
  using FnAddrReserve = CUresult(CUDAAPI*)(CUdeviceptr*, std::size_t, std::size_t, CUdeviceptr,
                                           unsigned long long);
  using FnAddrFree = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemCreate = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, std::size_t,
                                         const CUmemAllocationProp*, unsigned long long);
  using FnMemRelease = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
  using FnMemMap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, std::size_t,
                                      CUmemGenericAllocationHandle, unsigned long long);
  using FnMemUnmap = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t);
  using FnMemSetAccess = CUresult(CUDAAPI*)(CUdeviceptr, std::size_t, const CUmemAccessDesc*,
                                            std::size_t);
  using FnGetErrStr = CUresult(CUDAAPI*)(CUresult, const char**);

  FnDeviceGetAttr device_get_attr = nullptr;
  FnGetGran get_gran = nullptr;
  FnAddrReserve addr_reserve = nullptr;
  FnAddrFree addr_free = nullptr;
  FnMemCreate mem_create = nullptr;
  FnMemRelease mem_release = nullptr;
  FnMemMap mem_map = nullptr;
  FnMemUnmap mem_unmap = nullptr;
  FnMemSetAccess mem_set_access = nullptr;
  FnGetErrStr get_err_str = nullptr;
  bool loaded = false;

  template <typename Fn>
  static bool load_sym(const char* name, Fn& out) {
    void* ptr = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t err =
        cudaGetDriverEntryPointByVersion(name, &ptr, 12000, cudaEnableDefault, nullptr);
#else
    const cudaError_t err = cudaGetDriverEntryPoint(name, &ptr, cudaEnableDefault, nullptr);
#endif
    if (err != cudaSuccess || ptr == nullptr) return false;
    out = reinterpret_cast<Fn>(ptr);
    return true;
  }

  static const VmmApi& get() {
    static const VmmApi api = [] {
      VmmApi a;
      a.loaded = load_sym("cuDeviceGetAttribute", a.device_get_attr) &&
                 load_sym("cuMemGetAllocationGranularity", a.get_gran) &&
                 load_sym("cuMemAddressReserve", a.addr_reserve) &&
                 load_sym("cuMemAddressFree", a.addr_free) &&
                 load_sym("cuMemCreate", a.mem_create) &&
                 load_sym("cuMemRelease", a.mem_release) &&
                 load_sym("cuMemMap", a.mem_map) &&
                 load_sym("cuMemUnmap", a.mem_unmap) &&
                 load_sym("cuMemSetAccess", a.mem_set_access);
      (void)load_sym("cuGetErrorString", a.get_err_str);
      return a;
    }();
    return api;
  }

  std::string err_msg(CUresult r) const {
    const char* s = nullptr;
    if (get_err_str && get_err_str(r, &s) == CUDA_SUCCESS && s != nullptr) return s;
    return "CUresult(" + std::to_string(static_cast<int>(r)) + ")";
  }
};

void mark_byte_range(std::vector<std::uint8_t>& chunks, std::size_t gran, std::size_t begin,
                     std::size_t end) noexcept {
  if (end <= begin) return;
  const std::size_t c0 = begin / gran;
  const std::size_t c1 = (end + gran - 1) / gran;
  const std::size_t lim = std::min(c1, chunks.size());
  for (std::size_t c = c0; c < lim; ++c) chunks[c] = 1;
}

std::size_t plane_bytes_for_tokens(const VmmPositionPlane& p, std::int32_t tokens) noexcept {
  if (p.total_bytes == 0) return 0;
  if (p.tokens_per_unit <= 0) return p.total_bytes;
  if (tokens <= 0) return 0;
  const std::size_t units =
      (static_cast<std::size_t>(tokens) + static_cast<std::size_t>(p.tokens_per_unit) - 1) /
      static_cast<std::size_t>(p.tokens_per_unit);
  return std::min(p.total_bytes, units * p.bytes_per_unit);
}

}  // namespace

struct VmmDemandPool::Impl {
  struct Mapping {
    CUdeviceptr ptr = 0;
    std::size_t bytes = 0;
    CUmemGenericAllocationHandle handle = 0;
  };

  CUdeviceptr va_base = 0;
  std::size_t va_size = 0;
  std::size_t gran = 0;
  std::int32_t capacity_tokens = 0;
  std::int32_t mapped_tokens = 0;
  std::int32_t grow_step = kDefaultGrowStep;
  CUmemAllocationProp prop{};
  CUmemAccessDesc access{};
  std::vector<VmmPositionPlane> planes;
  std::vector<std::uint8_t> chunk_mapped;
  std::vector<Mapping> mappings;
  std::size_t mapped_bytes = 0;

  ~Impl() {
    const VmmApi& api = VmmApi::get();
    if (!api.loaded) return;
    for (const Mapping& m : mappings) {
      if (m.ptr) (void)api.mem_unmap(m.ptr, m.bytes);
      if (m.handle) (void)api.mem_release(m.handle);
    }
    if (va_base) (void)api.addr_free(va_base, va_size);
  }

  void commit_chunks(const std::vector<std::uint8_t>& want, bool zero_mapped, const char* label) {
    const VmmApi& api = VmmApi::get();
    std::vector<Mapping> added;
    std::vector<std::pair<std::size_t, std::size_t>> added_runs;
    try {
      const std::size_t n = chunk_mapped.size();
      std::size_t c = 0;
      while (c < n) {
        if (!want[c] || chunk_mapped[c]) {
          ++c;
          continue;
        }
        const std::size_t r0 = c;
        while (c < n && want[c] && !chunk_mapped[c]) ++c;
        const std::size_t run_bytes = (c - r0) * gran;
        const CUdeviceptr ptr = va_base + r0 * gran;
        CUmemGenericAllocationHandle handle = 0;
        CUresult cr = api.mem_create(&handle, run_bytes, &prop, 0);
        if (cr != CUDA_SUCCESS) {
          throw std::runtime_error(std::string(label) + ": cuMemCreate(" +
                                   std::to_string(run_bytes) + " B) failed: " + api.err_msg(cr));
        }
        cr = api.mem_map(ptr, run_bytes, 0, handle, 0);
        if (cr != CUDA_SUCCESS) {
          (void)api.mem_release(handle);
          throw std::runtime_error(std::string(label) + ": cuMemMap failed: " + api.err_msg(cr));
        }
        added.push_back({ptr, run_bytes, handle});
        added_runs.push_back({r0, c});
        cr = api.mem_set_access(ptr, run_bytes, &access, 1);
        if (cr != CUDA_SUCCESS) {
          throw std::runtime_error(std::string(label) + ": cuMemSetAccess failed: " +
                                   api.err_msg(cr));
        }
        if (zero_mapped) {
          CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(ptr), 0, run_bytes, cudaStreamPerThread));
        }
      }
      if (zero_mapped && !added.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
      }
    } catch (...) {
      for (const Mapping& m : added) {
        (void)api.mem_unmap(m.ptr, m.bytes);
        (void)api.mem_release(m.handle);
      }
      throw;
    }
    for (const Mapping& m : added) {
      mappings.push_back(m);
      mapped_bytes += m.bytes;
    }
    for (const auto& [r0, r1] : added_runs) {
      for (std::size_t c = r0; c < r1; ++c) chunk_mapped[c] = 1;
    }
  }
};

VmmDemandPool::VmmDemandPool(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VmmDemandPool::~VmmDemandPool() = default;

std::unique_ptr<VmmDemandPool> VmmDemandPool::try_create(
    std::size_t total_bytes, std::int32_t capacity_tokens,
    std::vector<VmmPositionPlane> planes, std::int32_t init_tokens, std::int32_t grow_step,
    int device) {
  if (total_bytes == 0 || capacity_tokens <= 0) return nullptr;
  const VmmApi& api = VmmApi::get();
  if (!api.loaded) return nullptr;
  int dev = device;
  if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) return nullptr;
  // Ensure primary CUDA context is initialized before querying driver attributes.
  if (cudaFree(nullptr) != cudaSuccess) return nullptr;
  int supported = 0;
  if (api.device_get_attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                          dev) != CUDA_SUCCESS ||
      !supported) {
    return nullptr;
  }

  auto impl = std::make_unique<Impl>();
  impl->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  impl->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  impl->prop.location.id = dev;
  if (api.get_gran(&impl->gran, &impl->prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
      impl->gran == 0) {
    return nullptr;
  }
  impl->access.location = impl->prop.location;
  impl->access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  impl->va_size = align_up_to(total_bytes, impl->gran);
  if (api.addr_reserve(&impl->va_base, impl->va_size, impl->gran, 0, 0) != CUDA_SUCCESS ||
      impl->va_base == 0) {
    return nullptr;
  }

  impl->capacity_tokens = capacity_tokens;
  impl->grow_step = std::max<std::int32_t>(256, grow_step);
  impl->planes = std::move(planes);

  const std::size_t num_chunks = impl->va_size / impl->gran;
  impl->chunk_mapped.assign(num_chunks, 0);
  std::vector<std::uint8_t> want(num_chunks, 0);

  const std::int32_t init_tok = std::clamp<std::int32_t>(init_tokens, 1, capacity_tokens);
  for (const VmmPositionPlane& p : impl->planes) {
    const std::size_t nb = plane_bytes_for_tokens(p, init_tok);
    if (nb > 0) mark_byte_range(want, impl->gran, p.offset, p.offset + nb);
  }
  impl->commit_chunks(want, /*zero_mapped=*/true, "VmmDemandPool init");
  impl->mapped_tokens = init_tok;
  return std::unique_ptr<VmmDemandPool>(new VmmDemandPool(std::move(impl)));
}

void VmmDemandPool::ensure_tokens(std::int32_t needed_tokens) {
  if (!impl_ || needed_tokens <= impl_->mapped_tokens) return;
  if (needed_tokens > impl_->capacity_tokens) {
    throw std::length_error("VmmDemandPool::ensure_tokens: requested " +
                            std::to_string(needed_tokens) + " exceeds capacity " +
                            std::to_string(impl_->capacity_tokens));
  }
  const std::int32_t step = impl_->grow_step;
  const std::int32_t target =
      std::min(impl_->capacity_tokens, ((needed_tokens + step - 1) / step) * step);
  std::vector<std::uint8_t> want(impl_->chunk_mapped.size(), 0);
  bool any_new = false;
  for (const VmmPositionPlane& p : impl_->planes) {
    const std::size_t nb = plane_bytes_for_tokens(p, target);
    if (nb == 0) continue;
    const std::size_t c0 = p.offset / impl_->gran;
    const std::size_t c1 =
        std::min((p.offset + nb + impl_->gran - 1) / impl_->gran, impl_->chunk_mapped.size());
    for (std::size_t c = c0; c < c1; ++c) {
      if (!impl_->chunk_mapped[c]) {
        want[c] = 1;
        any_new = true;
      }
    }
  }
  if (any_new) {
    impl_->commit_chunks(want, /*zero_mapped=*/true, "VmmDemandPool grow");
  }
  impl_->mapped_tokens = target;
}

void* VmmDemandPool::base() const noexcept {
  return impl_ ? reinterpret_cast<void*>(impl_->va_base) : nullptr;
}
std::size_t VmmDemandPool::reserved_bytes() const noexcept { return impl_ ? impl_->va_size : 0; }
std::size_t VmmDemandPool::mapped_bytes() const noexcept { return impl_ ? impl_->mapped_bytes : 0; }
std::size_t VmmDemandPool::granularity() const noexcept { return impl_ ? impl_->gran : 0; }
std::int32_t VmmDemandPool::capacity_tokens() const noexcept {
  return impl_ ? impl_->capacity_tokens : 0;
}
std::int32_t VmmDemandPool::mapped_tokens() const noexcept {
  return impl_ ? impl_->mapped_tokens : 0;
}

}  // namespace qwunner
