#include "cache/kv_arena.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <mutex>

namespace lechaton {

namespace {

struct VmmDriverApi {
  using FnDevAttr = CUresult (*)(int*, CUdevice_attribute, CUdevice);
  using FnGran = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
  using FnReserve = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
  using FnFreeVa = CUresult (*)(CUdeviceptr, size_t);
  using FnCreate = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
  using FnMap = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
  using FnUnmap = CUresult (*)(CUdeviceptr, size_t);
  using FnAccess = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
  using FnRelease = CUresult (*)(CUmemGenericAllocationHandle);

  FnDevAttr dev_attr = nullptr;
  FnGran gran = nullptr;
  FnReserve reserve = nullptr;
  FnFreeVa free_va = nullptr;
  FnCreate create = nullptr;
  FnMap map = nullptr;
  FnUnmap unmap = nullptr;
  FnAccess access = nullptr;
  FnRelease release = nullptr;
  bool ready = false;

  static const VmmDriverApi& get() {
    static VmmDriverApi api;
    static std::once_flag once;
    std::call_once(once, []() {
      void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
      if (!lib) return;
      api.dev_attr = reinterpret_cast<FnDevAttr>(::dlsym(lib, "cuDeviceGetAttribute"));
      api.gran = reinterpret_cast<FnGran>(::dlsym(lib, "cuMemGetAllocationGranularity"));
      api.reserve = reinterpret_cast<FnReserve>(::dlsym(lib, "cuMemAddressReserve"));
      api.free_va = reinterpret_cast<FnFreeVa>(::dlsym(lib, "cuMemAddressFree"));
      api.create = reinterpret_cast<FnCreate>(::dlsym(lib, "cuMemCreate"));
      api.map = reinterpret_cast<FnMap>(::dlsym(lib, "cuMemMap"));
      api.unmap = reinterpret_cast<FnUnmap>(::dlsym(lib, "cuMemUnmap"));
      api.access = reinterpret_cast<FnAccess>(::dlsym(lib, "cuMemSetAccess"));
      api.release = reinterpret_cast<FnRelease>(::dlsym(lib, "cuMemRelease"));
      api.ready = api.dev_attr && api.gran && api.reserve && api.free_va && api.create &&
                  api.map && api.unmap && api.access && api.release;
    });
    return api;
  }
};

}  // namespace

std::size_t query_cuda_vmm_granularity(int device_id) {
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return 0;

  // Ensure CUDA primary context is initialized on the device before calling driver VMM APIs.
  int prev_dev = 0;
  cudaGetDevice(&prev_dev);
  if (cudaSetDevice(device_id) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  cudaFree(0);
  if (prev_dev != device_id) {
    cudaSetDevice(prev_dev);
  }

  int vmm_supported = 0;
  if (api.dev_attr(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                   static_cast<CUdevice>(device_id)) != CUDA_SUCCESS ||
      vmm_supported == 0) {
    return 0;
  }
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_id;
  std::size_t g = 0;
  if (api.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
    return 0;
  }
  return g;
}

KvArena::~KvArena() { release_all(); }

bool KvArena::init(int device_id, std::size_t max_tokens) {
  release_all();
  dev_ = device_id;
  max_tokens_ = max_tokens;
  gran_ = query_cuda_vmm_granularity(device_id);
  return gran_ != 0;
}

void* KvArena::add(std::size_t bytes_per_token) {
  if (gran_ == 0 || max_tokens_ == 0 || bytes_per_token == 0) return nullptr;
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return nullptr;

  Region r;
  r.bytes_per_token = bytes_per_token;
  r.reserved = round_up(max_tokens_ * bytes_per_token);
  CUdeviceptr va = 0;
  if (api.reserve(&va, r.reserved, gran_, 0, 0) != CUDA_SUCCESS) {
    return nullptr;
  }
  r.va = static_cast<std::uint64_t>(va);
  regions_.push_back(std::move(r));
  return reinterpret_cast<void*>(va);
}

bool KvArena::ensure(std::size_t tokens) {
  if (gran_ == 0) return false;
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return false;

  for (auto& r : regions_) {
    const std::size_t need = round_up(tokens * r.bytes_per_token);
    if (need <= r.mapped) continue;
    // Grow by one granule (2 MiB) initially to stay lightweight on short context,
    // then 4 MiB steps once mapped to keep driver calls low at long context.
    const std::size_t step = (r.mapped == 0) ? gran_ : std::max<std::size_t>(gran_, 4ULL << 20);
    std::size_t target = std::min(r.reserved, std::max<std::size_t>(need, r.mapped + step));
    target = round_up(target);
    if (target <= r.mapped) continue;
    const std::size_t add_bytes = target - r.mapped;

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_;
    CUmemGenericAllocationHandle h = 0;
    if (api.create(&h, add_bytes, &prop, 0) != CUDA_SUCCESS) return false;
    const CUdeviceptr map_va = static_cast<CUdeviceptr>(r.va + r.mapped);
    if (api.map(map_va, add_bytes, 0, h, 0) != CUDA_SUCCESS) {
      api.release(h);
      return false;
    }
    CUmemAccessDesc d{};
    d.location = prop.location;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (api.access(map_va, add_bytes, &d, 1) != CUDA_SUCCESS) {
      api.unmap(map_va, add_bytes);
      api.release(h);
      return false;
    }
    r.chunks.push_back(Chunk{static_cast<std::uint64_t>(h), r.mapped, add_bytes});
    r.mapped = target;
  }
  return true;
}

std::size_t KvArena::shrink(std::size_t tokens) {
  if (gran_ == 0) return 0;
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return 0;

  std::size_t freed = 0;
  for (auto& r : regions_) {
    const std::size_t keep = round_up(tokens * r.bytes_per_token);
    while (!r.chunks.empty() && r.chunks.back().off >= keep) {
      const Chunk c = r.chunks.back();
      r.chunks.pop_back();
      api.unmap(static_cast<CUdeviceptr>(r.va + c.off), c.size);
      api.release(static_cast<CUmemGenericAllocationHandle>(c.handle));
      r.mapped = c.off;
      freed += c.size;
    }
  }
  return freed;
}

void KvArena::release_all() {
  if (regions_.empty()) {
    gran_ = 0;
    max_tokens_ = 0;
    return;
  }
  const auto& api = VmmDriverApi::get();
  if (api.ready) {
    for (auto& r : regions_) {
      while (!r.chunks.empty()) {
        const Chunk c = r.chunks.back();
        r.chunks.pop_back();
        api.unmap(static_cast<CUdeviceptr>(r.va + c.off), c.size);
        api.release(static_cast<CUmemGenericAllocationHandle>(c.handle));
      }
      if (r.va != 0) {
        api.free_va(static_cast<CUdeviceptr>(r.va), r.reserved);
      }
    }
  }
  regions_.clear();
  gran_ = 0;
  max_tokens_ = 0;
}

std::size_t KvArena::mapped_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& r : regions_) total += r.mapped;
  return total;
}

std::size_t KvArena::reserved_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& r : regions_) total += r.reserved;
  return total;
}

std::size_t KvArena::bytes_for(std::size_t tokens) const noexcept {
  std::size_t total = 0;
  for (const auto& r : regions_) total += round_up(tokens * r.bytes_per_token);
  return total;
}

VmmPoolArena::~VmmPoolArena() { release_all(); }

bool VmmPoolArena::init(int device_id, std::size_t max_bytes, std::size_t chunk_hint) {
  release_all();
  dev_ = device_id;
  gran_ = query_cuda_vmm_granularity(device_id);
  if (gran_ == 0 || max_bytes == 0) return false;

  const auto& api = VmmDriverApi::get();
  if (!api.ready) return false;

  chunk_ = round_up(std::max(gran_, chunk_hint));
  reserved_ = round_up(max_bytes);
  CUdeviceptr va = 0;
  if (api.reserve(&va, reserved_, gran_, 0, 0) != CUDA_SUCCESS) {
    va_ = 0;
    reserved_ = 0;
    gran_ = 0;
    return false;
  }
  va_ = static_cast<std::uint64_t>(va);
  if (grow_to(reserved_) < max_bytes) {
    release_all();
    return false;
  }
  return true;
}

std::size_t VmmPoolArena::trim_to(std::size_t keep_bytes) {
  if (va_ == 0 || gran_ == 0) return 0;
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return 0;
  const std::size_t keep = round_up(keep_bytes);
  std::size_t freed = 0;
  while (!chunks_.empty() && chunks_.back().off >= keep) {
    const Chunk c = chunks_.back();
    chunks_.pop_back();
    api.unmap(static_cast<CUdeviceptr>(va_ + c.off), c.size);
    api.release(static_cast<CUmemGenericAllocationHandle>(c.handle));
    mapped_ = c.off;
    freed += c.size;
  }
  return freed;
}

std::size_t VmmPoolArena::grow_to(std::size_t target_bytes) {
  if (va_ == 0 || gran_ == 0) return 0;
  const auto& api = VmmDriverApi::get();
  if (!api.ready) return 0;
  const std::size_t target = std::min(reserved_, round_up(target_bytes));
  while (mapped_ < target) {
    const std::size_t add_bytes = std::min(chunk_, target - mapped_);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev_;
    CUmemGenericAllocationHandle h = 0;
    if (api.create(&h, add_bytes, &prop, 0) != CUDA_SUCCESS) break;
    const CUdeviceptr map_va = static_cast<CUdeviceptr>(va_ + mapped_);
    if (api.map(map_va, add_bytes, 0, h, 0) != CUDA_SUCCESS) {
      api.release(h);
      break;
    }
    CUmemAccessDesc d{};
    d.location = prop.location;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (api.access(map_va, add_bytes, &d, 1) != CUDA_SUCCESS) {
      api.unmap(map_va, add_bytes);
      api.release(h);
      break;
    }
    chunks_.push_back(Chunk{static_cast<std::uint64_t>(h), mapped_, add_bytes});
    mapped_ += add_bytes;
  }
  return mapped_;
}

void VmmPoolArena::release_all() {
  if (va_ == 0) return;
  trim_to(0);
  const auto& api = VmmDriverApi::get();
  if (api.ready) {
    api.free_va(static_cast<CUdeviceptr>(va_), reserved_);
  }
  va_ = 0;
  reserved_ = 0;
  mapped_ = 0;
  gran_ = 0;
  chunk_ = 0;
}

}  // namespace lechaton
