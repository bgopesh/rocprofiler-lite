// light rocprofiler-sdk ENGINE — Step 9a: device-memory inventory + snapshot /
// restore for kernel replay.
//
// Running a kernel twice is only meaningful if the second run sees the inputs the
// first run saw. A kernel such as `c[i] += a[i]` changes its own input, so before
// the first pass we copy the device memory it could touch to the host, and before
// every later pass we copy it back. This file is the light analog of the real
// SDK's kernel_replay/memory_tracker.cpp (what to save) and
// kernel_replay/memory_snapshot.cpp (how to save it).
//
// WHAT IS TRACKED: allocations made through hsa_amd_memory_pool_allocate from a
// coarse-grained pool in the GLOBAL segment. That is where hipMalloc memory
// comes from. Excluded on purpose, as in the real SDK:
//   - kernarg pools and allocations carrying the executable flag: HIP keeps live
//     kernel arguments there, and this engine keeps its aqlprofile buffers there,
//     so restoring them would clobber state that is not application data;
//   - fine-grained (host-visible) pools: the host can write them at any time, so a
//     snapshot of them is not a stable input.
//
// Deliberate simplifications vs. the real SDK (all fine for a single-GPU demo):
//   - one inventory for the whole process, not one per agent;
//   - only hsa_amd_memory_pool_allocate is tracked (real: also hsa_memory_allocate
//     and module-scope __device__ variables found through the code object);
//   - the inventory mutex is held for the whole snapshot / restore copy, which
//     blocks concurrent allocation instead of retiring entries around a free;
//   - plain host vectors hold the saved bytes, with no size cap.

#include "kernel_replay.hpp"

#include "context.hpp"

#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/fwd.h>

// Same AMD_INTERNAL_BUILD dance as hsa_trace.cpp / kernel_dispatch.cpp.
#ifndef AMD_INTERNAL_BUILD
#    define AMD_INTERNAL_BUILD 1
#    define LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD 1
#endif
#include <hsa/hsa_api_trace.h>
#ifdef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#    undef AMD_INTERNAL_BUILD
#    undef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>

namespace light_engine
{
namespace
{
decltype(AmdExtTable::hsa_amd_memory_pool_allocate_fn) saved_pool_allocate = nullptr;
decltype(AmdExtTable::hsa_amd_memory_pool_free_fn)     saved_pool_free     = nullptr;
decltype(AmdExtTable::hsa_amd_memory_pool_get_info_fn) saved_pool_get_info = nullptr;
decltype(CoreApiTable::hsa_memory_copy_fn)             saved_memory_copy   = nullptr;

// HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG is absent from older HSA headers.
constexpr uint32_t k_pool_executable_flag = (1u << 2);

// The three objects below are heap-allocated and never freed, on purpose. HIP
// releases its device memory from its own library destructor, which runs AFTER
// this library's static destructors, and those frees still come through
// pool_free_wrapper. A function-local static map would already be destroyed by
// then. (The real SDK keeps its statics and gates the wrappers on its finalize
// status instead.)
std::mutex&
inventory_mutex()
{
    static auto* _mutex = new std::mutex{};
    return *_mutex;
}

// device pointer -> allocation size and lifetime. Ordered so snapshots walk memory in address
// order, which makes the log and any diff of two snapshots easy to read.
struct allocation_t
{
    size_t size;
    uint64_t generation;
};

std::map<void*, allocation_t>&
inventory()
{
    static auto* _inventory = new std::map<void*, allocation_t>{};
    return *_inventory;
}

// Is this pool one whose allocations a kernel can write and the host cannot?
// The answer never changes for a pool, so cache it by pool handle. Caller holds
// the inventory mutex.
bool
pool_is_trackable(hsa_amd_memory_pool_t pool)
{
    static auto* _cache_ptr = new std::unordered_map<uint64_t, bool>{};
    auto&        _cache     = *_cache_ptr;
    if(auto itr = _cache.find(pool.handle); itr != _cache.end()) return itr->second;

    auto trackable = false;
    if(saved_pool_get_info != nullptr)
    {
        auto segment = hsa_amd_segment_t{};
        auto flags   = uint32_t{0};
        if(saved_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) ==
               HSA_STATUS_SUCCESS &&
           segment == HSA_AMD_SEGMENT_GLOBAL &&
           saved_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) ==
               HSA_STATUS_SUCCESS)
        {
            trackable = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) != 0 &&
                        (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) == 0;
        }
    }
    _cache.emplace(pool.handle, trackable);
    return trackable;
}

hsa_status_t
pool_allocate_wrapper(hsa_amd_memory_pool_t pool, size_t size, uint32_t flags, void** ptr)
{
    auto st = saved_pool_allocate(pool, size, flags, ptr);
    if(st != HSA_STATUS_SUCCESS || ptr == nullptr || *ptr == nullptr) return st;
    if((flags & k_pool_executable_flag) != 0) return st;

    auto lk = std::lock_guard<std::mutex>{inventory_mutex()};
    static uint64_t generation = 0;
    if(pool_is_trackable(pool)) inventory()[*ptr] = allocation_t{size, ++generation};
    return st;
}

hsa_status_t
pool_free_wrapper(void* ptr)
{
    // Retire the entry BEFORE the memory is released: a snapshot must never read
    // an address the runtime has already handed back. If the free fails the
    // allocation is still live, so put the entry back.
    auto retired = allocation_t{};
    auto was_tracked  = false;
    {
        auto lk = std::lock_guard<std::mutex>{inventory_mutex()};
        if(auto itr = inventory().find(ptr); itr != inventory().end())
        {
            retired = itr->second;
            was_tracked  = true;
            inventory().erase(itr);
        }
    }

    auto st = saved_pool_free(ptr);
    if(st != HSA_STATUS_SUCCESS && was_tracked)
    {
        auto lk          = std::lock_guard<std::mutex>{inventory_mutex()};
        inventory()[ptr] = retired;
    }
    return st;
}
}  // namespace

std::mutex&
replay_submission_mutex()
{
    static auto* mutex = new std::mutex{};
    return *mutex;
}

std::atomic<size_t>&
replay_queue_count()
{
    static auto* count = new std::atomic<size_t>{0};
    return *count;
}

void
install_kernel_replay_wrappers(void* hsa_api_table)
{
    if(hsa_api_table == nullptr) return;

    // Tracking costs a mutex and a map insert per allocation, so only pay for it
    // when a tool asked for replay. Tools start their context in tool_init, which
    // runs before this install, so the answer is already stable (same assumption
    // as kernel_dispatch_needs_intercept).
    if(find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) == nullptr) return;

    auto* root = static_cast<HsaApiTable*>(hsa_api_table);
    auto* core = root->core_;
    auto* amd  = root->amd_ext_;
    if(core == nullptr || amd == nullptr) return;

    // ABI-forward-compat guards: minor_id carries sizeof(sub-table). pool_free is
    // the highest amd_ext slot we touch here; hsa_memory_copy the only core one.
    if(offsetof(AmdExtTable, hsa_amd_memory_pool_free_fn) +
           sizeof(amd->hsa_amd_memory_pool_free_fn) > amd->version.minor_id ||
       offsetof(CoreApiTable, hsa_memory_copy_fn) +
           sizeof(core->hsa_memory_copy_fn) > core->version.minor_id)
    {
        fprintf(stderr, "[engine] hsa tables too small for kernel replay; disabled\n");
        return;
    }
    if(amd->hsa_amd_memory_pool_allocate_fn == &pool_allocate_wrapper) return;  // already done

    saved_pool_get_info = amd->hsa_amd_memory_pool_get_info_fn;
    saved_memory_copy   = core->hsa_memory_copy_fn;
    saved_pool_allocate = amd->hsa_amd_memory_pool_allocate_fn;
    saved_pool_free     = amd->hsa_amd_memory_pool_free_fn;

    amd->hsa_amd_memory_pool_allocate_fn = &pool_allocate_wrapper;
    amd->hsa_amd_memory_pool_free_fn     = &pool_free_wrapper;

    fprintf(stderr, "[engine] installed memory-pool wrappers for kernel replay\n");
}

device_snapshot_t
replay_snapshot()
{
    auto snapshot = device_snapshot_t{};
    if(saved_memory_copy == nullptr)
    {
        fprintf(stderr, "[engine] kernel-replay: snapshot wrappers unavailable\n");
        return snapshot;
    }

    auto lk = std::lock_guard<std::mutex>{inventory_mutex()};
    try
    {
        snapshot.blocks.reserve(inventory().size());
        for(const auto& [ptr, allocation] : inventory())
        {
            const auto size = allocation.size;
            auto block       = snapshot_block_t{};
            block.device_ptr = ptr;
            block.generation = allocation.generation;
            block.bytes.resize(size);
            if(saved_memory_copy(block.bytes.data(), ptr, size) != HSA_STATUS_SUCCESS)
            {
                fprintf(stderr, "[engine] kernel-replay: snapshot copy failed at %p (%zu bytes)\n",
                        ptr, size);
                return device_snapshot_t{};
            }
            snapshot.bytes += size;
            snapshot.blocks.emplace_back(std::move(block));
        }
    } catch(const std::bad_alloc&)
    {
        fprintf(stderr, "[engine] kernel-replay: out of host memory for the snapshot\n");
        return device_snapshot_t{};
    }

    snapshot.ok = true;
    return snapshot;
}

bool
replay_restore(const device_snapshot_t& snapshot)
{
    if(!snapshot.ok || saved_memory_copy == nullptr)
    {
        fprintf(stderr, "[engine] kernel-replay: cannot restore incomplete snapshot\n");
        return false;
    }

    auto lk = std::lock_guard<std::mutex>{inventory_mutex()};
    if(inventory().size() != snapshot.blocks.size())
    {
        fprintf(stderr, "[engine] kernel-replay: allocation inventory changed; restore refused\n");
        return false;
    }
    for(const auto& block : snapshot.blocks)
    {
        auto itr = inventory().find(block.device_ptr);
        if(itr == inventory().end() || itr->second.size != block.bytes.size() ||
           itr->second.generation != block.generation)
        {
            fprintf(stderr, "[engine] kernel-replay: allocation changed at %p; restore refused\n",
                    block.device_ptr);
            return false;
        }
    }
    for(const auto& block : snapshot.blocks)
    {
        if(saved_memory_copy(block.device_ptr, block.bytes.data(), block.bytes.size()) !=
           HSA_STATUS_SUCCESS)
        {
            fprintf(stderr, "[engine] kernel-replay: restore copy failed at %p (%zu bytes)\n",
                    block.device_ptr, block.bytes.size());
            return false;
        }
    }
    return true;
}
}  // namespace light_engine
