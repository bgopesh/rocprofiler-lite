// Engine-internal declarations for kernel replay (Step 9). NOT part of the public
// rocprofiler-sdk ABI.
//
// Kernel replay runs ONE kernel dispatch several times so a tool can collect a
// different counter group on each pass, while the application still observes a
// single execution. That only works if every pass starts from the same device
// memory, so the engine needs two things this header provides:
//
//   1) an INVENTORY of the device allocations a kernel could write to. We get it
//      the way the real SDK does (kernel_replay/memory_tracker.cpp): wrap
//      AmdExtTable::hsa_amd_memory_pool_allocate_fn / _free_fn and record every
//      allocation that lands in a coarse-grained GPU pool;
//   2) SNAPSHOT / RESTORE of that inventory to and from host memory with
//      hsa_memory_copy (real SDK: kernel_replay/memory_snapshot.cpp).
//
// The replay loop itself (drain -> snapshot -> N passes -> restore between
// passes -> complete the app's signal once) lives in kernel_dispatch.cpp, next to
// the packet writer it extends.

#pragma once

#include <cstddef>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <vector>

namespace light_engine
{
// One saved allocation: where it lives on the device and its bytes at snapshot time.
struct snapshot_block_t
{
    void*                device_ptr = nullptr;
    uint64_t             generation = 0;
    std::vector<uint8_t> bytes      = {};
};

// Everything needed to put device memory back the way it was. ok == false means
// the capture was incomplete (host allocation or a device->host copy failed), in
// which case the caller must NOT replay: restoring a partial snapshot would
// corrupt application data.
struct device_snapshot_t
{
    bool                          ok     = false;
    size_t                        bytes  = 0;
    std::vector<snapshot_block_t> blocks = {};
};

// Given HSA's live root API table, save and overwrite the two amd_ext memory-pool
// slots so allocations are tracked. Does nothing unless a started context has
// configured ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY, so the other modes keep
// their untouched allocation path. Safe with nullptr / undersized tables.
void
install_kernel_replay_wrappers(void* hsa_api_table);

// Copy every tracked device allocation to host memory.
device_snapshot_t
replay_snapshot();

// Serialize queue creation and submissions while replay is configured.
std::mutex&
replay_submission_mutex();

// This teaching engine never retires queue contexts. More than one queue created
// in the process makes replay ineligible, even if an earlier queue was destroyed.
std::atomic<size_t>&
replay_queue_count();

// Validate the complete inventory before writing any saved bytes. Address reuse,
// allocation changes, or a failed copy make restore fail; never silently skip.
bool
replay_restore(const device_snapshot_t& snapshot);
}  // namespace light_engine
