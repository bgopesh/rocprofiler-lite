// light rocprofiler-sdk ENGINE — Step 6a: HSA core-table swap + wrapper.
//
// This is the HSA sibling of hip_trace.cpp. The real engine (rocprofiler-sdk
// source/lib/rocprofiler-sdk/hsa/hsa.cpp) walks each HSA sub-table (core, amd_ext,
// ...), saves every original function pointer, and overwrites the slots any
// context wants with template-generated wrappers. We shrink that to ONE op,
// hsa_iterate_agents, written out by hand so the mechanism is visible:
//   1) size-guarded save of the original slot          (cf. hsa.cpp:590-596,:594)
//   2) overwrite the slot with our wrapper             (cf. hsa.cpp:640-660)
//   3) wrapper: ENTER cb -> original -> EXIT cb (+buf)  (cf. hip_trace.cpp)
//
// Two structural differences from HIP:
//   - HSA hands a ROOT HsaApiTable holding POINTERS to sub-tables; the op we want
//     lives in HsaApiTable::core_ (a CoreApiTable*), not the root itself.
//   - The ABI-forward-compat size is carried in ApiTableVersion.minor_id of the
//     SUB-table (hsa.cpp:594), the HSA analog of HIP's flat HipDispatchTable::size.

#include "hsa_trace.hpp"

#include "buffer.hpp"
#include "context.hpp"
#include "kernel_dispatch.hpp"
#include "kernel_replay.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/hsa/core_api_id.h>

// hsa_api_trace.h (CoreApiTable/HsaApiTable) resolves its ext-image/amd/finalize
// includes via a relative "inc/..." path UNLESS AMD_INTERNAL_BUILD is defined, in
// which case it uses the flat "hsa_ext_image.h" names that actually ship in
// /opt/rocm/include/hsa. The real SDK defines this globally
// (rocprofiler_config_interfaces.cmake:21); its public rocprofiler-sdk/hsa.h does
// the same define/undefine dance. We only need it around this one include.
#ifndef AMD_INTERNAL_BUILD
#    define AMD_INTERNAL_BUILD 1
#    define LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD 1
#endif
#include <hsa/hsa_api_trace.h>
#ifdef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#    undef AMD_INTERNAL_BUILD
#    undef LIGHT_ENGINE_DEFINED_AMD_INTERNAL_BUILD
#endif

#include <sys/syscall.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <ctime>

namespace light_engine
{
namespace
{
// Exact type of the slot we hijack: pointer-to-function matching hsa_iterate_agents
// (hsa.h:1115). decltype keeps us in lockstep with the header signature.
using t_hsa_iterate_agents = decltype(hsa_iterate_agents)*;

// The original hsa_iterate_agents, stashed before we overwrite HSA's slot.
t_hsa_iterate_agents saved_hsa_iterate_agents = nullptr;

// Monotonic nanosecond clock for buffered-record timestamps (same helper as
// hip_trace.cpp; kept local so each intercept TU is self-contained).
rocprofiler_timestamp_t
timestamp_ns()
{
    auto ts = timespec{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<rocprofiler_timestamp_t>(ts.tv_sec) * 1000000000ULL +
           static_cast<rocprofiler_timestamp_t>(ts.tv_nsec);
}

// Signature must match t_hsa_iterate_agents exactly.
hsa_status_t
hsa_iterate_agents_wrapper(hsa_status_t (*callback)(hsa_agent_t agent, void* data), void* data)
{
    // Same dual-sink logic as hipGetDevice_wrapper: a synchronous callback service
    // and/or a buffered service may want this op.
    const auto* cb_svc = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API);
    const auto* buf_svc = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_HSA_CORE_API);

    const auto has_cb  = (cb_svc != nullptr && cb_svc->callback != nullptr);
    const auto has_buf = (buf_svc != nullptr);

    // Fast path: nobody tracing HSA core -> call original with zero overhead.
    if(!has_cb && !has_buf) return saved_hsa_iterate_agents(callback, data);

    auto record      = rocprofiler_callback_tracing_record_t{};
    record.kind      = ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API;
    record.operation = ROCPROFILER_HSA_CORE_API_ID_hsa_iterate_agents;
    // Per-call scratch the tool carries ENTER->EXIT; the callback typedef marks it
    // NONNULL(2), so it must never be null.
    auto user_data = rocprofiler_user_data_t{};
    if(has_cb)
    {
        record.phase = ROCPROFILER_CALLBACK_PHASE_ENTER;
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    const auto start = timestamp_ns();
    auto       ret   = saved_hsa_iterate_agents(callback, data);
    const auto end   = timestamp_ns();

    if(has_cb)
    {
        record.phase = ROCPROFILER_CALLBACK_PHASE_EXIT;
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    // Buffered path: build one POD record (byte-identical shape to the HIP record,
    // buffer_tracing.h:87-105) and append it; delivery is deferred to flush/watermark.
    if(has_buf)
    {
        auto brec            = rocprofiler_buffer_tracing_hsa_api_record_t{};
        brec.size            = sizeof(brec);
        brec.kind            = ROCPROFILER_BUFFER_TRACING_HSA_CORE_API;
        brec.operation       = ROCPROFILER_HSA_CORE_API_ID_hsa_iterate_agents;
        brec.start_timestamp = start;
        brec.end_timestamp   = end;
        brec.thread_id       = static_cast<rocprofiler_thread_id_t>(syscall(SYS_gettid));
        // correlation_id left zero: no correlation service in the light engine.
        buffer_emit(buf_svc->buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_TRACING,
                    ROCPROFILER_BUFFER_TRACING_HSA_CORE_API,
                    &brec,
                    sizeof(brec));
    }

    return ret;
}
}  // namespace

void
install_hsa_wrappers(void* hsa_api_table)
{
    if(hsa_api_table == nullptr) return;

    auto* root = static_cast<HsaApiTable*>(hsa_api_table);
    auto* core = root->core_;  // the op we intercept lives in the core sub-table
    if(core == nullptr)
    {
        fprintf(stderr, "[engine] hsa root table has null core_; skipping\n");
        return;
    }

    // ABI-forward-compat guard: minor_id carries sizeof(CoreApiTable) for the
    // incoming ABI; only touch the slot if the field is actually within it
    // (mirrors hsa.cpp:594's offset >= version.minor_id).
    if(offsetof(CoreApiTable, hsa_iterate_agents_fn) >= core->version.minor_id)
    {
        fprintf(stderr, "[engine] hsa core table too small for hsa_iterate_agents; skipping\n");
        return;
    }

    saved_hsa_iterate_agents     = core->hsa_iterate_agents_fn;   // save original
    core->hsa_iterate_agents_fn  = &hsa_iterate_agents_wrapper;   // overwrite slot
    fprintf(stderr,
            "[engine] installed hsa_iterate_agents wrapper (orig=%p)\n",
            reinterpret_cast<void*>(saved_hsa_iterate_agents));

    // Step 6b: the same root table also carries the amd_ext + core slots needed to
    // intercept queues and time kernel dispatches. Delegate that (larger) install
    // to kernel_dispatch.cpp so this TU stays focused on the 6a core-slot swap.
    install_kernel_dispatch_wrappers(hsa_api_table);

    // Step 9a: kernel replay needs to know which device allocations exist, so it
    // wraps the amd_ext memory-pool allocate/free slots of the same root table.
    install_kernel_replay_wrappers(hsa_api_table);
}
}  // namespace light_engine
