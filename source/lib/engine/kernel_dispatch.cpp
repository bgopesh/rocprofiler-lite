// light rocprofiler-sdk ENGINE — Step 6b: real kernel-dispatch tracing.
//
// Unlike Step 6a (a synchronous slot swap around one HSA call), a kernel dispatch
// is ASYNCHRONOUS: hsa_queue_create hands the app a queue, the app writes AQL
// kernel-dispatch packets into it, and the GPU runs them later. To time them we
// mirror the real engine (source/lib/rocprofiler-sdk/hsa/queue.cpp):
//
//   install: swap CoreApiTable::hsa_queue_create_fn -> hsa_queue_create_wrapper.
//   create : the wrapper builds an AMD "intercept" queue instead of a plain one
//            (hsa_amd_queue_intercept_create, queue.cpp:786), turns on per-dispatch
//            profiling (hsa_amd_profiling_set_profiler_enabled, queue.cpp:796) and
//            registers packet_writer on it (hsa_amd_queue_intercept_register,:837).
//   submit : for every kernel-dispatch packet the app enqueues, packet_writer
//            (hsa_amd_queue_intercept_handler) swaps in OUR completion signal
//            (queue.cpp:521), arms an async handler on it (queue.cpp:936) and
//            appends a barrier-AND packet that completes the app's ORIGINAL signal
//            so the application still sees its kernel finish (queue.cpp:290-299).
//   finish : the GPU decrements our signal; HSA's own event thread calls
//            on_dispatch_complete, which reads the hardware timestamps
//            (hsa_amd_profiling_get_dispatch_time, profiling_time.cpp:50) and emits
//            a buffered and/or callback KERNEL_DISPATCH record.
//
// HIP rides on HSA: a HIP kernel launch ultimately calls hsa_queue_create and
// pushes AQL dispatch packets, so hijacking the HSA slot alone traces HIP kernels
// with no HIP-side hooks.
//
// Deliberate simplifications vs. the real engine (all safe for a single-GPU demo):
//   - one global set of saved fn pointers (real: per-instance table copies);
//   - a fresh completion signal per dispatch that we intentionally LEAK (real:
//     a recycled signal pool). Leaking avoids racing the packet processor, which
//     may still be reading the signal as a barrier dependency when the kernel
//     completes; a pool with reference counting is the real fix;
//   - dispatch_info carries only what the AQL packet already holds (sizes); the
//     agent_id/queue_id/kernel_id/correlation_id need caches we omit and stay 0;
//   - queues are never torn down here, so the per-queue context is never freed.
//
// Step 9b adds KERNEL REPLAY on top of the same packet writer: instead of sending a
// kernel-dispatch packet to the GPU once, replay_dispatch() sends it N times and
// puts device memory back between passes, so a tool can collect a different
// counter group on each pass of the SAME dispatch. See the block comment above
// replay_dispatch() for the sequence and its real-SDK counterpart.

#include "kernel_dispatch.hpp"

#include "buffer.hpp"
#include "context.hpp"
#include "counter_pmc.hpp"
#include "counters.hpp"
#include "kernel_replay.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/experimental/kernel_replay.h>
#include <rocprofiler-sdk/fwd.h>

// Same AMD_INTERNAL_BUILD dance as hsa_trace.cpp: it flips hsa_api_trace.h onto the
// flat ext-header names that actually ship in /opt/rocm/include/hsa. Pulling in
// hsa_api_trace.h transitively brings hsa.h (AQL packets) and hsa_ext_amd.h
// (intercept + profiling entrypoints).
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

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace light_engine
{
namespace
{
// Saved originals. Using decltype on the TABLE MEMBERS keeps each pointer's type
// exactly in lockstep with the ABI, regardless of how the header spells the
// underlying function/typedef.
decltype(CoreApiTable::hsa_queue_create_fn)  saved_hsa_queue_create  = nullptr;
decltype(CoreApiTable::hsa_signal_create_fn) saved_hsa_signal_create = nullptr;
// Step 9b: a replay pass waits for the GPU on the submitting thread, then frees
// the signal it waited on.
decltype(CoreApiTable::hsa_signal_wait_scacquire_fn) saved_hsa_signal_wait    = nullptr;
decltype(CoreApiTable::hsa_signal_destroy_fn)        saved_hsa_signal_destroy = nullptr;

decltype(AmdExtTable::hsa_amd_queue_intercept_create_fn)   saved_intercept_create   = nullptr;
decltype(AmdExtTable::hsa_amd_queue_intercept_register_fn) saved_intercept_register = nullptr;
decltype(AmdExtTable::hsa_amd_profiling_set_profiler_enabled_fn) saved_set_profiler_enabled =
    nullptr;
decltype(AmdExtTable::hsa_amd_profiling_get_dispatch_time_fn) saved_get_dispatch_time = nullptr;
decltype(AmdExtTable::hsa_amd_signal_async_handler_fn)        saved_async_handler     = nullptr;
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
decltype(AmdExtTable::hsa_amd_queue_create_fn) saved_amd_queue_create = nullptr;
#endif

// Monotonic per-process dispatch counter -> rocprofiler_kernel_dispatch_info_t.dispatch_id.
std::atomic<uint64_t> g_dispatch_counter{0};

// Per-queue state handed to packet_writer as its user data: the agent is needed to
// resolve dispatch timing (hsa_amd_profiling_get_dispatch_time takes the agent).
struct queue_ctx_t
{
    hsa_agent_t agent = {};
};

// Per-dispatch state carried from packet_writer to the async completion handler.
struct dispatch_pending_t
{
    hsa_agent_t                        agent     = {};
    hsa_signal_t                       signal    = {};  // our (leaked) completion signal
    rocprofiler_thread_id_t            thread_id = 0;    // thread that launched the kernel
    rocprofiler_kernel_dispatch_info_t info      = {};
};

// Per-dispatch counter state: the live aqlprofile session whose STOP packet drives
// `signal`. When the signal fires the counters are in the session's output buffer,
// ready to read back (Step 7b-2b). buffer_handle + info are captured at inject time
// so the completion handler can emit the buffered counter records (7b-2b-2) without
// re-querying the (possibly-changed) service.
struct counter_pending_t
{
    pmc_session_t*                     pmc           = nullptr;
    hsa_signal_t                       signal        = {};  // our (leaked) STOP completion signal
    uint64_t                           buffer_handle = 0;   // counter buffer to emit into
    rocprofiler_kernel_dispatch_info_t info          = {};  // dispatch_id + agent_id for records
};

// A raw 64-byte AQL packet slot. Kernel-dispatch and barrier-AND packets are both
// exactly 64 bytes; over-aligning to 64 lets us reinterpret slots as either type
// without tripping the alignment their uint64_t members require.
struct alignas(64) aql_packet_t
{
    uint8_t bytes[64];
};

// Is any STARTED context asking for KERNEL_DISPATCH records (buffered or callback)?
bool
kernel_dispatch_wants_tracing()
{
    const auto* buf = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH);
    const auto* cb  = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH);
    return buf != nullptr || (cb != nullptr && cb->callback != nullptr);
}

// Is a STARTED context subscribed to kernel replay? Returns its service (the
// tool's CONFIG / PASS callback) or nullptr.
const callback_service_t*
find_kernel_replay_service()
{
    const auto* svc = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY);
    return (svc != nullptr && svc->callback != nullptr) ? svc : nullptr;
}

// Does the queue need to become an intercept queue? True if anyone wants
// KERNEL_DISPATCH records, counter collection OR kernel replay (all three ride on
// the packet writer). Decided at hsa_queue_create time; tools start their context in
// tool_init, before the app creates queues, so the answer is already stable.
bool
kernel_dispatch_needs_intercept()
{
    return kernel_dispatch_wants_tracing() || find_active_dispatch_counting_service() != nullptr ||
           find_kernel_replay_service() != nullptr;
}

// HSA event-thread callback: the GPU has decremented our signal to 0, so the
// kernel is done. Read its hardware start/end and emit the record(s). Returning
// false unregisters this one-shot handler.
bool
on_dispatch_complete(hsa_signal_value_t /*value*/, void* arg)
{
    auto* pending = static_cast<dispatch_pending_t*>(arg);

    auto t = hsa_amd_profiling_dispatch_time_t{};
    if(saved_get_dispatch_time != nullptr)
        saved_get_dispatch_time(pending->agent, pending->signal, &t);

    // Buffered sink: one POD record appended to the tool's buffer (delivered on
    // flush/watermark). operation is always COMPLETE — there is no real "enter"
    // wrapper around an individual async dispatch (buffer_tracing.h:335-338).
    const auto* buf_svc = find_active_buffered_service(ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH);
    if(buf_svc != nullptr)
    {
        auto brec            = rocprofiler_buffer_tracing_kernel_dispatch_record_t{};
        brec.size            = sizeof(brec);
        brec.kind            = ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH;
        brec.operation       = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
        brec.thread_id       = pending->thread_id;
        brec.start_timestamp = t.start;
        brec.end_timestamp   = t.end;
        brec.dispatch_info   = pending->info;
        buffer_emit(buf_svc->buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_TRACING,
                    ROCPROFILER_BUFFER_TRACING_KERNEL_DISPATCH,
                    &brec,
                    sizeof(brec));
    }

    // Callback sink: a kernel dispatch delivers a single phase=NONE callback (the
    // op has no enter/exit), with the timing payload attached.
    const auto* cb_svc = find_active_callback_service(ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH);
    if(cb_svc != nullptr && cb_svc->callback != nullptr)
    {
        auto data            = rocprofiler_callback_tracing_kernel_dispatch_data_t{};
        data.size            = sizeof(data);
        data.start_timestamp = t.start;
        data.end_timestamp   = t.end;
        data.dispatch_info   = pending->info;

        auto record      = rocprofiler_callback_tracing_record_t{};
        record.thread_id = pending->thread_id;
        record.kind      = ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH;
        record.operation = ROCPROFILER_KERNEL_DISPATCH_COMPLETE;
        record.phase     = ROCPROFILER_CALLBACK_PHASE_NONE;
        record.payload   = &data;

        auto user_data = rocprofiler_user_data_t{};
        cb_svc->callback(record, &user_data, cb_svc->callback_data);
    }

    // NOTE: the signal is intentionally leaked (see file header). delete the
    // per-dispatch state though — that one is ours alone and safe to free here.
    delete pending;
    return false;
}

// Log the values read back for one dispatch and append them to the tool's counter
// buffer. Shared by the async single-pass path (on_counter_complete) and the
// synchronous kernel-replay pass (run_replay_pass).
void
emit_counter_records(uint64_t                                  buffer_handle,
                     const rocprofiler_kernel_dispatch_info_t& info,
                     const std::vector<pmc_value_t>&           values)
{
    for(const auto& v : values)
    {
        const auto* name = counter_name(v.counter_handle);
        fprintf(stderr, "[engine] counter %s = %lu\n", (name != nullptr) ? name : "?", v.value);
    }

    // Emit buffered records so the tool can write them out. The header MUST precede
    // its values in the buffer (dispatch_counting_service.h:57): the tool keys
    // per-dispatch metadata off the header, then attaches each following VALUE to
    // it by dispatch_id.
    if(buffer_handle != 0 && !values.empty())
    {
        auto hrec         = rocprofiler_dispatch_counting_service_record_t{};
        hrec.size         = sizeof(hrec);
        hrec.num_records  = values.size();
        hrec.dispatch_info = info;
        // correlation_id / timestamps stay zero (no correlation service here).
        buffer_emit(buffer_handle,
                    ROCPROFILER_BUFFER_CATEGORY_COUNTERS,
                    ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER,
                    &hrec,
                    sizeof(hrec));

        for(const auto& v : values)
        {
            auto vrec          = rocprofiler_counter_record_t{};
            // The light engine encodes the counter handle directly as the instance
            // id; the tool decodes it via rocprofiler_query_record_counter_id
            // (counters.cpp:189) back to this handle to label the row.
            vrec.id            = v.counter_handle;
            vrec.counter_value = static_cast<double>(v.value);
            vrec.dispatch_id   = info.dispatch_id;
            vrec.agent_id      = info.agent_id;
            buffer_emit(buffer_handle,
                        ROCPROFILER_BUFFER_CATEGORY_COUNTERS,
                        ROCPROFILER_COUNTER_RECORD_VALUE,
                        &vrec,
                        sizeof(vrec));
        }
    }
}

// HSA event-thread callback for a counting dispatch: the STOP packet retired, so
// the PMC values are in the session's output buffer. Read them back, log each
// value, then (7b-2b-2) emit them to the tool's counter buffer as a
// DISPATCH_HEADER record followed by one VALUE record per counter — the exact
// pair the tool's counter_buffer_callback demuxes into CSV rows. One-shot: return
// false to unregister.
bool
on_counter_complete(hsa_signal_value_t /*value*/, void* arg)
{
    auto* pending = static_cast<counter_pending_t*>(arg);
    emit_counter_records(pending->buffer_handle, pending->info, pmc_session_read(pending->pmc));

    // Session done: free its aqlprofile buffers. The STOP signal is leaked for the
    // same reason the timing path leaks its signal (see file header).
    pmc_session_destroy(pending->pmc);
    delete pending;
    return false;
}

// ---------------------------------------------------------------------------
// Step 9b: KERNEL REPLAY.
//
// A GPU exposes only a few hardware counters at a time, so a tool that wants more
// counters than fit must run the kernel more than once. Replay does that for ONE
// dispatch, in place, without the application noticing:
//
//   config  : CONFIG phase-enter callback; the tool hands back replay_pass_count
//             (and optionally replay_continue). No callback, or a count of 1,
//             means "do not replay": the dispatch runs once on the normal path.
//   drain   : a barrier packet + blocking wait, so all earlier work on this queue
//             has finished and device memory is stable.
//   snapshot: copy the tracked device allocations to the host (kernel_replay.cpp).
//   pass k  : PASS phase-enter -> ask the dispatch-counting service which counters
//             to collect on THIS pass -> submit START, kernel, READ, STOP -> wait
//             on the submitting thread -> read the counters and emit records ->
//             PASS phase-exit -> ask replay_continue whether to go on.
//   restore : before every pass after the first, copy the snapshot back so the
//             kernel sees the inputs the first pass saw. The last pass is not
//             followed by a restore: its output is what the application gets.
//   finish  : CONFIG phase-exit, then one trailing barrier completes the app's
//             ORIGINAL signal. The kernel copies sent to the GPU carry no app
//             signal, so the application observes exactly one completion.
//
// Real SDK: the replay window in source/lib/rocprofiler-sdk/hsa/queue.cpp
// (WriteInterceptor) and kernel_replay/replay_callbacks.cpp.
//
// Deliberate simplifications vs. the real SDK (all fine for a single-GPU demo):
//   - only a submission of exactly one packet, a kernel dispatch, is replayed;
//     anything else runs once (the real SDK has the same rule and warns once);
//   - one process-wide mutex gates submissions and queue creation while replay
//     is active. More than one queue ever created declines replay, rather than
//     implementing the real SDK's per-agent isolation and sibling-queue drain;
//   - replay_start_context / replay_stop_context are stubs that return
//     NOT_IMPLEMENTED (real: per-pass context masks);
//   - replayed dispatches get counter records only, not KERNEL_DISPATCH timing
//     records.

thread_local bool tl_replay_submission = false;

uint8_t
packet_type(const aql_packet_t& pkt)
{
    const auto header = *reinterpret_cast<const uint16_t*>(&pkt);
    return static_cast<uint8_t>((header >> HSA_PACKET_HEADER_TYPE) & 0xFF);
}

rocprofiler_kernel_dispatch_info_t
make_dispatch_info(const hsa_kernel_dispatch_packet_t& kd, uint64_t dispatch_id)
{
    auto info                 = rocprofiler_kernel_dispatch_info_t{};
    info.size                 = sizeof(info);
    info.agent_id.handle      = k_synthetic_agent_handle;
    info.dispatch_id          = dispatch_id;
    info.private_segment_size = kd.private_segment_size;
    info.group_segment_size   = kd.group_segment_size;
    info.workgroup_size       = rocprofiler_dim3_t{static_cast<uint32_t>(kd.workgroup_size_x),
                                                   static_cast<uint32_t>(kd.workgroup_size_y),
                                                   static_cast<uint32_t>(kd.workgroup_size_z)};
    info.grid_size            = rocprofiler_dim3_t{kd.grid_size_x, kd.grid_size_y, kd.grid_size_z};
    return info;
}

// A barrier-AND with no dependencies and the BARRIER bit set: the packet processor
// will not run it until every earlier packet on the queue has completed, then it
// completes `completion_signal`. Used to drain the queue and to finish the app's
// signal after the last pass.
aql_packet_t
make_barrier(hsa_signal_t completion_signal)
{
    auto barrier   = hsa_barrier_and_packet_t{};
    barrier.header = static_cast<uint16_t>(
        (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) | (1 << HSA_PACKET_HEADER_BARRIER) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
        (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
    barrier.completion_signal = completion_signal;

    auto slot = aql_packet_t{};
    std::memcpy(&slot, &barrier, sizeof(barrier));
    return slot;
}

// Block the calling thread until the GPU has driven `signal` from 1 to 0.
void
wait_for_signal(hsa_signal_t signal)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{60};
    while(saved_hsa_signal_wait(
              signal, HSA_SIGNAL_CONDITION_LT, 1, 1000000, HSA_WAIT_STATE_ACTIVE) != 0)
    {
        if(std::chrono::steady_clock::now() >= deadline)
        {
            fprintf(stderr, "[engine] kernel-replay: GPU wait exceeded 60 seconds; aborting\n");
            std::abort();
        }
    }
}

rocprofiler_status_t
replay_context_toggle_unsupported(rocprofiler_context_id_t /*context_id*/)
{
    return ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED;
}

void
call_replay_callback(const callback_service_t&                          svc,
                     rocprofiler_kernel_replay_operation_t              operation,
                     rocprofiler_callback_phase_t                       phase,
                     rocprofiler_callback_tracing_kernel_replay_data_t& payload,
                     rocprofiler_user_data_t&                           user_data)
{
    auto record      = rocprofiler_callback_tracing_record_t{};
    record.thread_id = static_cast<rocprofiler_thread_id_t>(syscall(SYS_gettid));
    record.kind      = ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY;
    record.operation = operation;
    record.phase     = phase;
    record.payload   = &payload;
    svc.callback(record, &user_data, svc.callback_data);
}

template <typename Payload, typename = void>
struct has_replay_options : std::false_type {};

template <typename Payload>
struct has_replay_options<Payload, std::void_t<decltype(std::declval<Payload>().replay_options)>>
: std::true_type {};

// Older experimental headers have no options field. With newer headers, expose
// defaults during CONFIG enter but do not pretend to implement backing stores.
template <typename Payload>
bool
call_replay_config_enter(const callback_service_t& svc, Payload& config,
                         rocprofiler_user_data_t& user_data)
{
    const auto notify = [&]() {
        call_replay_callback(svc, ROCPROFILER_KERNEL_REPLAY_CONFIG,
                             ROCPROFILER_CALLBACK_PHASE_ENTER, config, user_data);
    };
    if constexpr(has_replay_options<Payload>::value)
    {
        using options_type = std::remove_pointer_t<decltype(config.replay_options)>;
        auto options = options_type{};
        options.size = sizeof(options);
        config.replay_options = &options;
        notify();
        config.replay_options = nullptr;
        return options.flags == 0;
    }
    else
    {
        notify();
        return true;
    }
}

// Submit one pass of the kernel and wait for it. If a dispatch-counting service is
// active, ask it which counter config to use (the tool answers per pass) and
// bracket the kernel with that config's START / READ / STOP packets. Returns
// false only if no completion signal could be created.
bool
run_replay_pass(const queue_ctx_t&                        qctx,
                const aql_packet_t&                       app_pkt,
                const rocprofiler_kernel_dispatch_info_t& info,
                const dispatch_counting_service_t*        cc_svc,
                hsa_amd_queue_intercept_packet_writer     writer)
{
    auto pass_signal = hsa_signal_t{};
    if(saved_hsa_signal_create(1, 0, nullptr, &pass_signal) != HSA_STATUS_SUCCESS) return false;

    // Our copy of the app's kernel packet. Drop the app's completion signal: it
    // must fire once for the whole replay, not once per pass.
    auto  kernel = app_pkt;
    auto* kd     = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&kernel);
    kd->completion_signal = hsa_signal_t{};

    auto* pmc = static_cast<pmc_session_t*>(nullptr);
    if(cc_svc != nullptr && cc_svc->callback != nullptr)
    {
        auto dd          = rocprofiler_dispatch_counting_service_data_t{};
        dd.size          = sizeof(dd);
        dd.dispatch_info = info;

        auto config    = rocprofiler_counter_config_id_t{};
        auto user_data = rocprofiler_user_data_t{};
        auto cc_cb =
            reinterpret_cast<rocprofiler_dispatch_counting_service_cb_t>(cc_svc->callback);
        cc_cb(dd, &config, &user_data, cc_svc->callback_data);

        const auto ids = config_counter_ids(config.handle);
        if(!ids.empty()) pmc = pmc_session_create(qctx.agent.handle, ids);
    }

    auto out = std::vector<aql_packet_t>{};
    if(pmc != nullptr)
    {
        const void* start = nullptr;
        const void* read  = nullptr;
        const void* stop  = nullptr;
        pmc_session_packets(pmc, &start, &read, &stop);

        // START, kernel, READ, STOP. STOP carries the barrier bit (counter_pmc.cpp),
        // so its completion signal fires only after the kernel has finished and the
        // counters are latched.
        auto slot = aql_packet_t{};
        std::memcpy(&slot, start, sizeof(slot));
        out.push_back(slot);
        out.push_back(kernel);
        std::memcpy(&slot, read, sizeof(slot));
        out.push_back(slot);
        std::memcpy(&slot, stop, sizeof(slot));
        reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&slot)->completion_signal = pass_signal;
        out.push_back(slot);
    }
    else
    {
        // No counters on this pass: the kernel itself completes the pass signal.
        kd->completion_signal = pass_signal;
        out.push_back(kernel);
    }

    writer(out.data(), out.size());
    wait_for_signal(pass_signal);

    // Unlike the single-pass path there is no async handler: the pass is over, so
    // read the counters and emit the records right here, in pass order.
    if(pmc != nullptr)
    {
        emit_counter_records(cc_svc->buffer_handle, info, pmc_session_read(pmc));
        pmc_session_destroy(pmc);
    }

    // Safe to free (unlike the leaked signals above): we waited on it ourselves
    // and no barrier names it as a dependency.
    saved_hsa_signal_destroy(pass_signal);
    return true;
}

// Replay one kernel dispatch. Returns true if the dispatch was replayed and
// everything, including the app's completion signal, has been submitted. Returns
// false if replay was declined, in which case nothing was submitted and the caller
// runs the dispatch once on the normal path with the same dispatch id.
bool
replay_dispatch(const queue_ctx_t&                    qctx,
                const aql_packet_t&                   app_pkt,
                uint64_t                              dispatch_id,
                const callback_service_t&             kr_svc,
                const dispatch_counting_service_t*    cc_svc,
                hsa_amd_queue_intercept_packet_writer writer)
{
    const auto* kd   = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(&app_pkt);
    const auto  info = make_dispatch_info(*kd, dispatch_id);

    // CONFIG phase-enter: the tool decides whether, and how many times, to replay.
    // sequence_user_data is the tool's per-dispatch state: whatever it writes here
    // is handed back to replay_pass_count, replay_continue and every PASS callback.
    auto sequence_user_data = rocprofiler_user_data_t{};
    auto config             = rocprofiler_callback_tracing_kernel_replay_data_t{};
    config.size             = sizeof(config);
    config.dispatch_info    = info;
    const bool options_supported = call_replay_config_enter(kr_svc, config, sequence_user_data);

    const auto pass_count_cb = config.replay_pass_count;
    const auto continue_cb   = config.replay_continue;

    const auto close_config = [&]() {
        auto done          = rocprofiler_callback_tracing_kernel_replay_data_t{};
        done.size          = sizeof(done);
        done.dispatch_info = info;
        call_replay_callback(kr_svc,
                             ROCPROFILER_KERNEL_REPLAY_CONFIG,
                             ROCPROFILER_CALLBACK_PHASE_EXIT,
                             done,
                             sequence_user_data);
    };

    // No pass-count callback, or a count of 1, is the tool's per-dispatch opt-out.
    // A count of 0 means "loop until replay_continue says stop".
    const auto total_passes =
        (pass_count_cb != nullptr) ? pass_count_cb(info, sequence_user_data) : uint64_t{1};
    const bool indefinite = (pass_count_cb != nullptr && total_passes == 0);
    if(pass_count_cb == nullptr || total_passes == 1)
    {
        close_config();
        return false;
    }
    if(indefinite && continue_cb == nullptr)
    {
        fprintf(stderr,
                "[engine] kernel-replay: pass count 0 needs replay_continue; running once\n");
        close_config();
        return false;
    }
    if(!options_supported)
    {
        fprintf(stderr, "[engine] kernel-replay: snapshot backing-store flags unsupported; running once\n");
        close_config();
        return false;
    }

    if(replay_queue_count() != 1)
    {
        fprintf(stderr, "[engine] kernel-replay: multiple queues created; running once\n");
        close_config();
        return false;
    }

    // Drain: everything submitted to this queue before us must be finished before
    // we read device memory.
    auto drain_signal = hsa_signal_t{};
    if(saved_hsa_signal_create(1, 0, nullptr, &drain_signal) != HSA_STATUS_SUCCESS)
    {
        close_config();
        return false;
    }
    const auto drain = make_barrier(drain_signal);
    writer(&drain, 1);
    wait_for_signal(drain_signal);
    saved_hsa_signal_destroy(drain_signal);

    // Snapshot. An incomplete snapshot cannot be restored safely, so decline.
    const auto snapshot = replay_snapshot();
    if(!snapshot.ok)
    {
        fprintf(stderr, "[engine] kernel-replay: snapshot incomplete; running once\n");
        close_config();
        return false;
    }
    fprintf(stderr,
            "[engine] kernel-replay: dispatch=%lu passes=%lu snapshot blocks=%zu bytes=%zu\n",
            dispatch_id,
            total_passes,
            snapshot.blocks.size(),
            snapshot.bytes);

    // Teaching / test knob: skip the restore to SEE what replay does to a kernel
    // that modifies its own input (tests/kernel-replay runs both ways).
    static const bool skip_restore = []() {
        const char* env = std::getenv("ROCPROFILER_LITE_REPLAY_SKIP_RESTORE");
        return env != nullptr && env[0] == '1';
    }();

    for(auto pass = uint64_t{0};; ++pass)
    {
        const bool is_final = !indefinite && (pass == total_passes - 1);

        // Each pass gets its own copy of the sequence user data, so a write made
        // during one pass is not seen by the next.
        auto pass_user_data        = sequence_user_data;
        auto payload               = rocprofiler_callback_tracing_kernel_replay_data_t{};
        payload.size               = sizeof(payload);
        payload.dispatch_info      = info;
        payload.current_pass       = pass;
        payload.total_passes       = total_passes;
        payload.replay_start_context = &replay_context_toggle_unsupported;
        payload.replay_stop_context  = &replay_context_toggle_unsupported;
        call_replay_callback(kr_svc,
                             ROCPROFILER_KERNEL_REPLAY_PASS,
                             ROCPROFILER_CALLBACK_PHASE_ENTER,
                             payload,
                             pass_user_data);

        if(!run_replay_pass(qctx, app_pkt, info, cc_svc, writer))
        {
            // Earlier passes already ran, so the app's kernel cannot be submitted
            // "once" any more. Stop rather than hand back a wrong answer.
            fprintf(stderr, "[engine] kernel-replay: could not create a pass signal; aborting\n");
            std::abort();
        }

        // PASS phase-exit sees the continue callback in effect and may replace it
        // for this pass only.
        payload.replay_continue = continue_cb;
        call_replay_callback(kr_svc,
                             ROCPROFILER_KERNEL_REPLAY_PASS,
                             ROCPROFILER_CALLBACK_PHASE_EXIT,
                             payload,
                             pass_user_data);

        if(is_final) break;
        if(payload.replay_continue == nullptr && indefinite) break;
        if(payload.replay_continue != nullptr &&
           payload.replay_continue(info, pass, total_passes, pass_user_data) == 0)
            break;

        // Put device memory back so the next pass starts from the same inputs. A
        // failed copy leaves memory half restored; continuing would run the kernel
        // on corrupted data and hand that to the application.
        if(!skip_restore && !replay_restore(snapshot))
        {
            fprintf(stderr, "[engine] kernel-replay: restore failed between passes; aborting\n");
            std::abort();
        }
    }

    close_config();

    // The last executed pass left device memory as the application expects. Now
    // complete the app's own signal, exactly once.
    if(kd->completion_signal.handle != 0)
    {
        const auto done = make_barrier(kd->completion_signal);
        writer(&done, 1);
    }
    return true;
}

// hsa_amd_queue_intercept_handler: called with the AQL packet(s) the app enqueued.
// We must ultimately hand the (possibly rewritten) packets to writer() so they
// actually reach the hardware queue.
void
packet_writer(const void*                            pkts,
              uint64_t                               pkt_count,
              uint64_t                               /*user_pkt_index*/,
              void*                                  data,
              hsa_amd_queue_intercept_packet_writer  writer)
{
    auto* qctx = static_cast<queue_ctx_t*>(data);

    // Tracing/counter-collection/replay may have stopped after the queue was made:
    // forward untouched unless someone wants KERNEL_DISPATCH records, counters OR
    // kernel replay.
    const auto* cc_svc       = find_active_dispatch_counting_service();
    const auto* kr_svc       = find_kernel_replay_service();
    auto window = std::unique_lock<std::mutex>{replay_submission_mutex(), std::defer_lock};
    if(kr_svc != nullptr)
    {
        if(tl_replay_submission)
        {
            fprintf(stderr, "[engine] kernel-replay: callback submitted nested GPU work; aborting\n");
            std::abort();
        }
        window.lock();
    }
    struct submission_guard_t
    {
        bool enabled;
        explicit submission_guard_t(bool value) : enabled{value}
        {
            if(enabled) tl_replay_submission = true;
        }
        ~submission_guard_t()
        {
            if(enabled) tl_replay_submission = false;
        }
    } submission_guard{kr_svc != nullptr};
    const bool  want_records = kernel_dispatch_wants_tracing();
    if((!want_records && cc_svc == nullptr && kr_svc == nullptr) ||
       saved_hsa_signal_create == nullptr)
    {
        writer(pkts, pkt_count);
        return;
    }

    static_assert(sizeof(hsa_kernel_dispatch_packet_t) == sizeof(aql_packet_t), "AQL packet size");
    static_assert(sizeof(hsa_barrier_and_packet_t) == sizeof(aql_packet_t), "barrier packet size");

    const auto* in = static_cast<const aql_packet_t*>(pkts);

    // --- Step 9b kernel-replay hook ---------------------------------------------
    // Only a submission of exactly one packet, a kernel dispatch, is replayed. The
    // dispatch id is reserved up front so the CONFIG / PASS callbacks and the
    // records of every pass carry the same id; if the tool declines, the normal
    // path below reuses it.
    auto reserved_dispatch_id = uint64_t{0};
    if(kr_svc != nullptr && saved_hsa_signal_wait != nullptr && saved_hsa_signal_destroy != nullptr)
    {
        if(pkt_count == 1 && packet_type(in[0]) == HSA_PACKET_TYPE_KERNEL_DISPATCH)
        {
            reserved_dispatch_id = g_dispatch_counter.fetch_add(1) + 1;
            if(replay_dispatch(*qctx, in[0], reserved_dispatch_id, *kr_svc, cc_svc, writer)) return;
        }
        else if(pkt_count > 1)
        {
            static auto warned = std::atomic<bool>{false};
            if(!warned.exchange(true))
                fprintf(stderr,
                        "[engine] kernel-replay: only single-packet submissions are replayed; "
                        "a submission of %lu packets ran once\n",
                        pkt_count);
        }
    }

    auto out = std::vector<aql_packet_t>{};
    out.reserve(pkt_count * 2);  // worst case: a barrier appended after every packet

    for(auto i = uint64_t{0}; i < pkt_count; ++i)
    {
        if(packet_type(in[i]) != HSA_PACKET_TYPE_KERNEL_DISPATCH)
        {
            out.push_back(in[i]);  // forward every non-dispatch packet verbatim
            continue;
        }

        // One id per dispatch, shared by the counter and timing paths below. (It
        // used to be peeked by the counter path and only bumped by the timing path,
        // which gave every dispatch the same id when only counters were collected.)
        const auto dispatch_id = (reserved_dispatch_id != 0)
                                     ? reserved_dispatch_id
                                     : g_dispatch_counter.fetch_add(1) + 1;

        // --- Step 7b counter-collection hook -----------------------------------
        // Ask the tool which counter config to collect for THIS dispatch, resolve
        // + log the chosen counters, then (7b-2b) bracket the kernel with the
        // aqlprofile START / READ / STOP packets and read the values back when the
        // STOP packet's completion signal fires.
        if(cc_svc != nullptr && cc_svc->callback != nullptr)
        {
            auto dd                       = rocprofiler_dispatch_counting_service_data_t{};
            dd.size                       = sizeof(dd);
            dd.dispatch_info.size         = sizeof(dd.dispatch_info);
            dd.dispatch_info.agent_id.handle = k_synthetic_agent_handle;
            dd.dispatch_info.dispatch_id  = dispatch_id;

            auto config    = rocprofiler_counter_config_id_t{};
            auto user_data = rocprofiler_user_data_t{};
            // context.hpp stores the callback as a generic fn-ptr to keep the
            // public header out of every includer; cast it back here.
            auto cc_cb =
                reinterpret_cast<rocprofiler_dispatch_counting_service_cb_t>(cc_svc->callback);
            cc_cb(dd, &config, &user_data, cc_svc->callback_data);

            const auto ids = config_counter_ids(config.handle);
            for(const auto id : ids)
            {
                const auto* name = counter_name(id);
                fprintf(stderr,
                        "[engine] counter-collection: dispatch config=%lu counter=%s ok=1\n",
                        config.handle,
                        (name != nullptr) ? name : "?");
            }

            // 7b-2b: build the aqlprofile session, then emit START before the
            // kernel and READ + STOP after it, so the counters bracket exactly this
            // dispatch. A completion signal on STOP fires when the PMCs are latched.
            // (async_handler is required to read back; without it fall through and
            // run the kernel plain.) SIMPLIFICATION: no serializer, so overlapping
            // profiled dispatches would clobber the global PMCs — fine for the
            // single-dispatch demo (same spirit as the leaked-signal note above).
            auto* pmc = (!ids.empty() && saved_async_handler != nullptr)
                            ? pmc_session_create(qctx->agent.handle, ids)
                            : nullptr;
            if(pmc != nullptr)
            {
                auto pmc_signal = hsa_signal_t{};
                if(saved_hsa_signal_create(1, 0, nullptr, &pmc_signal) == HSA_STATUS_SUCCESS)
                {
                    const void* start = nullptr;
                    const void* read  = nullptr;
                    const void* stop  = nullptr;
                    pmc_session_packets(pmc, &start, &read, &stop);

                    // START, kernel, READ, STOP — the STOP slot carries our signal.
                    // completion_signal sits at the same 64-byte-packet offset in
                    // every AQL packet type, so the kernel-dispatch cast reaches it.
                    auto slot = aql_packet_t{};
                    std::memcpy(&slot, start, sizeof(slot));
                    out.push_back(slot);
                    out.push_back(in[i]);  // the kernel itself, unmodified
                    std::memcpy(&slot, read, sizeof(slot));
                    out.push_back(slot);
                    std::memcpy(&slot, stop, sizeof(slot));
                    reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&slot)->completion_signal =
                        pmc_signal;
                    out.push_back(slot);

                    auto* cpending          = new counter_pending_t{};
                    cpending->pmc           = pmc;
                    cpending->signal        = pmc_signal;
                    cpending->buffer_handle = cc_svc->buffer_handle;
                    cpending->info          = dd.dispatch_info;  // dispatch_id + agent_id for records
                    saved_async_handler(
                        pmc_signal, HSA_SIGNAL_CONDITION_LT, 1, &on_counter_complete, cpending);
                    continue;  // this kernel packet is fully handled
                }
                pmc_session_destroy(pmc);  // signal alloc failed; run the kernel plain
            }
        }

        // No counters (or PMC setup failed): forward the kernel, then do Step 6b
        // TIMING only when a KERNEL_DISPATCH record is actually wanted.
        out.push_back(in[i]);
        if(!want_records) continue;

        const auto* kd         = reinterpret_cast<const hsa_kernel_dispatch_packet_t*>(&in[i]);
        const auto  app_signal = kd->completion_signal;

        // Our proxy completion signal: 1 now, GPU drives it to 0 on kernel finish.
        auto prof_signal = hsa_signal_t{};
        if(saved_hsa_signal_create(1, 0, nullptr, &prof_signal) != HSA_STATUS_SUCCESS) continue;

        // Redirect the OUTPUT kernel packet to complete our signal instead.
        reinterpret_cast<hsa_kernel_dispatch_packet_t*>(&out.back())->completion_signal =
            prof_signal;

        auto* pending                    = new dispatch_pending_t{};
        pending->agent                   = qctx->agent;
        pending->signal                  = prof_signal;
        pending->thread_id               = static_cast<rocprofiler_thread_id_t>(syscall(SYS_gettid));
        pending->info.size               = sizeof(pending->info);
        pending->info.dispatch_id        = dispatch_id;
        pending->info.private_segment_size = kd->private_segment_size;
        pending->info.group_segment_size   = kd->group_segment_size;
        pending->info.workgroup_size = rocprofiler_dim3_t{static_cast<uint32_t>(kd->workgroup_size_x),
                                                          static_cast<uint32_t>(kd->workgroup_size_y),
                                                          static_cast<uint32_t>(kd->workgroup_size_z)};
        pending->info.grid_size = rocprofiler_dim3_t{kd->grid_size_x, kd->grid_size_y, kd->grid_size_z};

        // Arm the one-shot completion handler on our signal (fires when it < 1).
        if(saved_async_handler != nullptr)
            saved_async_handler(prof_signal, HSA_SIGNAL_CONDITION_LT, 1, &on_dispatch_complete,
                                pending);

        // Append a barrier-AND that waits on our signal and completes the app's
        // ORIGINAL signal, so the application's own wait still observes the kernel.
        auto barrier   = hsa_barrier_and_packet_t{};
        barrier.header = static_cast<uint16_t>(
            (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
            (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        barrier.dep_signal[0]     = prof_signal;
        barrier.completion_signal = app_signal;

        auto slot = aql_packet_t{};
        std::memcpy(&slot, &barrier, sizeof(barrier));
        out.push_back(slot);
    }

    writer(out.data(), out.size());
}

// Build an intercept queue (instead of a plain one), enable dispatch profiling on
// it, and register our packet writer. Same argument list as hsa_queue_create.
hsa_status_t
create_intercept_queue(hsa_agent_t        agent,
                       uint32_t           size,
                       hsa_queue_type32_t type,
                       void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                       void*         cb_data,
                       uint32_t      private_segment_size,
                       uint32_t      group_segment_size,
                       hsa_queue_t** queue)
{
    auto st = saved_intercept_create(
        agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);
    if(st != HSA_STATUS_SUCCESS || queue == nullptr || *queue == nullptr) return st;

    if(saved_set_profiler_enabled != nullptr) saved_set_profiler_enabled(*queue, 1);

    auto* qctx = new queue_ctx_t{agent};  // lives for the program (queues not torn down)
    if(saved_intercept_register != nullptr) saved_intercept_register(*queue, &packet_writer, qctx);

    fprintf(stderr, "[engine] created intercept queue %p (profiling on)\n",
            reinterpret_cast<void*>(*queue));
    return st;
}

// The slot we install over CoreApiTable::hsa_queue_create_fn. Signature must match
// hsa_queue_create (hsa.h:2431).
hsa_status_t
hsa_queue_create_wrapper(hsa_agent_t        agent,
                         uint32_t           size,
                         hsa_queue_type32_t type,
                         void (*callback)(hsa_status_t status, hsa_queue_t* source, void* data),
                         void*         cb_data,
                         uint32_t      private_segment_size,
                         uint32_t      group_segment_size,
                         hsa_queue_t** queue)
{
    auto window = std::unique_lock<std::mutex>{replay_submission_mutex(), std::defer_lock};
    if(find_kernel_replay_service() != nullptr)
    {
        if(tl_replay_submission)
        {
            fprintf(stderr, "[engine] kernel-replay: callback created a queue; aborting\n");
            std::abort();
        }
        window.lock();
    }
    // Fast path: if nobody wants kernel-dispatch records OR counters, hand back a
    // plain queue with zero interception overhead. Tools start their context in
    // tool_init, which runs before the app creates queues, so the gate is decided.
    if(!kernel_dispatch_needs_intercept() || saved_intercept_create == nullptr)
        return saved_hsa_queue_create(
            agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);

    auto status = create_intercept_queue(
        agent, size, type, callback, cb_data, private_segment_size, group_segment_size, queue);
    if(status == HSA_STATUS_SUCCESS && queue != nullptr && *queue != nullptr)
        ++replay_queue_count();
    return status;
}

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
// Modern HIP uses descriptors, not hsa_queue_create. Create the InterceptQueue
// directly: creating and destroying a plain queue here can deadlock HIP teardown
// (ROCm/rocm-systems#15991). Preserve per-descriptor partial success.
hsa_status_t
hsa_amd_queue_create_wrapper(hsa_agent_t agent, hsa_amd_queue_create_desc_t* descs,
                             uint32_t count)
{
    if(!kernel_dispatch_needs_intercept() || saved_intercept_create == nullptr)
        return saved_amd_queue_create(agent, descs, count);
    if(descs == nullptr || count == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto window = std::unique_lock<std::mutex>{replay_submission_mutex(), std::defer_lock};
    if(find_kernel_replay_service() != nullptr)
    {
        if(tl_replay_submission)
        {
            fprintf(stderr, "[engine] kernel-replay: callback created a queue; aborting\n");
            std::abort();
        }
        window.lock();
    }

    auto first_error = HSA_STATUS_SUCCESS;
    for(uint32_t i = 0; i < count; ++i)
    {
        auto& desc = descs[i];
        desc.queue = nullptr;
        auto status = HSA_STATUS_SUCCESS;
        if(desc.engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE)
        {
            status = saved_amd_queue_create(agent, &desc, 1);
        }
        else
        {
            const auto zero = [](const auto& bytes) {
                return std::all_of(std::begin(bytes), std::end(bytes),
                                   [](auto value) { return value == 0; });
            };
            const auto& compute = desc.engine.compute;
            const auto size = desc.queue_size_bytes;
            constexpr auto supported_flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF |
                                             HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;
            if(desc.version != HSA_AMD_QUEUE_CREATE_DESC_VERSION || size < 64 ||
               (size & (size - 1)) != 0 || (desc.flags & ~supported_flags) != 0 ||
               desc.traffic_class != 0 || !zero(desc.reserved_header) ||
               !zero(desc.reserved) || !zero(compute.reserved))
                status = HSA_STATUS_ERROR_INVALID_ARGUMENT;
            else if(desc.priority != HSA_AMD_QUEUE_PRIORITY_NORMAL || compute.cu_mask_count != 0)
            {
                fprintf(stderr, "[engine] descriptor queue: priority/CU masks unsupported by lite\n");
                status = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
            }
            else
            {
                if(desc.flags != 0)
                    fprintf(stderr, "[engine] descriptor queue: using system-memory intercept ring\n");
                status = create_intercept_queue(agent, size / 64, compute.type,
                                                desc.callback, desc.callback_data,
                                                compute.private_segment_size, UINT32_MAX,
                                                &desc.queue);
                if(status == HSA_STATUS_SUCCESS) desc.flags = HSA_AMD_QUEUE_CREATE_SYSTEM_MEM;
            }
        }
        if(desc.queue != nullptr) ++replay_queue_count();
        if(first_error == HSA_STATUS_SUCCESS && status != HSA_STATUS_SUCCESS) first_error = status;
    }
    return first_error;
}
#endif
}  // namespace

void
install_kernel_dispatch_wrappers(void* hsa_api_table)
{
    if(hsa_api_table == nullptr) return;

    auto* root = static_cast<HsaApiTable*>(hsa_api_table);
    auto* core = root->core_;
    auto* amd  = root->amd_ext_;
    if(core == nullptr || amd == nullptr)
    {
        fprintf(stderr,
                "[engine] hsa root missing core_/amd_ext_; kernel-dispatch tracing disabled\n");
        return;
    }

    // ABI-forward-compat guard (minor_id carries sizeof(sub-table)): the highest
    // amd_ext field we touch is hsa_amd_queue_intercept_register_fn, so guarding on
    // it covers every earlier amd_ext slot too.
    if(offsetof(AmdExtTable, hsa_amd_queue_intercept_register_fn) +
           sizeof(amd->hsa_amd_queue_intercept_register_fn) > amd->version.minor_id)
    {
        fprintf(stderr, "[engine] amd_ext table too small for queue-intercept; disabled\n");
        return;
    }
    saved_intercept_create     = amd->hsa_amd_queue_intercept_create_fn;
    saved_intercept_register   = amd->hsa_amd_queue_intercept_register_fn;
    saved_set_profiler_enabled = amd->hsa_amd_profiling_set_profiler_enabled_fn;
    saved_get_dispatch_time    = amd->hsa_amd_profiling_get_dispatch_time_fn;
    saved_async_handler        = amd->hsa_amd_signal_async_handler_fn;

    // Guard on the highest core field we touch (hsa_queue_create_fn is well past
    // hsa_signal_create_fn, so it dominates).
    if(offsetof(CoreApiTable, hsa_queue_create_fn) +
           sizeof(core->hsa_queue_create_fn) > core->version.minor_id)
    {
        fprintf(stderr, "[engine] hsa core table too small for hsa_queue_create; disabled\n");
        return;
    }
    saved_hsa_signal_create   = core->hsa_signal_create_fn;
    saved_hsa_queue_create    = core->hsa_queue_create_fn;
    // Step 9b: both sit below hsa_queue_create_fn in the table, so the guard above
    // already covers them.
    saved_hsa_signal_wait     = core->hsa_signal_wait_scacquire_fn;
    saved_hsa_signal_destroy  = core->hsa_signal_destroy_fn;
    core->hsa_queue_create_fn = &hsa_queue_create_wrapper;
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
    if(offsetof(AmdExtTable, hsa_amd_queue_create_fn) +
           sizeof(amd->hsa_amd_queue_create_fn) <= amd->version.minor_id &&
       amd->hsa_amd_queue_create_fn != nullptr)
    {
        saved_amd_queue_create = amd->hsa_amd_queue_create_fn;
        amd->hsa_amd_queue_create_fn = &hsa_amd_queue_create_wrapper;
    }
#endif

    fprintf(stderr,
            "[engine] installed hsa_queue_create wrapper (orig=%p) for kernel-dispatch tracing\n",
            reinterpret_cast<void*>(saved_hsa_queue_create));
}
}  // namespace light_engine
