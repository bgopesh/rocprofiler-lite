#include "tool.hpp"

#include <rocprofiler-sdk/context.h>

#include <cstdio>

// Forward-declare instead of including <rocprofiler-sdk/rocprofiler.h>, which
// transitively pulls in agent.h + the full HIP/HSA headers. We only need this
// one function here; it resolves from librocprofiler-sdk.so at link time.
// (Step 3 sets up the HIP headers properly for the hip-trace record types.)
extern "C" const char*
rocprofiler_get_status_string(rocprofiler_status_t status);

namespace rocprofiler_lite
{
int
tool_init(rocprofiler_client_finalize_t fini_func, void* tool_data)
{
    auto* data      = static_cast<tool_data_t*>(tool_data);
    data->fini_func = fini_func;  // stored; NOT invoked in Step 2 (rely on atexit fini)

    auto lk = std::lock_guard<std::mutex>{data->mutex};

    // create the one profiling context (no services attached yet)
    auto status = rocprofiler_create_context(&data->context);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] create_context failed: %s\n",
                rocprofiler_get_status_string(status));
        return -1;  // discard this client's contexts
    }

    // validate: status == 1 means valid (trust the implementation, not the header doc)
    auto valid = int{0};
    rocprofiler_context_is_valid(data->context, &valid);
    printf("[rocprofiler-lite] tool_init: context handle=%lu valid=%d output=%s\n",
           data->context.handle,
           valid,
           data->output_path.c_str());

    // dispatch to the (still-empty) per-mode setup before starting the context
    switch(data->mode)
    {
        case mode_t::hip_trace: setup_hip_trace(*data); break;
        case mode_t::kernel_trace: setup_kernel_trace(*data); break;
        case mode_t::counter_collection: setup_counter_collection(*data); break;
        case mode_t::kernel_replay: setup_kernel_replay(*data); break;
        case mode_t::none:
        default:
            fprintf(stderr,
                    "[rocprofiler-lite] error: invalid or missing ROCPROFILER_LITE_MODE "
                    "(expected hip-trace|kernel-trace|counter-collection|kernel-replay)\n");
            return -1;  // discard this client's contexts
    }

    // starting a context with zero services is legal and a no-op
    status = rocprofiler_start_context(data->context);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] start_context failed: %s\n",
                rocprofiler_get_status_string(status));
        return -1;
    }

    printf("[rocprofiler-lite] tool_init: context started\n");
    return 0;
}

void
tool_fini(void* tool_data)
{
    auto* data = static_cast<tool_data_t*>(tool_data);

    // NOTE: we deliberately do NOT stop the context here. By the time the SDK's
    // atexit finalization calls tool_fini, it has already stopped and removed
    // all contexts (calling stop_context now yields CONTEXT_NOT_FOUND). The
    // engine owns context teardown; the tool's finalize is only for flushing
    // buffers, writing output (Steps 3-5), and freeing its own state.
    // per-mode finalize: flush records + close output. Takes data->mutex
    // itself, so call it BEFORE we hold the lock below.
    if(data->mode == mode_t::hip_trace) finalize_hip_trace(*data);
    else if(data->mode == mode_t::kernel_trace)
        finalize_kernel_trace(*data);
    else if(data->mode == mode_t::counter_collection)
        finalize_counter_collection(*data);
    else if(data->mode == mode_t::kernel_replay)
        finalize_kernel_replay(*data);

    {
        auto lk = std::lock_guard<std::mutex>{data->mutex};
        printf("[rocprofiler-lite] tool_fini: releasing tool_data\n");
    }  // release mutex before freeing the object that owns it

    delete data;  // frees tool_data exactly once
}
}  // namespace rocprofiler_lite
