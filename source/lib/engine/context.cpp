// light rocprofiler-sdk ENGINE — Step 2: the handful of public SDK symbols a
// tool touches from its rocprofiler_configure / tool-init path.
//
// A real tool (and our stand-in tool_stub.cpp) forward-declares and calls a few
// rocprofiler_* entrypoints while wiring itself up: it creates a context and
// asks whether that context is valid, and it turns status codes into strings for
// its log messages. Those symbols must resolve at load time or dlopen of the
// tool fails. Here we back them with a trivial translation-unit-local registry —
// no services, no threads, just enough bookkeeping to make the calls succeed and
// hand back stable ids. Real context/service wiring is Step 3+.
//
// Everything here is exported because the engine is built with
// rocprofiler_EXPORTS defined, which flips the real headers' ROCPROFILER_API to
// visibility("default") even under -fvisibility=hidden.

#include "context.hpp"

#include <rocprofiler-sdk/buffer_tracing.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <utility>
#include <vector>

namespace
{
// One row per created context. handle is the value the tool sees; 0 is reserved
// for ROCPROFILER_CONTEXT_NONE so the first real context starts at 1. Step 3
// adds callback_services: the set of tracing services a tool configured against
// this context (the light analog of the real context's callback_tracer slot).
struct context_entry_t
{
    uint64_t                                      handle            = 0;
    bool                                          active            = false;
    std::vector<light_engine::callback_service_t> callback_services = {};
    // Step 5: buffered services configured on this context (one per domain).
    std::vector<light_engine::buffered_service_t> buffered_services = {};
    // Step 7: at most one dispatch-counting service per context. A vector keeps
    // the find_active_* pattern uniform (empty => none configured).
    std::vector<light_engine::dispatch_counting_service_t> dispatch_counting_services = {};
};

std::mutex&
registry_mutex()
{
    static auto _mutex = std::mutex{};
    return _mutex;
}

std::vector<context_entry_t>&
registry()
{
    static auto _registry = std::vector<context_entry_t>{};
    return _registry;
}

// Returns a pointer to the entry for a given handle, or nullptr. Caller holds the
// registry mutex.
context_entry_t*
find_entry(uint64_t handle)
{
    for(auto& itr : registry())
    {
        if(itr.handle == handle) return &itr;
    }
    return nullptr;
}

// Minimal enum->name for logging. Only the domains the light engine cares about.
const char*
callback_kind_name(rocprofiler_callback_tracing_kind_t kind)
{
    switch(kind)
    {
        case ROCPROFILER_CALLBACK_TRACING_HIP_RUNTIME_API: return "HIP_RUNTIME_API";
        case ROCPROFILER_CALLBACK_TRACING_HSA_CORE_API: return "HSA_CORE_API";
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_DISPATCH: return "KERNEL_DISPATCH";
        case ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY: return "KERNEL_REPLAY";
        case ROCPROFILER_CALLBACK_TRACING_NONE: return "NONE";
        default: return "OTHER";
    }
}
}  // namespace

extern "C" {

rocprofiler_status_t
rocprofiler_create_context(rocprofiler_context_id_t* context_id)
{
    if(context_id == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto _lock = std::lock_guard<std::mutex>{registry_mutex()};

    auto handle = static_cast<uint64_t>(registry().size() + 1);  // 1-based; 0=NONE
    registry().push_back(context_entry_t{handle, false});

    context_id->handle = handle;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_context_is_valid(rocprofiler_context_id_t context_id, int* status)
{
    if(status == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto _lock = std::lock_guard<std::mutex>{registry_mutex()};

    // impl convention: 1 => valid, 0 => not valid
    *status = (find_entry(context_id.handle) != nullptr) ? 1 : 0;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_context_is_active(rocprofiler_context_id_t context_id, int* status)
{
    if(status == nullptr) return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;

    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    *status = entry->active ? 1 : 0;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_start_context(rocprofiler_context_id_t context_id)
{
    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    entry->active = true;

    // Show what this context now advertises to the intercept path (Step 4/5).
    fprintf(stderr,
            "[engine] start_context handle=%lu callback_services={",
            static_cast<unsigned long>(entry->handle));
    for(auto& svc : entry->callback_services)
        fprintf(stderr, "%s ", callback_kind_name(svc.kind));
    fprintf(stderr, "} buffered_services=%zu\n", entry->buffered_services.size());

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_stop_context(rocprofiler_context_id_t context_id)
{
    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    entry->active = false;
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_configure_callback_tracing_service(rocprofiler_context_id_t               context_id,
                                               rocprofiler_callback_tracing_kind_t    kind,
                                               const rocprofiler_tracing_operation_t* operations,
                                               size_t                            operations_count,
                                               rocprofiler_callback_tracing_cb_t callback,
                                               void*                             callback_args)
{
    // NOTE: the real engine also rejects this outside a tool's initialize() with
    // ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED. We have no init-status gate
    // yet; that check belongs here and is added in Step 8.

    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    // Only one service per kind per context (callback_tracing.h:442-444).
    for(auto& svc : entry->callback_services)
    {
        if(svc.kind == kind) return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;
    }

    // Step 9: kernel replay is stricter. Exactly one context in the whole process
    // may subscribe (experimental/kernel_replay.h): two tools cannot both decide
    // how many times a kernel runs.
    if(kind == ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY)
    {
        for(auto& other : registry())
            for(auto& svc : other.callback_services)
                if(svc.kind == kind) return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;
    }

    auto svc          = light_engine::callback_service_t{};
    svc.kind          = kind;
    svc.callback      = callback;
    svc.callback_data = callback_args;
    // null operations => trace all ops; otherwise copy the requested op ids.
    if(operations != nullptr)
    {
        for(auto i = size_t{0}; i < operations_count; ++i)
            svc.operations.push_back(static_cast<uint32_t>(operations[i]));
    }
    entry->callback_services.push_back(std::move(svc));

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_configure_buffer_tracing_service(rocprofiler_context_id_t               context_id,
                                             rocprofiler_buffer_tracing_kind_t      kind,
                                             const rocprofiler_tracing_operation_t* operations,
                                             size_t                                 operations_count,
                                             rocprofiler_buffer_id_t                buffer_id)
{
    // Same shape as the callback variant, but the tool hands us a buffer_id (the
    // sink) instead of a callback (buffer_tracing.h:604-609). The buffer's own
    // callback is set at rocprofiler_create_buffer time (buffer.cpp).
    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    // One buffered service per kind per context (mirrors the callback rule).
    for(auto& svc : entry->buffered_services)
    {
        if(svc.kind == kind) return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;
    }

    auto svc          = light_engine::buffered_service_t{};
    svc.kind          = kind;
    svc.buffer_handle = buffer_id.handle;
    if(operations != nullptr)
    {
        for(auto i = size_t{0}; i < operations_count; ++i)
            svc.operations.push_back(static_cast<uint32_t>(operations[i]));
    }
    entry->buffered_services.push_back(std::move(svc));

    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_configure_buffer_dispatch_counting_service(
    rocprofiler_context_id_t                   context_id,
    rocprofiler_buffer_id_t                    buffer_id,
    rocprofiler_dispatch_counting_service_cb_t callback,
    void*                                      callback_data_args)
{
    // Same bookkeeping shape as the buffered variant: a buffer sink plus, here, a
    // per-dispatch config-selection callback (dispatch_counting_service.h:133).
    // The actual counter injection/read-back is Step 7b; this only records intent.
    auto _lock  = std::lock_guard<std::mutex>{registry_mutex()};
    auto* entry = find_entry(context_id.handle);
    if(entry == nullptr) return ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND;

    // At most one dispatch-counting service per context.
    if(!entry->dispatch_counting_services.empty())
        return ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED;

    auto svc          = light_engine::dispatch_counting_service_t{};
    svc.buffer_handle = buffer_id.handle;
    // function-pointer -> function-pointer cast (well defined); stored generically
    // so context.hpp stays free of dispatch_counting_service.h.
    svc.callback      = reinterpret_cast<light_engine::dispatch_counting_cb_fn_t>(callback);
    svc.callback_data = callback_data_args;
    entry->dispatch_counting_services.push_back(svc);

    return ROCPROFILER_STATUS_SUCCESS;
}

const char*
rocprofiler_get_status_name(rocprofiler_status_t status)
{
    switch(status)
    {
        case ROCPROFILER_STATUS_SUCCESS: return "ROCPROFILER_STATUS_SUCCESS";
        case ROCPROFILER_STATUS_ERROR: return "ROCPROFILER_STATUS_ERROR";
        case ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND:
            return "ROCPROFILER_STATUS_ERROR_CONTEXT_NOT_FOUND";
        case ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT:
            return "ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT";
        case ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED:
            return "ROCPROFILER_STATUS_ERROR_NOT_IMPLEMENTED";
        case ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED:
            return "ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED";
        case ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND:
            return "ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND";
        default: return "ROCPROFILER_STATUS_<unmapped>";
    }
}

const char*
rocprofiler_get_status_string(rocprofiler_status_t status)
{
    // For the light engine the human message is the same as the enum name.
    return rocprofiler_get_status_name(status);
}
}  // extern "C"

// Engine-internal (C++ linkage): the Step 3 -> Step 4 bridge. Defined here
// because it reads the same TU-local registry the entrypoints above mutate.
namespace light_engine
{
const callback_service_t*
find_active_callback_service(rocprofiler_callback_tracing_kind_t kind)
{
    auto _lock = std::lock_guard<std::mutex>{registry_mutex()};
    for(auto& entry : registry())
    {
        if(!entry.active) continue;
        for(auto& svc : entry.callback_services)
        {
            if(svc.kind == kind) return &svc;
        }
    }
    return nullptr;
}

const buffered_service_t*
find_active_buffered_service(rocprofiler_buffer_tracing_kind_t kind)
{
    auto _lock = std::lock_guard<std::mutex>{registry_mutex()};
    for(auto& entry : registry())
    {
        if(!entry.active) continue;
        for(auto& svc : entry.buffered_services)
        {
            if(svc.kind == kind) return &svc;
        }
    }
    return nullptr;
}

const dispatch_counting_service_t*
find_active_dispatch_counting_service()
{
    auto _lock = std::lock_guard<std::mutex>{registry_mutex()};
    for(auto& entry : registry())
    {
        if(!entry.active) continue;
        if(!entry.dispatch_counting_services.empty())
            return &entry.dispatch_counting_services.front();
    }
    return nullptr;
}
}  // namespace light_engine
