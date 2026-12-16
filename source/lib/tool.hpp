#pragma once

#include <rocprofiler-sdk/fwd.h>           // rocprofiler_context_id_t, rocprofiler_buffer_id_t
#include <rocprofiler-sdk/registration.h>  // rocprofiler_client_id_t, *_finalize_t

#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rocprofiler_lite
{
enum class mode_t
{
    none = 0,
    hip_trace,
    kernel_trace,
    counter_collection,
    kernel_replay,
};

// The single blob of tool state. Heap-allocated in rocprofiler_configure,
// carried through the SDK as rocprofiler_tool_configure_result_t.tool_data,
// delivered to tool_init and tool_fini, and deleted once in tool_fini.
struct tool_data_t
{
    mode_t                        mode        = mode_t::none;
    std::string                   output_path = {};
    rocprofiler_client_id_t*      client_id   = nullptr;  // borrowed (SDK owns it)
    rocprofiler_client_finalize_t fini_func   = nullptr;  // stored; not called yet
    rocprofiler_context_id_t      context     = {};       // handle == 0 => not created
    rocprofiler_buffer_id_t       buffer      = {};       // hip-trace records land here
    rocprofiler_buffer_id_t       kernel_buffer = {};     // kernel-dispatch records land here
    rocprofiler_buffer_id_t       counter_buffer = {};    // counter-collection records land here
    std::ofstream                 output_file = {};       // active-mode CSV sink
    // kernel_id -> name, built from code-object symbol-register callbacks and
    // read from the async dispatch callback (both guarded by mutex).
    std::unordered_map<uint64_t, std::string> kernel_names = {};
    // counter-collection state (all built at setup, before start_context):
    std::vector<std::string> counters = {};  // requested counter names
    // agent handle -> the counter config to apply for dispatches on that agent
    std::unordered_map<uint64_t, rocprofiler_counter_config_id_t> agent_configs = {};
    // counter id handle -> counter name, for labeling value records
    std::unordered_map<uint64_t, std::string> counter_names = {};
    // kernel-replay state. replay_configs is built at setup (before
    // start_context) and read-only afterwards: config k is collected on pass k.
    std::vector<rocprofiler_counter_config_id_t> replay_configs = {};
    // dispatch id -> DISPATCH_HEADER records seen so far (== passes delivered)
    std::unordered_map<uint64_t, uint64_t> replay_headers_seen = {};
    // (agent, dispatch id, pass, counter name) -> value summed over instances
    std::map<std::tuple<uint64_t, uint64_t, uint64_t, std::string>, double> replay_values = {};
    std::mutex                    mutex       = {};
};

// signature must match rocprofiler_tool_initialize_t: int(*)(rocprofiler_client_finalize_t, void*)
int
tool_init(rocprofiler_client_finalize_t fini_func, void* tool_data);

// signature must match rocprofiler_tool_finalize_t: void(*)(void*)
void
tool_fini(void* tool_data);

// per-mode service setup (Step 3 fills in hip_trace; Steps 4/5 the rest)
void
setup_hip_trace(tool_data_t& data);
void
setup_kernel_trace(tool_data_t& data);
void
setup_counter_collection(tool_data_t& data);
void
setup_kernel_replay(tool_data_t& data);

// per-mode finalize: flush records + close output. Called from tool_fini.
void
finalize_hip_trace(tool_data_t& data);
void
finalize_kernel_trace(tool_data_t& data);
void
finalize_counter_collection(tool_data_t& data);
void
finalize_kernel_replay(tool_data_t& data);
}  // namespace rocprofiler_lite
