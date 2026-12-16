// Tool side of kernel replay (--mode kernel-replay).
//
// counter-collection asks for one counter config per dispatch, so it can only
// collect what fits in a single run of the kernel. This mode asks the engine to
// run every kernel once PER REQUESTED COUNTER and collects one counter on each
// pass. The application still sees each kernel run once.
//
// Three callbacks do the work, the same split rocprofv3 uses:
//   kernel_replay_callback   CONFIG phase-enter: hand back replay_pass_count.
//                            PASS phase-enter: remember which pass is running.
//   dispatch_config_callback return the counter config for the running pass.
//   counter_buffer_callback  attribute each record to its pass and add it up.
//
// One counter per pass keeps the example easy to follow with the engine's
// two-counter catalog. A real tool packs as many counters into a pass as the
// hardware can count at once and replays only when they do not all fit.

#include "csv_writer.hpp"
#include "tool.hpp"

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/experimental/kernel_replay.h>

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

extern "C" const char*
rocprofiler_get_status_string(rocprofiler_status_t status);

namespace rocprofiler_lite
{
namespace
{
// CSV column order for kernel_replay.csv: one row per counter per pass per
// dispatch. Counter_Value is the sum over the counter's hardware instances.
constexpr const char* k_replay_header[] = {
    "Agent_Id", "Dispatch_Id", "Replay_Pass", "Counter_Name", "Counter_Value"};

// The pass the engine is about to run on this thread. Written at PASS
// phase-enter, read by dispatch_config_callback; both run on the thread that
// submitted the kernel. Stays 0 outside a replay.
thread_local uint64_t tl_current_pass = 0;

// ------------------------------------------------------------------ setup-time

rocprofiler_status_t
query_agents_callback(rocprofiler_agent_version_t /*version*/,
                      const void** agents,
                      size_t       num_agents,
                      void*        user_data)
{
    auto* out = static_cast<std::vector<rocprofiler_agent_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_agents; ++i)
    {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if(agent->type == ROCPROFILER_AGENT_TYPE_GPU) out->emplace_back(agent->id);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// Record id -> name for every counter the agent offers. user_data is the tool data.
rocprofiler_status_t
available_counters_callback(rocprofiler_agent_id_t /*agent_id*/,
                            rocprofiler_counter_id_t* counters,
                            size_t                    num_counters,
                            void*                     user_data)
{
    auto* data = static_cast<tool_data_t*>(user_data);
    for(auto i = size_t{0}; i < num_counters; ++i)
    {
        auto info = rocprofiler_counter_info_v0_t{};
        auto status =
            rocprofiler_query_counter_info(counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        if(status != ROCPROFILER_STATUS_SUCCESS || info.name == nullptr) continue;
        data->counter_names[counters[i].handle] = info.name;
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// ------------------------------------------------------------------- run-time

// How many times should this dispatch run? Once per pass config. The SDK gives
// this callback no callback_data argument, so CONFIG phase-enter parks the tool
// data in user_data and it comes back here. Returning 1 means "do not replay".
uint64_t
replay_pass_count_callback(rocprofiler_kernel_dispatch_info_t /*dispatch_info*/,
                           rocprofiler_user_data_t user_data)
{
    const auto* data = static_cast<const tool_data_t*>(user_data.ptr);
    if(data == nullptr || data->replay_configs.empty()) return 1;
    return data->replay_configs.size();
}

// SYNCHRONOUS replay callback, on the thread that submitted the kernel.
void
kernel_replay_callback(rocprofiler_callback_tracing_record_t record,
                       rocprofiler_user_data_t*              user_data,
                       void*                                 callback_data)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return;
    auto* payload = static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);
    if(payload == nullptr) return;

    if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG)
    {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
        {
            user_data->ptr             = callback_data;
            payload->replay_pass_count = &replay_pass_count_callback;
        }
        else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
        {
            tl_current_pass = 0;
        }
    }
    else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS &&
            record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
    {
        tl_current_pass = payload->current_pass;
    }
}

// SYNCHRONOUS per-dispatch config selection. Inside a replay the engine calls
// this once per pass, right after PASS phase-enter, so the answer is the config
// for that pass. replay_configs is built at setup and never changes afterwards.
void
dispatch_config_callback(rocprofiler_dispatch_counting_service_data_t /*dispatch_data*/,
                         rocprofiler_counter_config_id_t* config,
                         rocprofiler_user_data_t* /*user_data*/,
                         void* callback_data_args)
{
    const auto* data = static_cast<const tool_data_t*>(callback_data_args);
    if(data->replay_configs.empty()) return;  // *config keeps handle 0 (collect nothing)
    *config = data->replay_configs[tl_current_pass % data->replay_configs.size()];
}

// ASYNC buffered counter records. The engine emits, for each pass in order, one
// DISPATCH_HEADER followed by that pass's VALUE records, all with the dispatch's
// single dispatch_id. So the pass a VALUE belongs to is the number of headers
// seen so far for its dispatch, minus one. That count lives in the tool data
// because a header and its values can arrive in different flushes.
void
counter_buffer_callback(rocprofiler_context_id_t /*context*/,
                        rocprofiler_buffer_id_t /*buffer_id*/,
                        rocprofiler_record_header_t** headers,
                        size_t                        num_headers,
                        void*                         user_data,
                        uint64_t                      drop_count)
{
    auto* data = static_cast<tool_data_t*>(user_data);
    if(drop_count != 0)
        fprintf(stderr, "[rocprofiler-lite] kernel-replay: dropped %lu records\n", drop_count);

    auto lk = std::lock_guard<std::mutex>{data->mutex};

    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr) continue;
        if(hdr->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS) continue;

        if(hdr->kind == ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER)
        {
            auto* rec =
                static_cast<rocprofiler_dispatch_counting_service_record_t*>(hdr->payload);
            ++data->replay_headers_seen[rec->dispatch_info.dispatch_id];
        }
        else if(hdr->kind == ROCPROFILER_COUNTER_RECORD_VALUE)
        {
            auto* rec = static_cast<rocprofiler_counter_record_t*>(hdr->payload);

            auto counter_id = rocprofiler_counter_id_t{};
            rocprofiler_query_record_counter_id(rec->id, &counter_id);
            auto        cn_it = data->counter_names.find(counter_id.handle);
            std::string cname = (cn_it != data->counter_names.end()) ? cn_it->second : "";

            const auto seen = data->replay_headers_seen[rec->dispatch_id];
            const auto pass = (seen > 0) ? seen - 1 : 0;

            // The engine reports one VALUE per hardware instance of a counter; add
            // them up so the CSV has one number per counter per pass.
            data->replay_values[{rec->agent_id.handle, rec->dispatch_id, pass, cname}] +=
                rec->counter_value;
        }
    }
}
}  // namespace

void
setup_kernel_replay(tool_data_t& data)
{
    auto ec = std::error_code{};
    std::filesystem::create_directories(data.output_path, ec);

    auto path = data.output_path + "/kernel_replay.csv";
    data.output_file.open(path, std::ios::out | std::ios::trunc);
    if(!data.output_file.is_open())
    {
        fprintf(stderr, "[rocprofiler-lite] kernel-replay: cannot open %s\n", path.c_str());
        return;
    }
    write_csv_row(data.output_file,
                  std::vector<std::string>{std::begin(k_replay_header), std::end(k_replay_header)});

    auto agents = std::vector<rocprofiler_agent_id_t>{};
    auto status = rocprofiler_query_available_agents(ROCPROFILER_AGENT_INFO_VERSION_0,
                                                     query_agents_callback,
                                                     sizeof(rocprofiler_agent_v0_t),
                                                     &agents);
    if(status != ROCPROFILER_STATUS_SUCCESS || agents.empty())
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-replay: no GPU agent (%s)\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // One counter config per requested counter, in the order requested: config k
    // is collected on pass k. The engine is single-GPU, so use the first agent.
    const auto agent = agents.front();
    rocprofiler_iterate_agent_supported_counters(agent, available_counters_callback, &data);
    for(const auto& want : data.counters)
    {
        auto counter = rocprofiler_counter_id_t{};
        auto found   = false;
        for(const auto& [handle, name] : data.counter_names)
        {
            if(name != want) continue;
            counter.handle = handle;
            found          = true;
            break;
        }
        if(!found)
        {
            fprintf(stderr,
                    "[rocprofiler-lite] kernel-replay: counter %s not offered; skipped\n",
                    want.c_str());
            continue;
        }

        auto config = rocprofiler_counter_config_id_t{};
        status      = rocprofiler_create_counter_config(agent, &counter, 1, &config);
        if(status != ROCPROFILER_STATUS_SUCCESS)
        {
            fprintf(stderr,
                    "[rocprofiler-lite] kernel-replay: create_counter_config(%s) failed: %s\n",
                    want.c_str(),
                    rocprofiler_get_status_string(status));
            continue;
        }
        data.replay_configs.emplace_back(config);
    }

    constexpr auto k_buffer_size = size_t{64 * 1024};
    constexpr auto k_watermark   = size_t{32 * 1024};
    status                       = rocprofiler_create_buffer(data.context,
                                       k_buffer_size,
                                       k_watermark,
                                       ROCPROFILER_BUFFER_POLICY_LOSSLESS,
                                       counter_buffer_callback,
                                       &data,
                                       &data.counter_buffer);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-replay: create_buffer failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    status = rocprofiler_configure_buffer_dispatch_counting_service(
        data.context, data.counter_buffer, dispatch_config_callback, &data);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-replay: configure dispatch counting failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    // The replay subscription itself. Only one context per process may hold it.
    status = rocprofiler_configure_callback_tracing_service(data.context,
                                                            ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY,
                                                            nullptr,
                                                            0,
                                                            kernel_replay_callback,
                                                            &data);
    if(status != ROCPROFILER_STATUS_SUCCESS)
    {
        fprintf(stderr,
                "[rocprofiler-lite] kernel-replay: configure kernel replay failed: %s\n",
                rocprofiler_get_status_string(status));
        return;
    }

    printf("[rocprofiler-lite] mode=kernel-replay: passes_per_dispatch=%zu -> %s\n",
           data.replay_configs.size(),
           path.c_str());
}

void
finalize_kernel_replay(tool_data_t& data)
{
    if(data.counter_buffer.handle != 0)
    {
        auto status = rocprofiler_flush_buffer(data.counter_buffer);
        if(status != ROCPROFILER_STATUS_SUCCESS &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_BUSY &&
           status != ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND)
            fprintf(stderr,
                    "[rocprofiler-lite] kernel-replay: flush_buffer: %s\n",
                    rocprofiler_get_status_string(status));
    }

    auto lk = std::lock_guard<std::mutex>{data.mutex};

    for(const auto& config : data.replay_configs)
        rocprofiler_destroy_counter_config(config);
    data.replay_configs.clear();

    if(data.output_file.is_open())
    {
        // replay_values is an ordered map keyed (agent, dispatch, pass, counter),
        // so rows come out grouped by dispatch and then by pass.
        for(const auto& [key, value] : data.replay_values)
        {
            const auto& [agent, dispatch, pass, name] = key;
            write_csv_row(data.output_file,
                          std::vector<std::string>{std::to_string(agent),
                                                   std::to_string(dispatch),
                                                   std::to_string(pass),
                                                   name,
                                                   std::to_string(value)});
        }
        data.output_file.flush();
        data.output_file.close();
        printf("[rocprofiler-lite] kernel-replay: wrote %s/kernel_replay.csv rows=%zu\n",
               data.output_path.c_str(),
               data.replay_values.size());
    }
}
}  // namespace rocprofiler_lite
