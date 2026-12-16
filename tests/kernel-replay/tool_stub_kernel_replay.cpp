// Step 9 verification tool: the smallest tool that drives KERNEL REPLAY.
//
// It asks the engine to run every kernel dispatch three times and collects a
// different counter config on each pass:
//
//     pass 0: SQ_WAVES     pass 1: GRBM_COUNT     pass 2: SQ_WAVES (again)
//
// Passes 0 and 2 collect the same counter on purpose. SQ_WAVES counts the waves
// the kernel launched, which depends only on the kernel and its launch geometry,
// so two passes of one dispatch must report the same value. The stub checks that
// and prints it as waves_repeat=1. (GRBM_COUNT counts clock cycles and is NOT
// expected to repeat.)
//
// How the three pieces fit together (the same shape rocprofv3 uses):
//   - KERNEL_REPLAY callback, CONFIG phase-enter: hand back replay_pass_count;
//   - KERNEL_REPLAY callback, PASS phase-enter: remember which pass is running;
//   - dispatch-counting callback: return the counter config for THAT pass.
//
// For each replayed dispatch it prints one summary line at CONFIG phase-exit. HIP
// runs small kernels of its own for hipMemcpy and those are replayed as well, so
// the line carries the dispatch's grid size and the CTest matches the app's
// kernel by it.

#include <rocprofiler-sdk/agent.h>
#include <rocprofiler-sdk/buffer.h>
#include <rocprofiler-sdk/callback_tracing.h>
#include <rocprofiler-sdk/context.h>
#include <rocprofiler-sdk/counter_config.h>
#include <rocprofiler-sdk/counters.h>
#include <rocprofiler-sdk/dispatch_counting_service.h>
#include <rocprofiler-sdk/experimental/kernel_replay.h>
#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/registration.h>
#include <rocprofiler-sdk/rocprofiler.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
int tool_data_value = 9001;

// The counter collected on each pass. One config per entry, built in tool_init.
constexpr const char* k_pass_counters[] = {"SQ_WAVES", "GRBM_COUNT", "SQ_WAVES"};
constexpr auto        k_num_passes      = sizeof(k_pass_counters) / sizeof(k_pass_counters[0]);

rocprofiler_counter_config_id_t g_pass_configs[k_num_passes] = {};

// Set at PASS phase-enter, read by the dispatch-counting callback. Both run on the
// thread that submitted the kernel, so a thread_local is enough.
thread_local uint64_t tl_current_pass = 0;

// What the stub saw for the dispatch currently being replayed. Replay runs one
// dispatch at a time on the submitting thread and the buffer below flushes on
// every record (watermark 1), so plain globals are enough here.
struct replay_seen_t
{
    uint64_t            pass_enter = 0;
    uint64_t            pass_exit  = 0;
    uint64_t            headers    = 0;   // DISPATCH_HEADER records == passes that delivered
    // SQ_WAVES summed per pass. The engine reports one VALUE record per hardware
    // instance of a counter, so a pass delivers several SQ_WAVES values.
    std::vector<double> waves      = std::vector<double>(k_num_passes, 0.0);
};
replay_seen_t g_seen = {};

rocprofiler_status_t
query_agents_cb(rocprofiler_agent_version_t /*version*/,
                const void** agents,
                size_t       num_agents,
                void*        user_data)
{
    auto* out = static_cast<std::vector<rocprofiler_agent_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_agents; ++i)
    {
        const auto* agent = static_cast<const rocprofiler_agent_v0_t*>(agents[i]);
        if(agent->type == ROCPROFILER_AGENT_TYPE_GPU) out->push_back(agent->id);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// Collect name -> counter id for every counter the agent offers.
rocprofiler_status_t
supported_counters_cb(rocprofiler_agent_id_t /*agent_id*/,
                      rocprofiler_counter_id_t* counters,
                      size_t                    num_counters,
                      void*                     user_data)
{
    auto* by_name = static_cast<std::unordered_map<std::string, rocprofiler_counter_id_t>*>(user_data);
    for(auto i = size_t{0}; i < num_counters; ++i)
    {
        auto info = rocprofiler_counter_info_v0_t{};
        auto st =
            rocprofiler_query_counter_info(counters[i], ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
        if(st != ROCPROFILER_STATUS_SUCCESS || info.name == nullptr) continue;
        by_name->emplace(info.name, counters[i]);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

// Which counters for this dispatch? Inside a replay the answer depends on the pass.
void
dispatch_config_cb(rocprofiler_dispatch_counting_service_data_t /*dispatch_data*/,
                   rocprofiler_counter_config_id_t* config,
                   rocprofiler_user_data_t* /*user_data*/,
                   void* /*callback_data_args*/)
{
    if(config != nullptr) *config = g_pass_configs[tl_current_pass % k_num_passes];
}

uint64_t
replay_pass_count_cb(rocprofiler_kernel_dispatch_info_t /*dispatch_info*/,
                     rocprofiler_user_data_t /*user_data*/)
{
    return k_num_passes;
}

void
kernel_replay_cb(rocprofiler_callback_tracing_record_t record,
                 rocprofiler_user_data_t* /*user_data*/,
                 void* /*callback_data*/)
{
    if(record.kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return;
    auto* payload = static_cast<rocprofiler_callback_tracing_kernel_replay_data_t*>(record.payload);

    if(record.operation == ROCPROFILER_KERNEL_REPLAY_CONFIG)
    {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
        {
            g_seen                     = replay_seen_t{};
            payload->replay_pass_count = &replay_pass_count_cb;
        }
        else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
        {
            const bool waves_repeat = g_seen.waves[0] > 0 && g_seen.waves[0] == g_seen.waves[2];
            fprintf(stderr,
                    "[tool-stub-kr] replay dispatch=%lu grid=%u passes=%zu enter=%lu exit=%lu "
                    "records=%lu waves=%.0f/%.0f waves_repeat=%d\n",
                    payload->dispatch_info.dispatch_id,
                    payload->dispatch_info.grid_size.x,
                    k_num_passes,
                    g_seen.pass_enter,
                    g_seen.pass_exit,
                    g_seen.headers,
                    g_seen.waves[0],
                    g_seen.waves[2],
                    waves_repeat ? 1 : 0);
            tl_current_pass = 0;
        }
    }
    else if(record.operation == ROCPROFILER_KERNEL_REPLAY_PASS)
    {
        if(record.phase == ROCPROFILER_CALLBACK_PHASE_ENTER)
        {
            tl_current_pass = payload->current_pass;
            ++g_seen.pass_enter;
        }
        else if(record.phase == ROCPROFILER_CALLBACK_PHASE_EXIT)
        {
            ++g_seen.pass_exit;
        }
    }
}

// The engine emits one DISPATCH_HEADER and then the VALUE records for each pass,
// in pass order, so the pass a record belongs to is the number of headers seen
// for this dispatch minus one.
void
counter_buffer_cb(rocprofiler_context_id_t /*context*/,
                  rocprofiler_buffer_id_t /*buffer_id*/,
                  rocprofiler_record_header_t** headers,
                  size_t                        num_headers,
                  void* /*user_data*/,
                  uint64_t /*drop_count*/)
{
    for(auto i = size_t{0}; i < num_headers; ++i)
    {
        auto* hdr = headers[i];
        if(hdr == nullptr || hdr->category != ROCPROFILER_BUFFER_CATEGORY_COUNTERS) continue;

        if(hdr->kind == ROCPROFILER_COUNTER_RECORD_PROFILE_COUNTING_DISPATCH_HEADER)
        {
            ++g_seen.headers;
        }
        else if(hdr->kind == ROCPROFILER_COUNTER_RECORD_VALUE)
        {
            auto* rec        = static_cast<rocprofiler_counter_record_t*>(hdr->payload);
            auto  counter_id = rocprofiler_counter_id_t{};
            rocprofiler_query_record_counter_id(rec->id, &counter_id);

            auto info = rocprofiler_counter_info_v0_t{};
            auto st =
                rocprofiler_query_counter_info(counter_id, ROCPROFILER_COUNTER_INFO_VERSION_0, &info);
            const char* name = (st == ROCPROFILER_STATUS_SUCCESS && info.name != nullptr) ? info.name : "?";

            const auto pass = (g_seen.headers > 0) ? g_seen.headers - 1 : 0;
            if(std::strcmp(name, "SQ_WAVES") == 0 && pass < k_num_passes)
                g_seen.waves[pass] += rec->counter_value;
            fprintf(stderr,
                    "[tool-stub-kr] dispatch=%lu pass=%lu %s=%.0f\n",
                    rec->dispatch_id,
                    pass,
                    name,
                    rec->counter_value);
        }
    }
}

int
tool_init(rocprofiler_client_finalize_t /*fini*/, void* /*tool_data*/)
{
    auto ctx = rocprofiler_context_id_t{0};
    if(rocprofiler_create_context(&ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    auto agents = std::vector<rocprofiler_agent_id_t>{};
    auto st     = rocprofiler_query_available_agents(
        ROCPROFILER_AGENT_INFO_VERSION_0, query_agents_cb, sizeof(rocprofiler_agent_v0_t), &agents);
    if(st != ROCPROFILER_STATUS_SUCCESS || agents.empty()) return -1;

    // One counter config per pass, on the (single) GPU agent.
    auto by_name = std::unordered_map<std::string, rocprofiler_counter_id_t>{};
    rocprofiler_iterate_agent_supported_counters(agents.front(), supported_counters_cb, &by_name);
    for(auto pass = size_t{0}; pass < k_num_passes; ++pass)
    {
        auto itr = by_name.find(k_pass_counters[pass]);
        if(itr == by_name.end()) return -1;
        st = rocprofiler_create_counter_config(agents.front(), &itr->second, 1, &g_pass_configs[pass]);
        if(st != ROCPROFILER_STATUS_SUCCESS) return -1;
    }

    // Watermark 1: every record is delivered as soon as it is emitted, so the
    // CONFIG phase-exit summary already has all of this dispatch's records.
    auto buf = rocprofiler_buffer_id_t{0};
    st       = rocprofiler_create_buffer(
        ctx, 8192, 1, ROCPROFILER_BUFFER_POLICY_LOSSLESS, counter_buffer_cb, nullptr, &buf);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_buffer_dispatch_counting_service(ctx, buf, dispatch_config_cb, nullptr);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    st = rocprofiler_configure_callback_tracing_service(
        ctx, ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY, nullptr, 0, kernel_replay_cb, nullptr);
    if(st != ROCPROFILER_STATUS_SUCCESS) return -1;

    // Kernel replay allows one subscriber in the whole process: a second context
    // asking for it must be refused.
    auto other = rocprofiler_context_id_t{0};
    if(rocprofiler_create_context(&other) != ROCPROFILER_STATUS_SUCCESS) return -1;
    st = rocprofiler_configure_callback_tracing_service(
        other, ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY, nullptr, 0, kernel_replay_cb, nullptr);
    fprintf(stderr,
            "[tool-stub-kr] second subscriber refused=%d\n",
            (st == ROCPROFILER_STATUS_ERROR_SERVICE_ALREADY_CONFIGURED) ? 1 : 0);

    if(rocprofiler_start_context(ctx) != ROCPROFILER_STATUS_SUCCESS) return -1;

    fprintf(stderr, "[tool-stub-kr] setup ok passes=%zu\n", k_num_passes);
    return 0;
}

void
tool_fini(void* /*tool_data*/)
{}
}  // namespace

extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    client_id->name = "tool-stub-kernel-replay";
    fprintf(stderr,
            "[tool-stub-kr] configure: v%u (%s) priority=%u\n",
            version,
            runtime_version,
            priority);

    static auto cfg = rocprofiler_tool_configure_result_t{
        sizeof(rocprofiler_tool_configure_result_t), &tool_init, &tool_fini, &tool_data_value};
    return &cfg;
}
