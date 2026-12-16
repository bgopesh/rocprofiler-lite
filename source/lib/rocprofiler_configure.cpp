#include "tool.hpp"

#include <rocprofiler-sdk/registration.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{
rocprofiler_lite::mode_t
parse_mode(const char* s)
{
    using rocprofiler_lite::mode_t;
    if(s == nullptr) return mode_t::none;
    auto str = std::string{s};
    if(str == "hip-trace") return mode_t::hip_trace;
    if(str == "kernel-trace") return mode_t::kernel_trace;
    if(str == "counter-collection") return mode_t::counter_collection;
    if(str == "kernel-replay") return mode_t::kernel_replay;
    return mode_t::none;  // unrecognized
}

// Split a comma-separated counter list (e.g. "SQ_WAVES,GRBM_COUNT") into names,
// trimming surrounding whitespace and dropping empties. When the env var is
// unset/empty it falls back to `fallback` (itself a comma-separated list) so the
// mode always has something to request.
std::vector<std::string>
parse_counters(const char* s, const char* fallback = "SQ_WAVES")
{
    auto out = std::vector<std::string>{};
    if(s != nullptr)
    {
        auto str = std::string{s};
        auto pos = size_t{0};
        while(pos <= str.size())
        {
            auto comma = str.find(',', pos);
            auto end   = (comma == std::string::npos) ? str.size() : comma;
            auto begin = pos;
            while(begin < end && std::isspace(static_cast<unsigned char>(str[begin]))) ++begin;
            while(end > begin && std::isspace(static_cast<unsigned char>(str[end - 1]))) --end;
            if(end > begin) out.emplace_back(str.substr(begin, end - begin));
            if(comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if(out.empty() && fallback != nullptr) return parse_counters(fallback, nullptr);
    return out;
}
}  // namespace

// This is THE symbol rocprofiler-sdk locates via dlsym("rocprofiler_configure").
// It must be:
//   - extern "C"          => unmangled name so dlsym finds it
//   - default visibility  => stays exported even under -fvisibility=hidden
//                            (ROCPROFILER_PUBLIC_API on the header prototype does this)
extern "C" rocprofiler_tool_configure_result_t*
rocprofiler_configure(uint32_t                 version,
                      const char*              runtime_version,
                      uint32_t                 priority,
                      rocprofiler_client_id_t* client_id)
{
    // only act as the primary tool for now
    if(priority > 0) return nullptr;

    // name ourselves (used in rocprofiler diagnostics)
    client_id->name = "rocprofiler-lite";

    // allocate tool state; freed once in tool_fini
    auto* data      = new rocprofiler_lite::tool_data_t{};
    data->client_id = client_id;
    data->mode      = parse_mode(getenv("ROCPROFILER_LITE_MODE"));
    if(const char* out = getenv("ROCPROFILER_LITE_OUTPUT"); out != nullptr)
        data->output_path = out;
    else
        data->output_path = ".";

    // counter-collection: read the requested counter names (default SQ_WAVES).
    // Parsed here so tool_init/setup can trust data->counters is populated.
    if(data->mode == rocprofiler_lite::mode_t::counter_collection)
        data->counters = parse_counters(getenv("ROCPROFILER_LITE_COUNTERS"));

    // kernel-replay: one pass per requested counter, so default to both counters
    // the engine offers; a single counter would need no replay at all.
    if(data->mode == rocprofiler_lite::mode_t::kernel_replay)
        data->counters =
            parse_counters(getenv("ROCPROFILER_LITE_COUNTERS"), "SQ_WAVES,GRBM_COUNT");

    // decode the packed version int (see registration.h:203-205)
    auto major = version / 10000;
    auto minor = (version % 10000) / 100;
    auto patch = version % 100;

    printf("[rocprofiler-lite] configure: client=%s handle=%u priority=%u "
           "rocprofiler-sdk v%u.%u.%u (%s)\n",
           client_id->name,
           client_id->handle,
           priority,
           major,
           minor,
           patch,
           runtime_version);

    // first field MUST be sizeof(...) => ABI/size check by the SDK.
    // tool_data now carries our heap-allocated state to init/fini.
    static auto cfg =
        rocprofiler_tool_configure_result_t{sizeof(rocprofiler_tool_configure_result_t),
                                            &rocprofiler_lite::tool_init,
                                            &rocprofiler_lite::tool_fini,
                                            data};
    return &cfg;
}
