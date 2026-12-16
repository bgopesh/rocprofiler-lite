# The light engine. OUTPUT_NAME must be exactly "rocprofiler-sdk" so the file is
# librocprofiler-sdk.so — the name rocprofiler-register defaults to when locating
# the engine (rocprofiler_register.cpp:153).
add_library(rocprofiler-sdk-engine SHARED)

target_sources(rocprofiler-sdk-engine PRIVATE registration.cpp context.cpp
                                              hip_trace.cpp hsa_trace.cpp
                                              kernel_dispatch.cpp counters.cpp
                                              counter_pmc.cpp buffer.cpp
                                              kernel_replay.cpp)

target_compile_features(rocprofiler-sdk-engine PRIVATE cxx_std_17)

# Consume the real rocprofiler-sdk public headers: source tree (most headers) +
# build tree (generated version.h). ROCm headers (hsa/, hsakmt/) are pulled in
# transitively by agent.h via rocprofiler.h.
target_include_directories(
    rocprofiler-sdk-engine SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# The real headers gate their public symbols behind ROCPROFILER_API, which only
# expands to visibility("default") when rocprofiler_EXPORTS is defined
# (defines.h). Without it, our context/status symbols would be hidden by
# CXX_VISIBILITY_PRESET=hidden and a tool linked against them would fail to load.
# __HIP_PLATFORM_AMD__: rocprofiler.h transitively pulls in hip/api_args.h.
target_compile_definitions(rocprofiler-sdk-engine PRIVATE rocprofiler_EXPORTS
                                                          __HIP_PLATFORM_AMD__)

# dlopen/dlsym for engine-side tool discovery (find_clients()).
#
# counter_pmc.cpp (Step 7b-2) calls HSA + aqlprofile DIRECTLY (unlike the rest of
# the engine, which only swaps HSA table slots): link libhsa-runtime64.so for the
# hsa_/hsa_amd_ memory-pool + agent entrypoints and libhsa-amd-aqlprofile64.so for
# the hsa_ven_amd_aqlprofile_ PMC entrypoints. Both are already resident in the
# traced process (HIP -> HSA), so this adds no new runtime dependency of substance.
target_link_libraries(
    rocprofiler-sdk-engine
    PRIVATE ${CMAKE_DL_LIBS} ${ROCM_PATH}/lib/libhsa-runtime64.so
            ${ROCM_PATH}/lib/libhsa-amd-aqlprofile64.so)

# hide everything by default; only the intentionally-exported symbols
# (rocprofiler_set_api_table via its attribute, and the ROCPROFILER_API-tagged
# entrypoints thanks to rocprofiler_EXPORTS) stay visible.
set_target_properties(
    rocprofiler-sdk-engine
    PROPERTIES CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON
               POSITION_INDEPENDENT_CODE ON
               OUTPUT_NAME rocprofiler-sdk)
