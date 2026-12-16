add_library(rocprofiler-lite SHARED)

target_sources(
    rocprofiler-lite
    PRIVATE rocprofiler_configure.cpp tool.cpp hip_trace.cpp kernel_trace.cpp
            counter_collection.cpp kernel_replay.cpp csv_writer.cpp)

# buffer_tracing.h transitively includes <rocprofiler-sdk/hip/api_args.h>, which
# pulls in the HIP headers; those require the platform macro to be set.
target_compile_definitions(rocprofiler-lite PRIVATE __HIP_PLATFORM_AMD__)

# SDK headers: source tree (registration.h etc.) + build tree (generated version.h);
# ROCm headers: hsa/ and hsakmt/ pulled in transitively by agent.h
target_include_directories(
    rocprofiler-lite SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

# Link against OUR light engine (rocprofiler-sdk-engine -> librocprofiler-sdk.so),
# not the real SDK. The tool calls SDK entrypoints (create_buffer,
# configure_*_service, query_* ...); every one it needs is exported by the engine
# (verified symbol-by-symbol). At runtime the engine is already resident (loaded
# by rocprofiler-register) so this DT_NEEDED resolves to that same .so.
target_link_libraries(rocprofiler-lite PRIVATE rocprofiler-sdk-engine)

# hide everything by default; only rocprofiler_configure stays exported
# (via ROCPROFILER_PUBLIC_API on its header prototype)
set_target_properties(
    rocprofiler-lite
    PROPERTIES CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON
               POSITION_INDEPENDENT_CODE ON
               OUTPUT_NAME rocprofiler-lite)
