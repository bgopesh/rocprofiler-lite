# Step 9 verification: KERNEL REPLAY end to end on a real GPU.
#
# kernel-replay-accumulate launches `acc[i] += inc[i]` three times and checks the
# answer. The tool stub asks the engine to run every dispatch three times, with a
# different counter config per pass. Two things have to hold at once:
#
#   1) the tool sees three passes per dispatch, one group of counter records per
#      pass, and the same SQ_WAVES total on the two passes that collect it;
#   2) the APPLICATION still gets the single-run answer, which is only true if the
#      engine restored device memory between passes.
#
# The second test is the control: it turns the restore off and expects the wrong
# answer. If that test ever fails, the first one is no longer proving anything.

find_package(hip QUIET)
if(NOT hip_FOUND)
    message(STATUS "kernel-replay test: HIP not found; skipping")
    return()
endif()

enable_language(HIP)

add_executable(kernel-replay-accumulate accumulate.cpp)
set_source_files_properties(accumulate.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(kernel-replay-accumulate PRIVATE hip::host)

add_library(tool-stub-kernel-replay SHARED tool_stub_kernel_replay.cpp)

target_include_directories(
    tool-stub-kernel-replay SYSTEM
    PRIVATE ${ROCPROFILER_SDK_ROOT}/source/include
            ${ROCPROFILER_SDK_BUILD}/source/include
            ${ROCM_PATH}/include)

target_compile_features(tool-stub-kernel-replay PRIVATE cxx_std_17)
target_compile_definitions(tool-stub-kernel-replay PRIVATE __HIP_PLATFORM_AMD__)

set(_kernel_replay_env
    "LD_PRELOAD=${ROCPROFILER_REGISTER_LIBRARY};ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:tool-stub-kernel-replay>"
)

add_test(NAME kernel-replay COMMAND kernel-replay-accumulate)

set_tests_properties(
    kernel-replay
    PROPERTIES
        ENVIRONMENT "${_kernel_replay_env}"
        # Printed by the tool stub when a dispatch of the app's kernel (grid=4096;
        # HIP's own copy kernels have another grid) finishes replaying: three passes
        # entered and exited, three counter record groups delivered, and SQ_WAVES
        # identical on the two passes that collected it. cmsys regex '.' does not
        # cross newlines, so this one line covers the tool-side contract.
        PASS_REGULAR_EXPRESSION
        "grid=4096 passes=3 enter=3 exit=3 records=3 waves=[0-9]+/[0-9]+ waves_repeat=1"
        # Printed by the app if device memory was not what a single run leaves. A
        # FAIL match wins over a PASS match, so this is the application-side check.
        FAIL_REGULAR_EXPRESSION "result MISMATCH"
        SKIP_REGULAR_EXPRESSION "kernel-replay: no gpu")

# Control: same app and tool, restore disabled. Three launches times three passes
# must now accumulate nine times instead of three.
add_test(NAME kernel-replay-no-restore-control COMMAND kernel-replay-accumulate)

set_tests_properties(
    kernel-replay-no-restore-control
    PROPERTIES
        ENVIRONMENT "${_kernel_replay_env};ROCPROFILER_LITE_REPLAY_SKIP_RESTORE=1"
        PASS_REGULAR_EXPRESSION "result MISMATCH acc.0.=9.0 expected=3.0"
        SKIP_REGULAR_EXPRESSION "kernel-replay: no gpu")

# The same app under the real tool (librocprofiler-lite.so, --mode kernel-replay)
# instead of the stub: one pass per requested counter (default SQ_WAVES, then
# GRBM_COUNT), written to kernel_replay.csv. The tool prints the row count once
# the CSV is closed; the application-side check is the same as above.
add_test(NAME kernel-replay-tool COMMAND kernel-replay-accumulate)

set_tests_properties(
    kernel-replay-tool
    PROPERTIES
        ENVIRONMENT
        "LD_PRELOAD=${ROCPROFILER_REGISTER_LIBRARY};ROCPROFILER_REGISTER_FORCE_LOAD=1;ROCPROFILER_REGISTER_LIBRARY=$<TARGET_FILE:rocprofiler-sdk-engine>;ROCP_TOOL_LIBRARIES=$<TARGET_FILE:rocprofiler-lite>;ROCPROFILER_LITE_MODE=kernel-replay;ROCPROFILER_LITE_OUTPUT=${CMAKE_CURRENT_BINARY_DIR}/kernel-replay-tool-out"
        PASS_REGULAR_EXPRESSION "kernel_replay.csv rows=[1-9]"
        FAIL_REGULAR_EXPRESSION "result MISMATCH"
        SKIP_REGULAR_EXPRESSION "kernel-replay: no gpu")
