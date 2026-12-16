add_executable(replay-memory-test main.cpp ../../source/lib/engine/kernel_replay.cpp
                                          ../../source/lib/engine/kernel_dispatch.cpp)
target_include_directories(replay-memory-test PRIVATE ../../source/lib/engine)
target_include_directories(
    replay-memory-test SYSTEM PRIVATE
    ${ROCPROFILER_SDK_ROOT}/source/include
    ${ROCPROFILER_SDK_BUILD}/source/include
    ${ROCM_PATH}/include)
target_compile_definitions(replay-memory-test PRIVATE __HIP_PLATFORM_AMD__)
add_test(NAME replay-memory COMMAND replay-memory-test)
