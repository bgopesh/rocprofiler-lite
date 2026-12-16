cmake_minimum_required(VERSION 3.21)
project(rocprofiler-lite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ROCm install providing hsa/ and hsakmt/ headers that the SDK source headers
# (agent.h and everything that includes it) pull in, plus the installed
# rocprofiler-register library the tests link against.
set(ROCM_PATH
    "/opt/rocm"
    CACHE PATH "ROCm installation prefix")

# rocprofiler-sdk source tree. We consume the SDK headers directly and link
# librocprofiler-sdk.so by path, deliberately avoiding the exported find_package
# target (whose build-tree INTERFACE deps reference internal *-nolink stubs).
#
# No hardcoded path: auto-detect a sibling checkout (the common layout is
# <workarea>/light-profiler next to <workarea>/rocm-systems/projects/...), honor
# an -DROCPROFILER_SDK_ROOT= / $ENV{ROCPROFILER_SDK_ROOT} override, and hard-fail
# with guidance otherwise. dispatch_counting_service.h is our uniquely-required
# header (absent from the installed ROCm), so anchor detection on it.
find_path(
    ROCPROFILER_SDK_ROOT
    NAMES source/include/rocprofiler-sdk/dispatch_counting_service.h
    HINTS $ENV{ROCPROFILER_SDK_ROOT}
    PATHS ${CMAKE_CURRENT_SOURCE_DIR}/../rocm-systems/projects/rocprofiler-sdk
          ${CMAKE_CURRENT_SOURCE_DIR}/../../rocm-systems/projects/rocprofiler-sdk
    DOC "rocprofiler-sdk source tree")
if(NOT ROCPROFILER_SDK_ROOT)
    message(
        FATAL_ERROR
            "rocprofiler-sdk source tree not found. Pass -DROCPROFILER_SDK_ROOT=<path> "
            "(the checkout containing source/include/rocprofiler-sdk/dispatch_counting_service.h).")
endif()

# Kernel replay (Step 9) mirrors the SDK's experimental kernel-replay API, which
# first shipped with ROCm 10.1. An older checkout has dispatch_counting_service.h
# but not this header, so fail here with a clear message instead of at compile time.
if(NOT EXISTS
   "${ROCPROFILER_SDK_ROOT}/source/include/rocprofiler-sdk/experimental/kernel_replay.h")
    message(
        FATAL_ERROR
            "${ROCPROFILER_SDK_ROOT} has no rocprofiler-sdk/experimental/kernel_replay.h. "
            "Use a rocprofiler-sdk checkout from ROCm 10.1 or newer.")
endif()

# rocprofiler-sdk build tree, for the generated version.h. Auto-detect the usual
# build dir names under the source tree; honor -DROCPROFILER_SDK_BUILD= override.
find_path(
    ROCPROFILER_SDK_BUILD
    NAMES source/include/rocprofiler-sdk/version.h
    HINTS $ENV{ROCPROFILER_SDK_BUILD}
    PATHS ${ROCPROFILER_SDK_ROOT}/build-sdk ${ROCPROFILER_SDK_ROOT}/build
    NO_DEFAULT_PATH
    DOC "rocprofiler-sdk build tree")
if(NOT ROCPROFILER_SDK_BUILD)
    message(
        FATAL_ERROR
            "rocprofiler-sdk build tree not found (generated version.h missing). "
            "Build the SDK, or pass -DROCPROFILER_SDK_BUILD=<path>.")
endif()

option(ROCPROFILER_BUILD_TESTS "Build tests/drivers" OFF)

# the light rocprofiler-sdk engine (librocprofiler-sdk.so). Added FIRST so its
# target (rocprofiler-sdk-engine) exists when the tool below links against it.
add_subdirectory(source/lib/engine)

# the tool/client library (rocprofiler-lite), linked against our engine above
add_subdirectory(source/lib)

if(ROCPROFILER_BUILD_TESTS)
    enable_testing()

    # The light engine is discovered and called by the REAL register library. The
    # handshake drivers link it and the GPU tests LD_PRELOAD it. Use the copy
    # installed with ROCm instead of a hardcoded build-tree path; its headers live
    # under ${ROCM_PATH}/include/rocprofiler-register.
    find_library(
        ROCPROFILER_REGISTER_LIBRARY
        NAMES rocprofiler-register
        PATHS ${ROCM_PATH}/lib ${ROCM_PATH}/lib64
        DOC "rocprofiler-register shared library")
    if(NOT ROCPROFILER_REGISTER_LIBRARY)
        message(
            FATAL_ERROR
                "librocprofiler-register not found under ${ROCM_PATH}. Install "
                "rocprofiler-register or pass -DROCPROFILER_REGISTER_LIBRARY=<path>.")
    endif()

    # register-handshake must come first: configure-handshake reuses its driver
    # target (register-handshake-driver) as the CTest command.
    add_subdirectory(tests/register-handshake)
    add_subdirectory(tests/configure-handshake)
    add_subdirectory(tests/hip-trace)
    # hip-buffered-trace reuses hip-trace-driver as its CTest command, so it must
    # come after tests/hip-trace where that target is defined.
    add_subdirectory(tests/hip-buffered-trace)
    add_subdirectory(tests/hsa-trace)
    # hsa-buffered-trace reuses hsa-trace-driver as its CTest command, so it must
    # come after tests/hsa-trace where that target is defined.
    add_subdirectory(tests/hsa-buffered-trace)
    # kernel-dispatch is the first REAL-GPU test: it self-guards on HIP being
    # found at configure time (returns early otherwise) and on a device being
    # present at run time (CTest SKIP), so it is always safe to add here.
    add_subdirectory(tests/kernel-dispatch)
    # counter-collection-setup (Step 7a) drives the engine's counter surface with
    # a synthetic agent via the fake register-handshake-driver, so it needs no
    # GPU and reuses that driver target (defined in tests/register-handshake).
    add_subdirectory(tests/counter-collection)
    # kernel-replay (Step 9) is a REAL-GPU test with its own HIP app; it guards on
    # HIP and on a device being present the same way kernel-dispatch does.
    add_subdirectory(tests/kernel-replay)
    add_subdirectory(tests/replay-memory)
endif()
