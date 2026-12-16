#include "context.hpp"
#include "kernel_replay.hpp"
#include "kernel_dispatch.hpp"
#include "counter_pmc.hpp"
#include "counters.hpp"
#include "buffer.hpp"

#define AMD_INTERNAL_BUILD 1
#include <hsa/hsa_api_trace.h>
#undef AMD_INTERNAL_BUILD

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace
{
unsigned char memory[16] = {};
bool fail_copy = false;
bool fail_free = false;
size_t copies = 0;
bool replay_enabled = true;

void check(bool condition)
{
    if(!condition)
    {
        fprintf(stderr, "replay-memory assertion failed\n");
        std::exit(1);
    }
}

hsa_status_t allocate(hsa_amd_memory_pool_t, size_t, uint32_t, void** ptr)
{
    *ptr = memory;
    return HSA_STATUS_SUCCESS;
}
hsa_status_t release(void*)
{
    return fail_free ? HSA_STATUS_ERROR : HSA_STATUS_SUCCESS;
}
hsa_status_t pool_info(hsa_amd_memory_pool_t, hsa_amd_memory_pool_info_t info, void* out)
{
    if(info == HSA_AMD_MEMORY_POOL_INFO_SEGMENT)
        *static_cast<hsa_amd_segment_t*>(out) = HSA_AMD_SEGMENT_GLOBAL;
    else if(info == HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS)
        *static_cast<uint32_t*>(out) = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED;
    else
        return HSA_STATUS_ERROR;
    return HSA_STATUS_SUCCESS;
}
hsa_status_t copy(void* dst, const void* src, size_t size)
{
    ++copies;
    if(fail_copy) return HSA_STATUS_ERROR;
    std::memcpy(dst, src, size);
    return HSA_STATUS_SUCCESS;
}

void replay_callback(rocprofiler_callback_tracing_record_t, rocprofiler_user_data_t*, void*) {}

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
hsa_queue_t queues[8] = {};
size_t intercept_creates = 0;
size_t native_creates = 0;
uint32_t last_size = 0;
uint32_t last_private = 0;

hsa_status_t intercept_create(hsa_agent_t, uint32_t size, hsa_queue_type32_t,
                             void (*)(hsa_status_t, hsa_queue_t*, void*), void*,
                             uint32_t private_size, uint32_t group_size, hsa_queue_t** queue)
{
    check(group_size == UINT32_MAX);
    last_size = size;
    last_private = private_size;
    *queue = &queues[intercept_creates++];
    return HSA_STATUS_SUCCESS;
}
hsa_status_t intercept_register(hsa_queue_t*, hsa_amd_queue_intercept_handler, void*)
{
    return HSA_STATUS_SUCCESS;
}
hsa_status_t native_create(hsa_agent_t, hsa_amd_queue_create_desc_t* descs, uint32_t count)
{
    ++native_creates;
    for(uint32_t i = 0; i < count; ++i) descs[i].queue = &queues[7];
    return HSA_STATUS_SUCCESS;
}

void test_descriptor_queues(HsaApiTable& root, AmdExtTable& amd)
{
    amd.hsa_amd_queue_intercept_create_fn = &intercept_create;
    amd.hsa_amd_queue_intercept_register_fn = &intercept_register;
    amd.hsa_amd_queue_create_fn = &native_create;
    light_engine::install_kernel_dispatch_wrappers(&root);
    auto desc = hsa_amd_queue_create_desc_t{};
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.queue_size_bytes = 128;
    desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
    desc.engine.compute.private_segment_size = 17;
    desc.flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF;
    auto batch = std::vector<hsa_amd_queue_create_desc_t>{desc, desc, desc};
    batch[1].version = 99;
    check(amd.hsa_amd_queue_create_fn(hsa_agent_t{1}, batch.data(), batch.size()) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
    check(intercept_creates == 2 && native_creates == 0);
    check(batch[0].queue != nullptr && batch[1].queue == nullptr && batch[2].queue != nullptr);
    check(batch[0].flags == 0 && last_size == 2 && last_private == 17);
    check(light_engine::replay_queue_count() == 2);

    desc.priority = HSA_AMD_QUEUE_PRIORITY_HIGH;
    check(amd.hsa_amd_queue_create_fn(hsa_agent_t{1}, &desc, 1) ==
          HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
    check(desc.queue == nullptr && intercept_creates == 2);
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.engine.compute.cu_mask_count = 32;
    check(amd.hsa_amd_queue_create_fn(hsa_agent_t{1}, &desc, 1) ==
          HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);

    desc = {};
    desc.engine_type = HSA_AMD_QUEUE_ENGINE_SDMA;
    check(amd.hsa_amd_queue_create_fn(hsa_agent_t{1}, &desc, 1) == HSA_STATUS_SUCCESS);
    check(native_creates == 1 && desc.queue == &queues[7]);
    replay_enabled = false;
    check(amd.hsa_amd_queue_create_fn(hsa_agent_t{1}, &desc, 1) == HSA_STATUS_SUCCESS);
    check(native_creates == 2);
    replay_enabled = true;
    puts("descriptor-queues: passed");
}
#endif
}  // namespace

namespace light_engine
{
const callback_service_t* find_active_callback_service(rocprofiler_callback_tracing_kind_t kind)
{
    static callback_service_t service{};
    if(!replay_enabled || kind != ROCPROFILER_CALLBACK_TRACING_KERNEL_REPLAY) return nullptr;
    service.callback = &replay_callback;
    return &service;
}
const buffered_service_t* find_active_buffered_service(rocprofiler_buffer_tracing_kind_t)
{ return nullptr; }
const dispatch_counting_service_t* find_active_dispatch_counting_service()
{ return nullptr; }
std::vector<uint64_t> config_counter_ids(uint64_t) { return {}; }
const char* counter_name(uint64_t) { return nullptr; }
pmc_session_t* pmc_session_create(uint64_t, const std::vector<uint64_t>&) { return nullptr; }
void pmc_session_destroy(pmc_session_t*) {}
void pmc_session_packets(const pmc_session_t*, const void**, const void**, const void**) {}
std::vector<pmc_value_t> pmc_session_read(const pmc_session_t*) { return {}; }
bool buffer_emit(uint64_t, uint32_t, uint32_t, const void*, size_t) { return false; }
}  // namespace light_engine

int main()
{
    auto core = CoreApiTable{};
    auto amd = AmdExtTable{};
    auto root = HsaApiTable{};
    core.version.minor_id = sizeof(core);
    amd.version.minor_id = sizeof(amd);
    core.hsa_memory_copy_fn = &copy;
    amd.hsa_amd_memory_pool_allocate_fn = &allocate;
    amd.hsa_amd_memory_pool_free_fn = &release;
    amd.hsa_amd_memory_pool_get_info_fn = &pool_info;
    root.core_ = &core;
    root.amd_ext_ = &amd;
    light_engine::install_kernel_replay_wrappers(&root);

    void* ptr = nullptr;
    const auto pool = hsa_amd_memory_pool_t{1};
    check(amd.hsa_amd_memory_pool_allocate_fn(pool, sizeof(memory), 0, &ptr) == HSA_STATUS_SUCCESS);
    memory[0] = 7;
    const auto snapshot = light_engine::replay_snapshot();
    check(snapshot.ok && snapshot.blocks.size() == 1);
    memory[0] = 9;
    check(light_engine::replay_restore(snapshot) && memory[0] == 7);

    fail_free = true;
    check(amd.hsa_amd_memory_pool_free_fn(ptr) != HSA_STATUS_SUCCESS);
    memory[0] = 10;
    check(light_engine::replay_restore(snapshot) && memory[0] == 7);
    fail_free = false;

    check(amd.hsa_amd_memory_pool_free_fn(ptr) == HSA_STATUS_SUCCESS);
    copies = 0;
    check(!light_engine::replay_restore(snapshot) && copies == 0);
    check(amd.hsa_amd_memory_pool_allocate_fn(pool, sizeof(memory), 0, &ptr) == HSA_STATUS_SUCCESS);
    memory[0] = 42;
    copies = 0;
    check(!light_engine::replay_restore(snapshot) && copies == 0 && memory[0] == 42);

    fail_copy = true;
    check(!light_engine::replay_snapshot().ok);
    fail_copy = false;
    const auto fresh = light_engine::replay_snapshot();
    fail_copy = true;
    check(!light_engine::replay_restore(fresh));
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
    test_descriptor_queues(root, amd);
#endif
    puts("replay-memory: passed");
}
