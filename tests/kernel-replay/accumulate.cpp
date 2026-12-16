// Step 9 verification app: a HIP program whose kernel MODIFIES ITS OWN INPUT.
//
//   acc[i] += inc[i]
//
// Run once, acc grows by inc. Run twice without putting acc back in between, it
// grows by 2 * inc. That makes this the smallest program that can tell a correct
// kernel replay from a broken one: under replay each launch is executed several
// times, and the result is only right if the engine restored device memory
// between passes. The app launches the kernel k_launches times and checks the
// answer it would get with no profiler attached.
//
// GPU guard: same as tests/kernel-dispatch/vectoradd.cpp ("no gpu" => CTest skip).

#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

#define HIP_CHECK(expr)                                                                             \
    do                                                                                              \
    {                                                                                               \
        const hipError_t _err = (expr);                                                             \
        if(_err != hipSuccess)                                                                       \
        {                                                                                           \
            printf("kernel-replay: hip error %d at %s\n", static_cast<int>(_err), #expr);            \
            return 1;                                                                               \
        }                                                                                           \
    } while(0)

__global__ void
accumulate(float* acc, const float* inc, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) acc[i] += inc[i];
}

int
main()
{
    auto ndev = int{0};
    if(hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0)
    {
        printf("kernel-replay: no gpu\n");
        return 0;
    }

    const auto n          = int{4096};
    const auto bytes      = static_cast<size_t>(n) * sizeof(float);
    const auto k_launches = int{3};

    auto h_acc = std::vector<float>(n, 0.0f);
    auto h_inc = std::vector<float>(n, 1.0f);

    auto* d_acc = static_cast<float*>(nullptr);
    auto* d_inc = static_cast<float*>(nullptr);
    HIP_CHECK(hipMalloc(&d_acc, bytes));
    HIP_CHECK(hipMalloc(&d_inc, bytes));
    HIP_CHECK(hipMemcpy(d_acc, h_acc.data(), bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_inc, h_inc.data(), bytes, hipMemcpyHostToDevice));

    const auto block = dim3{64};
    const auto grid  = dim3{static_cast<uint32_t>((n + 63) / 64)};
    for(auto launch = 0; launch < k_launches; ++launch)
    {
        hipLaunchKernelGGL(accumulate, grid, block, 0, 0, d_acc, d_inc, n);
        HIP_CHECK(hipGetLastError());
    }
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h_acc.data(), d_acc, bytes, hipMemcpyDeviceToHost));

    // Every element must equal the number of launches, whatever the pass count.
    const auto expected = static_cast<float>(k_launches);
    auto       wrong    = int{0};
    for(const auto v : h_acc)
        if(v != expected) ++wrong;

    if(wrong == 0)
        printf("kernel-replay: result ok acc[0]=%.1f expected=%.1f\n",
               static_cast<double>(h_acc[0]),
               static_cast<double>(expected));
    else
        printf("kernel-replay: result MISMATCH acc[0]=%.1f expected=%.1f wrong=%d of %d\n",
               static_cast<double>(h_acc[0]),
               static_cast<double>(expected),
               wrong,
               n);

    HIP_CHECK(hipFree(d_acc));
    HIP_CHECK(hipFree(d_inc));
    return (wrong == 0) ? 0 : 1;
}
