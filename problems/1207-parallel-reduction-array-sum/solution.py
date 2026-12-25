#include <cuda_runtime.h>
#include <vector>

__global__ void sum_kernel(const float* x, float* out, int n) {
    // 1. load x[tid] (or 0) into __shared__ memory, then __syncthreads()
    __shared__ float tile[256];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) tile[tid] = x[tid];
    else tile[tid] = 0.0f;
    __syncthreads();

    // 2. tree-reduce: for (s = blockDim.x/2; s > 0; s >>= 1) add sdata[tid+s]
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) tile[tid] += tile[tid+s];
        __syncthreads();
    }

    // 3. thread 0 writes out[0]
    if (tid == 0) out[0] = tile[0];
}

float array_sum(const std::vector<float>& x) {
    int n = x.size();
    if (n == 0) return 0.0f;
    if (n == 1) return x[0];

    float* xmem;
    cudaMalloc(&xmem, n*sizeof(float));
    cudaMemcpy(xmem, x.data(), n*sizeof(float), cudaMemcpyHostToDevice);

    float* out;
    cudaMalloc(&out, sizeof(float));

    sum_kernel<<<1,256>>>(xmem, out, n);

    float result;
    cudaMemcpy(&result, out, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(xmem);
    cudaFree(out);

    return result;
}
