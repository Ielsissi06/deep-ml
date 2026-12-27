#include <cuda_runtime.h>

// Sum n floats. x and out are DEVICE pointers: x holds n floats, out one float.
// When every piece of work you launch has finished, out[0] must hold the sum.
//
// This starter is correct but slow: a single block of 256 threads walks the
// whole array, so one of the GPU's 40 multiprocessors does all the work.

__global__ void sum_multi_block(const float* x, int n, float* blocksharemem) {
    __shared__ float s[256];
    float accum = 0.0f;

    int tip = blockDim.x * blockIdx.x + threadIdx.x;
    for (int i = tip; i < n; i += blockDim.x * gridDim.x) accum += x[i];
    s[threadIdx.x] = accum;
    __syncthreads();

    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }

    if (threadIdx.x == 0) blocksharemem[blockIdx.x] = s[0];
}

__global__ void sum_one_block(const float* x, int n, float* out) {
    __shared__ float s[256];
    float acc = 0.0f;

    for (int i = threadIdx.x; i < n; i += blockDim.x)
        acc += x[i];

    s[threadIdx.x] = acc;
    __syncthreads();

    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k)
            s[threadIdx.x] += s[threadIdx.x + k];

        __syncthreads();
    }

    if (threadIdx.x == 0)
        out[0] = s[0];
}

extern "C" void array_sum(const float* x, int n, float* out) {

    float* blocksharemem;
    cudaMalloc(&blocksharemem, 160*sizeof(float));

    sum_multi_block<<<160, 256>>>(x, n, blocksharemem);
    sum_one_block<<<1,256>>>(blocksharemem, 160, out);

    cudaFree(blocksharemem);
}
