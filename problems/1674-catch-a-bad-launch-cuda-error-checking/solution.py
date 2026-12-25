#include <cuda_runtime.h>

// out[i] = 0.5f * i for i < n. Return 0 on success, or the CUDA error code on failure.
__global__ void half_kernel(float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.5f * i;
}

int fill_half_index(float* out, int n, int threads) {
    // TODO: allocate, launch with `threads` per block, check the launch and the
    // execution, copy back on success, free on every path
    if (n == 0) return 0;
    if (threads <= 0) return cudaErrorInvalidConfiguration;

    float* i_out;
    cudaMalloc(&i_out, n * sizeof(float));

    half_kernel<<<(n+threads-1)/threads,threads>>>(i_out, n);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {cudaFree(i_out); return err;}

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {cudaFree(i_out); return err;}

    cudaMemcpy(out, i_out, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(i_out);

    return 0;
}
