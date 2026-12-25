#include <cuda_runtime.h>
#include <vector>

__global__ void square_kernel(const float* x, float* out, int n) {
    // Use a grid-stride loop:
    //   for (int i = start; i < n; i += stride) out[i] = x[i] * x[i];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = i; j < n; j += blockDim.x * gridDim.x) {
        out[j] = x[j] * x[j];
    }
}

std::vector<float> square(const std::vector<float>& x) {
    int n = x.size();
    if (n == 0) return {};

    float* x_out;
    cudaMalloc(&x_out, n * sizeof(float));

    float* x_mem;
    cudaMalloc(&x_mem, n * sizeof(float));
    cudaMemcpy(x_mem, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    square_kernel<<<2,4>>>(x_mem, x_out, n);

    std::vector<float> out(n);
    cudaMemcpy(out.data(), x_out, n * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(x_out);
    cudaFree(x_mem);

    return out;
}
