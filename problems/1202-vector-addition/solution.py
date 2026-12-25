#include <cuda_runtime.h>
#include <vector>

__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    // c[i] = a[i] + b[i], guarded by i < n
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) c[i] = a[i] + b[i];
}

std::vector<float> vector_add(const std::vector<float>& a, const std::vector<float>& b) {
    // allocate a, b, c on the device; copy a and b over (Host -> Device);
    // launch the kernel; copy c back; free memory
    int n = a.size();
    if (n == 0) return {};

    float* c_out;
    cudaMalloc(&c_out, n*sizeof(float));

    float* a_mem;
    float* b_mem;
    cudaMalloc(&a_mem, n*sizeof(float));
    cudaMalloc(&b_mem, n*sizeof(float));
    cudaMemcpy(a_mem, a.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b_mem, b.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    add_kernel<<<(n+255)/256,256>>>(a_mem, b_mem, c_out, n);

    std::vector<float> out(n);
    cudaMemcpy(out.data(), c_out, n * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(c_out);
    cudaFree(a_mem);
    cudaFree(b_mem);
    return {out};
}
