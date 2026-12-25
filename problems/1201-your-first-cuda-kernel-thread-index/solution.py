#include <cuda_runtime.h>
#include <vector>

__global__ void index_kernel(int* out, int n) {
    // Compute this thread's global index and, if it is < n, write it to out.
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) out[i] = i;
}

std::vector<int> global_thread_indices(int n) {
    // 1. allocate device memory for n ints
    // 2. launch the kernel with enough threads to cover n
    // 3. copy the result back to the host and return it
    int* d_out;
    cudaMalloc(&d_out, n * sizeof(int));

    index_kernel<<<n+255/256, 256>>>(d_out, n);

    std::vector<int> out(n);
    cudaMemcpy(out.data(), d_out, n * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_out);
    return {out};
}
