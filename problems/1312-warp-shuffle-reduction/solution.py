#include <cuda_runtime.h>

__global__ void kernel(float* xmem, float* result, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float val;
    if (tid < n) val = xmem[tid];
    else val = 0.0f;    

    for (int i = 16; i > 0; i >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, i);
    }

    __shared__ float sums[8];
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = val;
    __syncthreads();

    if (threadIdx.x < 32) {
        if (threadIdx.x < 8) val = sums[threadIdx.x];
        else val = 0.0f;
        
        for (int i = 16; i > 0; i >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, i);
        }
    }
    if (threadIdx.x == 0) {
        atomicAdd(result, val);
    }
}

void solve(const float* x, float* out, int n) {
    if (n == 0) {out[0] = 0.0f; return;}
    if (n == 1) {out[0] = x[0]; return;}

    float* xmem;
    cudaMalloc(&xmem, n*sizeof(float));
    cudaMemcpy(xmem, x, n*sizeof(float), cudaMemcpyHostToDevice);
    float* result;
    cudaMalloc(&result, sizeof(float));
    cudaMemset(result, 0, sizeof(float));

    kernel<<<(n+255)/256,256>>>(xmem, result, n);
    cudaMemcpy(out, result, sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(xmem);
    cudaFree(result);
}
