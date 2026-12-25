#include <cuda_runtime.h>

__global__ void kernel(float* Amem, float* Bmem, int M, int N) {
    __shared__ float tile[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        tile[threadIdx.y][threadIdx.x] = Amem[row * N + col];
    }
    __syncthreads();

    row = blockIdx.x * blockDim.y + threadIdx.y;
    col = blockIdx.y * blockDim.x + threadIdx.x;
    if (row < N && col < M) {
        Bmem[row * M + col] = tile[threadIdx.x][threadIdx.y];
    }
}

void solve(const float* A, float* B, int M, int N) {
    float* Amem;
    float* Bmem;
    cudaMalloc(&Amem, M*N*sizeof(float));
    cudaMalloc(&Bmem, M*N*sizeof(float));
    cudaMemcpy(Amem, A, M*N*sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((N+15)/16, (M+15)/16);

    kernel<<<grid,block>>>(Amem, Bmem, M, N);
    cudaMemcpy(B, Bmem, M*N*sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(Amem);
    cudaFree(Bmem);
}
