#include <cuda_runtime.h>
#include <vector>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // thread (row, col): if row<M && col<N, C[row*N+col] = sum_k A[row*K+k]*B[k*N+col]
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < M && col < N) {
        C[row*N+col] = 0;
        for (int i = 0; i < K; i++) {
            C[row*N+col] += A[row*K+i]*B[i*N+col];
        }
    }
}

std::vector<float> matmul(const std::vector<std::vector<float>>& A, const std::vector<std::vector<float>>& B) {
    if (A.empty() || B.empty()) return {};

    std::vector<float> flatA;
    std::vector<float> flatB;
    int M = A.size();
    int K = B.size();
    int N = B[0].size();

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            flatA.push_back(A[i][j]);
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            flatB.push_back(B[i][j]);
        }
    }

    float *Amem, *Bmem, *Cmem;
    cudaMalloc(&Amem, M*K*sizeof(float));
    cudaMalloc(&Bmem, K*N*sizeof(float));
    cudaMalloc(&Cmem, M*N*sizeof(float));
    
    cudaMemcpy(Amem, flatA.data(), M*K*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(Bmem, flatB.data(), N*K*sizeof(float), cudaMemcpyHostToDevice);

    dim3 threads(16,16);
    dim3 blocks((N+15)/16, (M+15)/16);
    matmul_kernel<<<blocks,threads>>>(Amem, Bmem, Cmem, M, K, N);
    
    std::vector<float> result(M*N);
    cudaMemcpy(result.data(), Cmem, M*N*sizeof(float), cudaMemcpyDeviceToHost);
    
    cudaFree(Amem);
    cudaFree(Bmem);
    cudaFree(Cmem);

    return result;
}
