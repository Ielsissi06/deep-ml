#include <cuda_runtime.h>
#include <vector>

__global__ void matadd_kernel(const float* A, const float* B, float* C, int rows, int cols) {
    // Compute (row, col) from the 2D thread index; guard row<rows && col<cols;
    // C[row*cols + col] = A[row*cols + col] + B[row*cols + col];
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        C[row*cols + col] = A[row*cols + col] + B[row*cols + col];
    }
}

std::vector<float> matrix_add(const std::vector<std::vector<float>>& A,
                              const std::vector<std::vector<float>>& B) {
    // flatten A and B to row-major 1D, run the kernel, return C flattened
    if (A.empty() || A[0].empty()) return {};

    int rows = A.size();
    int cols = A[0].size();
    int n = rows * cols;
    std::vector<float> flatA;
    std::vector<float> flatB;
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            flatA.push_back(A[i][j]);
            flatB.push_back(B[i][j]);
        }
    }

    float* A_out;
    float* B_out;
    float* C_out;
    cudaMalloc(&A_out, n * sizeof(float));
    cudaMalloc(&B_out, n * sizeof(float));
    cudaMalloc(&C_out, n * sizeof(float));
    cudaMemcpy(A_out, flatA.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B_out, flatB.data(), n * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((cols+15)/16, (rows+15)/16);
    matadd_kernel<<<grid,block>>>(A_out, B_out, C_out, rows, cols);

    std::vector<float> out(n);
    cudaMemcpy(out.data(), C_out, n * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(A_out);
    cudaFree(B_out);
    cudaFree(C_out);

    return out;
}
