// Verificación mínima cuBLAS: C = A*B (SGEMM) en GPU vs CPU.
// Compilar: nvcc -ccbin gcc-14 -arch=sm_XX -O2 -lcublas -o /tmp/verify_cublas verify_cublas.cu
// (sm_61 en Magi, sm_86 en HAL; nvcc 12.9 no acepta gcc 15 como host)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#define CHK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)
#define CHKB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { printf("cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); return 1; } } while (0)

int main() {
    const int N = 512;
    const size_t bytes = (size_t)N * N * sizeof(float);
    float *hA = (float*)malloc(bytes), *hB = (float*)malloc(bytes), *hC = (float*)malloc(bytes), *hRef = (float*)malloc(bytes);
    srand(12345);
    for (int i = 0; i < N * N; i++) { hA[i] = (rand() / (float)RAND_MAX) - 0.5f; hB[i] = (rand() / (float)RAND_MAX) - 0.5f; }
    // Referencia CPU (column-major, como cuBLAS): C = A*B
    for (int col = 0; col < N; col++)
        for (int row = 0; row < N; row++) {
            double s = 0.0;
            for (int k = 0; k < N; k++) s += (double)hA[k * N + row] * hB[col * N + k];
            hRef[col * N + row] = (float)s;
        }
    float *dA, *dB, *dC;
    CHK(cudaMalloc(&dA, bytes)); CHK(cudaMalloc(&dB, bytes)); CHK(cudaMalloc(&dC, bytes));
    CHK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    cublasHandle_t h; CHKB(cublasCreate(&h));
    const float alpha = 1.0f, beta = 0.0f;
    cudaEvent_t t0, t1; CHK(cudaEventCreate(&t0)); CHK(cudaEventCreate(&t1));
    CHK(cudaEventRecord(t0));
    CHKB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, dA, N, dB, N, &beta, dC, N));
    CHK(cudaEventRecord(t1)); CHK(cudaEventSynchronize(t1));
    float ms = 0; CHK(cudaEventElapsedTime(&ms, t0, t1));
    CHK(cudaMemcpy(hC, dC, bytes, cudaMemcpyDeviceToHost));
    double maxerr = 0.0;
    for (int i = 0; i < N * N; i++) { double e = fabs((double)hC[i] - hRef[i]); if (e > maxerr) maxerr = e; }
    int dev = 0; cudaDeviceProp p; CHK(cudaGetDevice(&dev)); CHK(cudaGetDeviceProperties(&p, dev));
    printf("GPU: %s (CC %d.%d)\n", p.name, p.major, p.minor);
    printf("SGEMM %dx%d: %.3f ms, error max vs CPU: %.3e\n", N, N, ms, maxerr);
    printf(maxerr < 1e-3 ? "CUBLAS OK\n" : "CUBLAS FALLO\n");
    return 0;
}
