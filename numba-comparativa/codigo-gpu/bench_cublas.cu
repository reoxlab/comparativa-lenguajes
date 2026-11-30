// Runner C++ cuBLAS/cuSOLVER (fase GPU, plan 04-benchmarks-gpu-plan.md).
//
// Una carga y un dtype por proceso. Tiempos por repeticion, cada fase
// sincronizada: t_h2d, t_compute_puro (eventos CUDA), t_d2h;
// t_e2e = suma. 2 warmups fuera del reloj. Checksums en host en
// double, fuera del reloj (residual de solve y ortogonalidad de eigh
// con ayuda de cuBLAS en GPU, fuera del reloj).
//
// TF32 OFF: cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH) (obligatorio
// en Ampere; en Pascal no hay TF32 pero se fija igual).
//
// Datos: binarios row-major de gen_datos.py (mismos que JAX/CuPy/CPU).
// cuBLAS/cuSOLVER son column-major: solve y svd se trasponen en host
// (fuera del reloj); matmul usa el truco de operandos intercambiados
// (C_row = A_row*B_row se calcula como dC = dB_col * dA_col);
// eigh es simetrica y no necesita trasponer.
//
// Compilar (nvcc 12.9 NO acepta gcc 15):
//   nvcc -ccbin gcc-14 -arch=sm_61 -O2 -lcublas -lcusolver -o bench_cublas bench_cublas.cu
//   (sm_61 en Magi, sm_86 en HAL)
// Uso:
//   ./bench_cublas --bench matmul --dtype float32 --reps 7 [--smoke]
//                  --data-dir datos --out out.json
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <unistd.h>
#include <vector>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cuda_runtime.h>

#define CHK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
    cudaGetErrorString(e)); return 1; } } while (0)
#define CHKB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { \
    printf("cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)s); \
    return 1; } } while (0)
#define CHKS(x) do { cusolverStatus_t s = (x); \
    if (s != CUSOLVER_STATUS_SUCCESS) { \
    printf("cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)s); \
    return 1; } } while (0)

// ----------------------------- utilidades -----------------------------
static double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static std::string read_file_str(const std::string& path) {
    FILE* f = fopen(path.c_str(), "r");
    if (!f) return "";
    char buf[512];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    std::string s(buf);
    size_t e = s.find_last_not_of(" \n\r\t");
    return e == std::string::npos ? "" : s.substr(0, e + 1);
}

static std::string gpu_telemetry() {
    FILE* p = popen("nvidia-smi --query-gpu=name,temperature.gpu,"
                    "clocks.sm,clocks.mem,memory.used "
                    "--format=csv,noheader 2>/dev/null", "r");
    if (!p) return "";
    char buf[512];
    std::string s;
    if (fgets(buf, sizeof(buf), p)) s = buf;
    pclose(p);
    size_t e = s.find_last_not_of(" \n\r\t");
    return e == std::string::npos ? "" : s.substr(0, e + 1);
}

static std::string utc_now() {
    char buf[32];
    time_t t = time(nullptr);
    struct tm tmv;
    gmtime_r(&t, &tmv);
    strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tmv);
    return buf;
}

template <typename T>
static std::vector<T> read_bin(const std::string& path, size_t n) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { printf("ERROR: no se puede leer %s\n", path.c_str()); exit(2); }
    std::vector<T> v(n);
    if (fread(v.data(), sizeof(T), n, f) != n) {
        printf("ERROR: lectura corta de %s\n", path.c_str()); exit(2);
    }
    fclose(f);
    return v;
}

// Traspone row-major (r x c) a column-major de la misma matriz:
// out[j*r + i] = in[i*c + j].
template <typename T>
static std::vector<T> transpose_host(const std::vector<T>& in, int r, int c) {
    std::vector<T> out((size_t)r * c);
    for (int i = 0; i < r; i++)
        for (int j = 0; j < c; j++)
            out[(size_t)j * r + i] = in[(size_t)i * c + j];
    return out;
}

// ------------------------- wrappers tipados -------------------------
template <typename T> struct Blas;
template <> struct Blas<float> {
    static cublasStatus_t gemm(cublasHandle_t h, int m, int n, int k,
                               const float* a, const float* b, float* c) {
        float al = 1.0f, be = 0.0f;
        // dC = dB_col * dA_col == (A_row * B_row) row-major. Ver cabecera.
        return cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                           &al, b, m, a, k, &be, c, m);
    }
    static cublasStatus_t gemv(cublasHandle_t h, int m, int n,
                               const float* a, const float* x, float* y) {
        float al = 1.0f, be = 0.0f;
        return cublasSgemv(h, CUBLAS_OP_N, m, n, &al, a, m, x, 1, &be, y, 1);
    }
    // G = A^T * B (para ortogonalidad V^T*V en eigh)
    static cublasStatus_t gemmT(cublasHandle_t h, int m, int n, int k,
                                const float* a, const float* b, float* c) {
        float al = 1.0f, be = 0.0f;
        return cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                           &al, a, k, b, m, &be, c, m);
    }
};
template <> struct Blas<double> {
    static cublasStatus_t gemm(cublasHandle_t h, int m, int n, int k,
                               const double* a, const double* b, double* c) {
        double al = 1.0, be = 0.0;
        return cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k,
                           &al, b, m, a, k, &be, c, m);
    }
    static cublasStatus_t gemv(cublasHandle_t h, int m, int n,
                               const double* a, const double* x, double* y) {
        double al = 1.0, be = 0.0;
        return cublasDgemv(h, CUBLAS_OP_N, m, n, &al, a, m, x, 1, &be, y, 1);
    }
    // G = A^T * B (para ortogonalidad V^T*V en eigh)
    static cublasStatus_t gemmT(cublasHandle_t h, int m, int n, int k,
                                const double* a, const double* b, double* c) {
        double al = 1.0, be = 0.0;
        return cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k,
                           &al, a, k, b, m, &be, c, m);
    }
};

template <typename T> struct Solver;
template <> struct Solver<float> {
    // No existe cusolverDnSgesv en CUDA 12.9: LU = getrf + getrs
    // (lo mismo que LAPACK dgesv hace por dentro).
    static cusolverStatus_t gesv_bufferSize(cusolverDnHandle_t h, int n,
                                            int nrhs, float* a, int lda,
                                            int* ipiv, float* b, int ldb,
                                            int* lwork) {
        (void)nrhs; (void)ipiv; (void)b; (void)ldb;
        return cusolverDnSgetrf_bufferSize(h, n, n, a, lda, lwork);
    }
    static cusolverStatus_t gesv(cusolverDnHandle_t h, int n, int nrhs,
                                 float* a, int lda, int* ipiv, float* b,
                                 int ldb, float* w, int lw, int* info) {
        (void)lw;
        cusolverStatus_t st = cusolverDnSgetrf(h, n, n, a, lda, w, ipiv,
                                               info);
        if (st != CUSOLVER_STATUS_SUCCESS) return st;
        return cusolverDnSgetrs(h, CUBLAS_OP_N, n, nrhs, a, lda, ipiv, b,
                                ldb, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h, int n,
                                             float* a, int lda, float* w,
                                             int* lwork) {
        return cusolverDnSsyevd_bufferSize(
            h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, lda, w,
            lwork);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, int n, float* a,
                                  int lda, float* w, float* work, int lwork,
                                  int* info) {
        return cusolverDnSsyevd(h, CUSOLVER_EIG_MODE_VECTOR,
                                CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work,
                                lwork, info);
    }
    // gesvd legacy: bufferSize(handle, m, n, lwork); jobu/jobvt='S'
    // = thin SVD, igual que full_matrices=False de NumPy.
    static cusolverStatus_t gesvd_bufferSize(cusolverDnHandle_t h, int m,
                                             int n, float* a, int lda,
                                             float* s, float* u, int ldu,
                                             float* vt, int ldvt, int* lwork,
                                             float* rwork) {
        (void)a; (void)lda; (void)s; (void)u; (void)ldu;
        (void)vt; (void)ldvt; (void)rwork;
        return cusolverDnSgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, int m, int n,
                                  float* a, int lda, float* s, float* u,
                                  int ldu, float* vt, int ldvt, float* work,
                                  int lwork, float* rwork, int* info) {
        return cusolverDnSgesvd(h, 'S', 'S', m, n, a, lda, s, u, ldu, vt,
                                ldvt, work, lwork, rwork, info);
    }
};
template <> struct Solver<double> {
    // No existe cusolverDnDgesv en CUDA 12.9: LU = getrf + getrs.
    static cusolverStatus_t gesv_bufferSize(cusolverDnHandle_t h, int n,
                                            int nrhs, double* a, int lda,
                                            int* ipiv, double* b, int ldb,
                                            int* lwork) {
        (void)nrhs; (void)ipiv; (void)b; (void)ldb;
        return cusolverDnDgetrf_bufferSize(h, n, n, a, lda, lwork);
    }
    static cusolverStatus_t gesv(cusolverDnHandle_t h, int n, int nrhs,
                                 double* a, int lda, int* ipiv, double* b,
                                 int ldb, double* w, int lw, int* info) {
        (void)lw;
        cusolverStatus_t st = cusolverDnDgetrf(h, n, n, a, lda, w, ipiv,
                                               info);
        if (st != CUSOLVER_STATUS_SUCCESS) return st;
        return cusolverDnDgetrs(h, CUBLAS_OP_N, n, nrhs, a, lda, ipiv, b,
                                ldb, info);
    }
    static cusolverStatus_t syevd_bufferSize(cusolverDnHandle_t h, int n,
                                             double* a, int lda, double* w,
                                             int* lwork) {
        return cusolverDnDsyevd_bufferSize(
            h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, a, lda, w,
            lwork);
    }
    static cusolverStatus_t syevd(cusolverDnHandle_t h, int n, double* a,
                                  int lda, double* w, double* work, int lwork,
                                  int* info) {
        return cusolverDnDsyevd(h, CUSOLVER_EIG_MODE_VECTOR,
                                CUBLAS_FILL_MODE_LOWER, n, a, lda, w, work,
                                lwork, info);
    }
    // gesvd legacy: bufferSize(handle, m, n, lwork); jobu/jobvt='S'
    // = thin SVD, igual que full_matrices=False de NumPy.
    static cusolverStatus_t gesvd_bufferSize(cusolverDnHandle_t h, int m,
                                             int n, double* a, int lda,
                                             double* s, double* u, int ldu,
                                             double* vt, int ldvt, int* lwork,
                                             double* rwork) {
        (void)a; (void)lda; (void)s; (void)u; (void)ldu;
        (void)vt; (void)ldvt; (void)rwork;
        return cusolverDnDgesvd_bufferSize(h, m, n, lwork);
    }
    static cusolverStatus_t gesvd(cusolverDnHandle_t h, int m, int n,
                                  double* a, int lda, double* s, double* u,
                                  int ldu, double* vt, int ldvt, double* work,
                                  int lwork, double* rwork, int* info) {
        return cusolverDnDgesvd(h, 'S', 'S', m, n, a, lda, s, u, ldu, vt,
                                ldvt, work, lwork, rwork, info);
    }
};

// ----------------------------- bench generico -----------------------------
template <typename T>
static int run_bench(const std::string& bench, int reps,
                     const std::string& data_dir, bool smoke,
                     const std::string& out_path,
                     const std::string& dtype_name) {
    // Tamanos: campana = v2 CPU; smoke = v2 smoke (plan D2).
    int N = 0, M = 0, K = 0;  // matmul/solve/eigh: N x N; svd: M x K
    if (bench == "matmul") { N = smoke ? 2000 : 6000; }
    else if (bench == "solve") { N = smoke ? 2000 : 5000; }
    else if (bench == "eigh") { N = smoke ? 1000 : 3000; }
    else if (bench == "svd") { M = smoke ? 1000 : 3000; K = smoke ? 800 : 2000; }
    else { printf("ERROR: bench desconocido %s\n", bench.c_str()); return 2; }
    if (bench == "svd" && sizeof(T) == 8) {
        printf("ERROR: svd no va en float64 (plan D1/D8)\n"); return 2;
    }
    std::string tag = smoke ? "smoke" : "camp";
    std::string suf = sizeof(T) == 4 ? "f32" : "f64";
    auto fname = [&](const std::string& key) {
        return data_dir + "/" + bench + "_" + tag + "_" + key + "_" + suf + ".bin";
    };

    int dev = 0;
    cudaDeviceProp prop;
    CHK(cudaGetDevice(&dev));
    CHK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);

    cublasHandle_t blas;
    CHKB(cublasCreate(&blas));
    // TF32 OFF (obligatorio en Ampere).
    CHKB(cublasSetMathMode(blas, CUBLAS_DEFAULT_MATH));
    cusolverDnHandle_t solver;
    CHKS(cusolverDnCreate(&solver));

    cudaEvent_t ev0, ev1;
    CHK(cudaEventCreate(&ev0));
    CHK(cudaEventCreate(&ev1));

    // ---- carga de datos en host (row-major) ----
    std::vector<T> hA, hB, hVec;
    std::vector<T> hAcol;  // column-major (traspuesta en host si hace falta)
    size_t nA = 0;
    if (bench == "matmul") {
        nA = (size_t)N * N;
        hA = read_bin<T>(fname("A"), nA);
        hB = read_bin<T>(fname("B"), nA);
    } else if (bench == "solve") {
        nA = (size_t)N * N;
        hA = read_bin<T>(fname("A"), nA);
        hVec = read_bin<T>(fname("b"), N);
        hAcol = transpose_host(hA, N, N);  // gesv es column-major
    } else if (bench == "eigh") {
        nA = (size_t)N * N;
        hA = read_bin<T>(fname("A"), nA);  // simetrica: row == col
    } else if (bench == "svd") {
        nA = (size_t)M * K;
        hA = read_bin<T>(fname("A"), nA);
        hAcol = transpose_host(hA, M, K);  // A col-major M x K
    }
    const std::vector<T>& hAdev = (bench == "solve" || bench == "svd")
                                      ? hAcol : hA;

    // ---- buffers de dispositivo ----
    T *dA = nullptr, *dAorig = nullptr, *dB = nullptr, *dC = nullptr;
    T *dW = nullptr, *dS = nullptr, *dU = nullptr, *dVT = nullptr;
    T* dWork = nullptr;
    int* dIpiv = nullptr;
    int* dInfo = nullptr;
    int lwork = 0;
    std::vector<T> hRwork;
    T* dRwork = nullptr;
    size_t bytesA = nA * sizeof(T);
    if (bench == "matmul") {
        CHK(cudaMalloc(&dA, bytesA));
        CHK(cudaMalloc(&dB, bytesA));
        CHK(cudaMalloc(&dC, bytesA));
    } else if (bench == "solve") {
        CHK(cudaMalloc(&dAorig, bytesA));
        CHK(cudaMalloc(&dA, bytesA));
        CHK(cudaMalloc(&dB, (size_t)N * sizeof(T)));
        CHK(cudaMalloc(&dIpiv, (size_t)N * sizeof(int)));
        CHK(cudaMalloc(&dInfo, sizeof(int)));
        CHKS(Solver<T>::gesv_bufferSize(solver, N, 1, dA, N, dIpiv, dB, N,
                                        &lwork));
        CHK(cudaMalloc(&dWork, (size_t)lwork * sizeof(T)));
    } else if (bench == "eigh") {
        CHK(cudaMalloc(&dAorig, bytesA));
        CHK(cudaMalloc(&dA, bytesA));
        CHK(cudaMalloc(&dW, (size_t)N * sizeof(T)));
        CHK(cudaMalloc(&dInfo, sizeof(int)));
        CHKS(Solver<T>::syevd_bufferSize(solver, N, dA, N, dW, &lwork));
        CHK(cudaMalloc(&dWork, (size_t)lwork * sizeof(T)));
    } else if (bench == "svd") {
        int mn = std::min(M, K);
        CHK(cudaMalloc(&dAorig, bytesA));
        CHK(cudaMalloc(&dA, bytesA));
        CHK(cudaMalloc(&dS, (size_t)mn * sizeof(T)));
        CHK(cudaMalloc(&dU, (size_t)M * mn * sizeof(T)));
        CHK(cudaMalloc(&dVT, (size_t)mn * K * sizeof(T)));
        CHK(cudaMalloc(&dInfo, sizeof(int)));
        hRwork.assign(5 * mn, (T)0);
        CHK(cudaMalloc(&dRwork, (size_t)5 * mn * sizeof(T)));
        CHKS(Solver<T>::gesvd_bufferSize(solver, M, K, dA, M, dS, dU, M, dVT,
                                         mn, &lwork, hRwork.data()));
        CHK(cudaMalloc(&dWork, (size_t)lwork * sizeof(T)));
    }
    printf("workspace %s: lwork=%d (%.1f MiB)\n", bench.c_str(), lwork,
           lwork * (double)sizeof(T) / (1024.0 * 1024.0));

    // ---- H2D inicial (warmup de transferencia, fuera del reloj) ----
    std::string telem_pre = gpu_telemetry();
    double t_w0 = now_s();
    if (bench == "matmul") {
        CHK(cudaMemcpy(dA, hA.data(), bytesA, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(dB, hB.data(), bytesA, cudaMemcpyHostToDevice));
    } else {
        CHK(cudaMemcpy(dAorig, hAdev.data(), bytesA, cudaMemcpyHostToDevice));
        if (bench == "solve")
            CHK(cudaMemcpy(dB, hVec.data(), (size_t)N * sizeof(T),
                           cudaMemcpyHostToDevice));
    }
    CHK(cudaDeviceSynchronize());
    // ---- 2 warmups (compilan/cargan cubins, sacan la GPU de P8) ----
    // prep: restaura el buffer de trabajo desde el original (getrf/
    // syevd/gesvd son in-place). Es setup, fuera del cronometro.
    auto prep_once = [&]() -> int {
        if (bench == "solve" || bench == "eigh" || bench == "svd") {
            CHK(cudaMemcpy(dA, dAorig, bytesA, cudaMemcpyDeviceToDevice));
            if (bench == "solve")
                CHK(cudaMemcpy(dB, hVec.data(), (size_t)N * sizeof(T),
                               cudaMemcpyHostToDevice));
        }
        return 0;
    };
    auto compute_once = [&]() -> int {
        if (bench == "matmul") {
            CHKB(Blas<T>::gemm(blas, N, N, N, dA, dB, dC));
        } else if (bench == "solve") {
            CHKS(Solver<T>::gesv(solver, N, 1, dA, N, dIpiv, dB, N, dWork,
                                 lwork, dInfo));
        } else if (bench == "eigh") {
            CHKS(Solver<T>::syevd(solver, N, dA, N, dW, dWork, lwork, dInfo));
        } else if (bench == "svd") {
            int mn = std::min(M, K);
            CHKS(Solver<T>::gesvd(solver, M, K, dA, M, dS, dU, M, dVT, mn,
                                  dWork, lwork, dRwork, dInfo));
        }
        return 0;
    };
    if (prep_once()) return 1;
    if (compute_once()) return 1;
    CHK(cudaDeviceSynchronize());
    if (prep_once()) return 1;
    if (compute_once()) return 1;
    CHK(cudaDeviceSynchronize());
    double warmup_s = now_s() - t_w0;

    // ---- repeticiones cronometradas ----
    std::vector<double> t_h2d, t_comp, t_d2h, t_e2e;
    // Buffers de salida en host (ultima repeticion, para checksums).
    std::vector<T> hC, hX, hWout, hSout, hVout;
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        if (bench == "matmul") {
            CHK(cudaMemcpy(dA, hA.data(), bytesA, cudaMemcpyHostToDevice));
            CHK(cudaMemcpy(dB, hB.data(), bytesA, cudaMemcpyHostToDevice));
        } else {
            CHK(cudaMemcpy(dAorig, hAdev.data(), bytesA,
                           cudaMemcpyHostToDevice));
            if (bench == "solve")
                CHK(cudaMemcpy(dB, hVec.data(), (size_t)N * sizeof(T),
                               cudaMemcpyHostToDevice));
        }
        CHK(cudaDeviceSynchronize());
        double t1 = now_s();
        if (prep_once()) return 1;
        CHK(cudaEventRecord(ev0));
        if (compute_once()) return 1;
        CHK(cudaEventRecord(ev1));
        CHK(cudaEventSynchronize(ev1));
        float ms = 0;
        CHK(cudaEventElapsedTime(&ms, ev0, ev1));
        double t2 = now_s();
        if (bench == "matmul") {
            hC.assign((size_t)N * N, (T)0);
            CHK(cudaMemcpy(hC.data(), dC, bytesA, cudaMemcpyDeviceToHost));
        } else if (bench == "solve") {
            hX.assign(N, (T)0);
            CHK(cudaMemcpy(hX.data(), dB, (size_t)N * sizeof(T),
                           cudaMemcpyDeviceToHost));
        } else if (bench == "eigh") {
            hWout.assign(N, (T)0);
            hVout.assign((size_t)N * N, (T)0);
            CHK(cudaMemcpy(hWout.data(), dW, (size_t)N * sizeof(T),
                           cudaMemcpyDeviceToHost));
            CHK(cudaMemcpy(hVout.data(), dA, bytesA, cudaMemcpyDeviceToHost));
        } else if (bench == "svd") {
            int mn = std::min(M, K);
            hSout.assign(mn, (T)0);
            CHK(cudaMemcpy(hSout.data(), dS, (size_t)mn * sizeof(T),
                           cudaMemcpyDeviceToHost));
        }
        CHK(cudaDeviceSynchronize());
        double t3 = now_s();
        t_h2d.push_back(t1 - t0);
        t_comp.push_back(ms / 1000.0);
        t_d2h.push_back(t3 - t2);
        t_e2e.push_back((t1 - t0) + (ms / 1000.0) + (t3 - t2));
    }
    std::string telem_post = gpu_telemetry();

    // ---- checksums en host en double (fuera del reloj) ----
    double sum = 0, fro = 0, x_l2 = 0, resid = 0, eig_l2 = 0, eig_min = 0,
           eig_max = 0, orth = 0, svals_l2 = 0, svals_sum = 0;
    if (bench == "matmul") {
        double s = 0, f = 0;
        for (size_t i = 0; i < hC.size(); i++) {
            double v = (double)hC[i];
            s += v;
            f += v * v;
        }
        sum = s;
        fro = std::sqrt(f);
    } else if (bench == "solve") {
        // Residual con cuBLAS en GPU (fuera del reloj): r = A*x - b.
        T* dX = nullptr;
        T* dR = nullptr;
        CHK(cudaMalloc(&dX, (size_t)N * sizeof(T)));
        CHK(cudaMalloc(&dR, (size_t)N * sizeof(T)));
        CHK(cudaMemcpy(dX, hX.data(), (size_t)N * sizeof(T),
                       cudaMemcpyHostToDevice));
        // dAorig esta en column-major (A real); dB se sobrescribio con x.
        CHKB(Blas<T>::gemv(blas, N, N, dAorig, dX, dR));
        std::vector<T> hR(N);
        CHK(cudaMemcpy(hR.data(), dR, (size_t)N * sizeof(T),
                       cudaMemcpyDeviceToHost));
        double nx = 0, nr = 0, na = 0;
        for (int i = 0; i < N; i++) {
            double xv = (double)hX[i];
            double rv = (double)hR[i] - (double)hVec[i];
            nx += xv * xv;
            nr += rv * rv;
        }
        for (size_t i = 0; i < hA.size(); i++) {
            double v = (double)hA[i];
            na += v * v;
        }
        x_l2 = std::sqrt(nx);
        resid = std::sqrt(nr) / (std::sqrt(na) * x_l2);
        cudaFree(dX);
        cudaFree(dR);
    } else if (bench == "eigh") {
        double se = 0;
        eig_min = (double)hWout.front();
        eig_max = (double)hWout.back();
        for (int i = 0; i < N; i++) {
            double v = (double)hWout[i];
            se += v * v;
        }
        eig_l2 = std::sqrt(se);
        // Ortogonalidad con cuBLAS en GPU: G = V^T * V (V en dA, col-major).
        T* dG = nullptr;
        CHK(cudaMalloc(&dG, (size_t)N * N * sizeof(T)));
        CHKB(Blas<T>::gemmT(blas, N, N, N, dA, dA, dG));
        std::vector<T> hG((size_t)N * N);
        CHK(cudaMemcpy(hG.data(), dG, (size_t)N * N * sizeof(T),
                       cudaMemcpyDeviceToHost));
        double f = 0;
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                double v = (double)hG[(size_t)j * N + i] - (i == j ? 1.0 : 0.0);
                f += v * v;
            }
        orth = std::sqrt(f) / std::sqrt((double)N);
        cudaFree(dG);
    } else if (bench == "svd") {
        double ss = 0, st = 0;
        for (size_t i = 0; i < hSout.size(); i++) {
            double v = (double)hSout[i];
            ss += v * v;
            st += v;
        }
        svals_l2 = std::sqrt(ss);
        svals_sum = st;
    }

    // ---- JSON de salida ----
    char hostname[256] = "?";
    gethostname(hostname, sizeof(hostname));
    std::string gov = read_file_str(
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    FILE* f = fopen(out_path.c_str(), "w");
    if (!f) { printf("ERROR: no se puede escribir %s\n", out_path.c_str()); return 2; }
    auto arr = [&](const std::vector<double>& v) {
        for (size_t i = 0; i < v.size(); i++)
            fprintf(f, "%s%.9f", i ? ", " : "", v[i]);
    };
    fprintf(f, "{\n  \"machine\": \"%s\",\n", hostname);
    fprintf(f, "  \"bench\": \"%s\",\n  \"variant\": \"cpp\",\n",
            bench.c_str());
    fprintf(f, "  \"dtype\": \"%s\",\n", dtype_name.c_str());
    if (bench == "svd")
        fprintf(f, "  \"size\": {\"A\": [%d, %d]},\n", M, K);
    else
        fprintf(f, "  \"size\": {\"A\": [%d, %d]},\n", N, N);
    fprintf(f, "  \"reps\": %d,\n  \"smoke\": %s,\n  \"seed\": 12345,\n",
            reps, smoke ? "true" : "false");
    fprintf(f, "  \"times_s\": {\n    \"t_h2d\": [");
    arr(t_h2d);
    fprintf(f, "],\n    \"t_compute\": [");
    arr(t_comp);
    fprintf(f, "],\n    \"t_d2h\": [");
    arr(t_d2h);
    fprintf(f, "],\n    \"t_e2e\": [");
    arr(t_e2e);
    fprintf(f, "]\n  },\n");
    fprintf(f, "  \"medians_s\": {\"t_h2d\": %.9f, \"t_compute\": %.9f, "
               "\"t_d2h\": %.9f, \"t_e2e\": %.9f},\n",
            median(t_h2d), median(t_comp), median(t_d2h), median(t_e2e));
    fprintf(f, "  \"warmup_s\": %.9f,\n", warmup_s);
    fprintf(f, "  \"checksums\": {");
    if (bench == "matmul")
        fprintf(f, "\"sum\": %.17g, \"fro_norm\": %.17g", sum, fro);
    else if (bench == "solve")
        fprintf(f, "\"x_l2\": %.17g, \"residual_rel\": %.17g", x_l2, resid);
    else if (bench == "eigh")
        fprintf(f, "\"eig_l2\": %.17g, \"eig_min\": %.17g, \"eig_max\": %.17g, "
                   "\"orthogonality\": %.17g",
                eig_l2, eig_min, eig_max, orth);
    else
        fprintf(f, "\"svals_l2\": %.17g, \"svals_sum\": %.17g", svals_l2,
                svals_sum);
    fprintf(f, "},\n");
    fprintf(f, "  \"versions\": {\"cuda\": \"12.9.2\", \"gpu\": \"%s\", "
               "\"cc\": \"%d.%d\", \"cublas_math_mode\": \"DEFAULT_MATH\"},\n",
            prop.name, prop.major, prop.minor);
    fprintf(f, "  \"extra\": {\"lwork\": %d},\n", lwork);
    fprintf(f, "  \"telemetry\": {\"pre\": \"%s\", \"post\": \"%s\"},\n",
            telem_pre.c_str(), telem_post.c_str());
    fprintf(f, "  \"governor\": \"%s\",\n  \"tf32\": \"off\",\n",
            gov.c_str());
    fprintf(f, "  \"timestamp_utc\": \"%s\"\n}\n", utc_now().c_str());
    fclose(f);
    printf("cpp %s %s mediana compute=%.2f ms e2e=%.2f ms -> %s\n",
           bench.c_str(), dtype_name.c_str(), median(t_comp) * 1000.0,
           median(t_e2e) * 1000.0, out_path.c_str());

    cudaFree(dA);
    cudaFree(dAorig);
    cudaFree(dB);
    cudaFree(dC);
    cudaFree(dW);
    cudaFree(dS);
    cudaFree(dU);
    cudaFree(dVT);
    cudaFree(dWork);
    cudaFree(dRwork);
    cudaFree(dIpiv);
    cudaFree(dInfo);
    cublasDestroy(blas);
    cusolverDnDestroy(solver);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0;
}

int main(int argc, char** argv) {
    std::string bench, dtype = "float32", data_dir, out_path;
    int reps = 7;
    bool smoke = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char* k) {
            return (i + 1 < argc && a == k) ? argv[++i] : (char*)nullptr;
        };
        char* v = nullptr;
        if ((v = val("--bench"))) bench = v;
        else if ((v = val("--dtype"))) dtype = v;
        else if ((v = val("--reps"))) reps = atoi(v);
        else if ((v = val("--data-dir"))) data_dir = v;
        else if ((v = val("--out"))) out_path = v;
        else if (a == "--smoke") smoke = true;
        else { printf("ERROR: argumento desconocido %s\n", a.c_str()); return 2; }
    }
    if (bench.empty() || data_dir.empty() || out_path.empty()) {
        printf("Uso: %s --bench matmul|solve|eigh|svd --dtype "
               "float32|float64 --reps N [--smoke] --data-dir DIR "
               "--out OUT.json\n", argv[0]);
        return 2;
    }
    if (bench == "svd" && dtype == "float64") {
        printf("ERROR: svd no va en float64 (plan D1/D8)\n");
        return 2;
    }
    if (bench == "eigh" && dtype == "float64") {
        printf("ERROR: eigh no va en float64 (plan D1/D8)\n");
        return 2;
    }
    if (dtype == "float32") return run_bench<float>(bench, reps, data_dir, smoke, out_path, dtype);
    if (dtype == "float64") return run_bench<double>(bench, reps, data_dir, smoke, out_path, dtype);
    printf("ERROR: dtype desconocido %s\n", dtype.c_str());
    return 2;
}
