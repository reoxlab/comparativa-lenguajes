# Tabla de resultados GPU — JAX vs CuPy vs C++ cuBLAS/cuSOLVER (y CPU vs GPU)

Mediana de **7 repeticiones** (ms), semilla 12345. Speedup = cociente de medianas con **IC 95% por bootstrap** (10 000 remuestreos, semilla 12345). FP32 con TF32 desactivado en JAX/CuPy/C++; subcampana FP64 en matmul y solve. En CPU no hay transferencias: compute = E2E.

Definiciones: **GPU vs CPU-A** = med(CPU-A)/med(GPU), >1 = GPU mas rapida. **GPU vs CPU-B** = med(CPU-B)/med(GPU). **JAX vs CuPy** = med(CuPy)/med(JAX), >1 = JAX mas rapido; analogo JAX vs C++ y CuPy vs C++. **FP64 vs FP32** = med(FP64)/med(FP32), >1 = FP64 mas lento.

Empate tecnico: diferencia < 3% o IC 95% que incluye 1.0. En las columnas de speedup, `*` = diferencia significativa a favor de la GPU (o del primer termino de la pareja), `†` = significativa a favor de la CPU (o del segundo termino); sin marca = empate tecnico.

Maquinas: **Magi** = i7-7700 4C/8T, 30 GB RAM, GTX 1070 8 GB (Pascal, CC 6.1), driver 580.178.04, CUDA 12.9.2. **HAL** = i5-11260H 6C/12T, 18 GB RAM, RTX 3050 Laptop 4 GB — **GPU excluida por VRAM defectuosa** (ver 04-benchmarks-gpu-plan.md); HAL aporta solo su pata CPU. No se comparan cifras absolutas entre Magi y HAL.

Ambientes: **JAX/CuPy** = conda `jax-gpu` (Python 3.12.16, JAX 0.12.1, CuPy 14.2.0); **C++** = cuBLAS/cuSOLVER (nvcc 12.9.86, `-arch=sm_61`, `CUBLAS_DEFAULT_MATH`); **CPU-A** = `intel-python` (Python 3.11.11, MKL 2025.3.1); **CPU-B** = `stock-311` (Python 3.11.11, OpenBLAS). Hilos CPU fijados a nucleos fisicos (4 Magi, 6 HAL).

## Magi (GTX 1070) — float32

### Medianas (ms)

| Carga | Variante | compute | e2e | H2D | D2H | transf. % e2e |
|---|---|---:|---:|---:|---:|---:|
| matmul 6000x6000 | JAX | 101.71 | 205.98 | 30.66 | 73.97 | 50.8% |
| matmul 6000x6000 | CuPy | 92.18 | 152.31 | 38.37 | 21.76 | 39.5% |
| matmul 6000x6000 | C++ | 92.01 | 151.61 | 31.88 | 27.67 | 39.3% |
| matmul 6000x6000 | cpu-A | 974.67 | 974.67 | — | — | — |
| matmul 6000x6000 | cpu-B | 973.21 | 973.21 | — | — | — |
| solve 5000x5000 | JAX | 51.27 | 67.31 | 15.48 | 0.60 | 23.9% |
| solve 5000x5000 | CuPy | 48.85 | 64.02 | 15.06 | 0.04 | 23.6% |
| solve 5000x5000 | C++ | 47.35 | 58.47 | 11.11 | 0.02 | 19.0% |
| solve 5000x5000 | cpu-A | 512.44 | 512.44 | — | — | — |
| solve 5000x5000 | cpu-B | 588.70 | 588.70 | — | — | — |
| eigh 3000x3000 | JAX | 300.05 | 325.98 | 6.08 | 19.81 | 7.9% |
| eigh 3000x3000 | CuPy | 299.36 | 311.90 | 5.64 | 6.74 | 4.0% |
| eigh 3000x3000 | C++ | 298.42 | 309.44 | 4.00 | 7.00 | 3.6% |
| eigh 3000x3000 | cpu-A | 1979.39 | 1979.39 | — | — | — |
| eigh 3000x3000 | cpu-B | 2718.68 | 2718.68 | — | — | — |
| svd 3000x2000 | JAX | 1027.70 | 1053.67 | 4.27 | 22.32 | 2.5% |
| svd 3000x2000 | CuPy | 1031.01 | 1042.20 | 3.90 | 8.11 | 1.2% |
| svd 3000x2000 | C++ | 1031.35 | 1034.05 | 2.69 | 0.02 | 0.3% |
| svd 3000x2000 | cpu-A | 2784.81 | 2784.81 | — | — | — |
| svd 3000x2000 | cpu-B | 3796.96 | 3796.96 | — | — | — |

### Speedups con IC 95% (computo puro)

| Carga | Variante | vs CPU-A | vs CPU-B |
|---|---|---|---|
| matmul 6000x6000 | JAX | 9.58x [9.52, 9.62] * | 9.57x [9.50, 9.61] * |
| matmul 6000x6000 | CuPy | 10.57x [10.45, 10.61] * | 10.56x [10.44, 10.59] * |
| matmul 6000x6000 | C++ | 10.59x [10.49, 10.78] * | 10.58x [10.47, 10.76] * |
| solve 5000x5000 | JAX | 9.99x [9.78, 10.13] * | 11.48x [11.23, 11.59] * |
| solve 5000x5000 | CuPy | 10.49x [9.60, 10.63] * | 12.05x [11.02, 12.17] * |
| solve 5000x5000 | C++ | 10.82x [10.79, 11.07] * | 12.43x [12.37, 12.68] * |
| eigh 3000x3000 | JAX | 6.60x [6.59, 6.61] * | 9.06x [8.36, 9.74] * |
| eigh 3000x3000 | CuPy | 6.61x [6.60, 6.63] * | 9.08x [8.38, 9.76] * |
| eigh 3000x3000 | C++ | 6.63x [6.63, 6.64] * | 9.11x [8.41, 9.79] * |
| svd 3000x2000 | JAX | 2.71x [2.36, 2.78] * | 3.69x [3.67, 3.70] * |
| svd 3000x2000 | CuPy | 2.70x [2.36, 2.78] * | 3.68x [3.68, 3.69] * |
| svd 3000x2000 | C++ | 2.70x [2.35, 2.78] * | 3.68x [3.67, 3.69] * |

### Speedups con IC 95% (extremo a extremo, con transferencias)

| Carga | Variante | vs CPU-A | vs CPU-B |
|---|---|---|---|
| matmul 6000x6000 | JAX | 4.73x [4.69, 4.74] * | 4.72x [4.68, 4.74] * |
| matmul 6000x6000 | CuPy | 6.40x [6.36, 6.41] * | 6.39x [6.36, 6.40] * |
| matmul 6000x6000 | C++ | 6.43x [6.38, 6.50] * | 6.42x [6.37, 6.49] * |
| solve 5000x5000 | JAX | 7.61x [7.49, 7.69] * | 8.75x [8.59, 8.81] * |
| solve 5000x5000 | CuPy | 8.00x [7.50, 8.11] * | 9.20x [8.60, 9.29] * |
| solve 5000x5000 | C++ | 8.76x [8.74, 8.93] * | 10.07x [10.02, 10.23] * |
| eigh 3000x3000 | JAX | 6.07x [6.06, 6.08] * | 8.34x [7.69, 8.96] * |
| eigh 3000x3000 | CuPy | 6.35x [6.34, 6.36] * | 8.72x [8.04, 9.37] * |
| eigh 3000x3000 | C++ | 6.40x [6.37, 6.41] * | 8.79x [8.11, 9.44] * |
| svd 3000x2000 | JAX | 2.64x [2.30, 2.73] * | 3.60x [3.59, 3.64] * |
| svd 3000x2000 | CuPy | 2.67x [2.33, 2.75] * | 3.64x [3.63, 3.65] * |
| svd 3000x2000 | C++ | 2.69x [2.35, 2.77] * | 3.67x [3.66, 3.68] * |

## Magi (GTX 1070) — float64

### Medianas (ms)

| Carga | Variante | compute | e2e | H2D | D2H | transf. % e2e |
|---|---|---:|---:|---:|---:|---:|
| matmul 6000x6000 | JAX | 2103.66 | 2313.26 | 60.18 | 146.73 | 8.9% |
| matmul 6000x6000 | CuPy | 2082.80 | 2206.97 | 79.64 | 43.70 | 5.6% |
| matmul 6000x6000 | C++ | 2100.71 | 2215.65 | 63.01 | 51.96 | 5.2% |
| matmul 6000x6000 | cpu-A | 1958.92 | 1958.92 | — | — | — |
| matmul 6000x6000 | cpu-B | 2026.06 | 2026.06 | — | — | — |
| solve 5000x5000 | JAX | 483.53 | 514.05 | 29.96 | 0.54 | 5.9% |
| solve 5000x5000 | CuPy | 479.46 | 509.30 | 29.71 | 0.05 | 5.8% |
| solve 5000x5000 | C++ | 476.85 | 498.89 | 22.05 | 0.02 | 4.4% |
| solve 5000x5000 | cpu-A | 494.44 | 494.44 | — | — | — |
| solve 5000x5000 | cpu-B | 569.39 | 569.39 | — | — | — |
| eigh 3000x3000 | cpu-A | 1963.43 | 1963.43 | — | — | — |
| svd 3000x2000 | cpu-A | 2421.67 | 2421.67 | — | — | — |

### Speedups con IC 95% (computo puro)

| Carga | Variante | vs CPU-A | vs CPU-B |
|---|---|---|---|
| matmul 6000x6000 | JAX | 0.93x [0.93, 0.93] † | 0.96x [0.96, 0.96] † |
| matmul 6000x6000 | CuPy | 0.94x [0.93, 0.94] † | 0.97x [0.96, 0.97] |
| matmul 6000x6000 | C++ | 0.93x [0.93, 0.93] † | 0.96x [0.96, 0.97] † |
| solve 5000x5000 | JAX | 1.02x [1.02, 1.03] | 1.18x [1.18, 1.18] * |
| solve 5000x5000 | CuPy | 1.03x [1.03, 1.04] * | 1.19x [1.19, 1.19] * |
| solve 5000x5000 | C++ | 1.04x [1.04, 1.05] * | 1.19x [1.19, 1.20] * |

### Speedups con IC 95% (extremo a extremo, con transferencias)

| Carga | Variante | vs CPU-A | vs CPU-B |
|---|---|---|---|
| matmul 6000x6000 | JAX | 0.85x [0.84, 0.85] † | 0.88x [0.87, 0.88] † |
| matmul 6000x6000 | CuPy | 0.89x [0.88, 0.89] † | 0.92x [0.91, 0.92] † |
| matmul 6000x6000 | C++ | 0.88x [0.88, 0.89] † | 0.91x [0.91, 0.92] † |
| solve 5000x5000 | JAX | 0.96x [0.96, 0.97] † | 1.11x [1.11, 1.11] * |
| solve 5000x5000 | CuPy | 0.97x [0.97, 0.98] | 1.12x [1.12, 1.12] * |
| solve 5000x5000 | C++ | 0.99x [0.99, 1.00] | 1.14x [1.14, 1.15] * |

## HAL (solo pata CPU) — float32

### Medianas (ms)

| Carga | Variante | compute | e2e | H2D | D2H | transf. % e2e |
|---|---|---:|---:|---:|---:|---:|
| matmul 6000x6000 | cpu-A | 714.35 | 714.35 | — | — | — |
| matmul 6000x6000 | cpu-B | 764.11 | 764.11 | — | — | — |
| solve 5000x5000 | cpu-A | 442.64 | 442.64 | — | — | — |
| solve 5000x5000 | cpu-B | 474.13 | 474.13 | — | — | — |
| eigh 3000x3000 | cpu-A | 1961.75 | 1961.75 | — | — | — |
| eigh 3000x3000 | cpu-B | 2802.98 | 2802.98 | — | — | — |
| svd 3000x2000 | cpu-A | 1959.65 | 1959.65 | — | — | — |
| svd 3000x2000 | cpu-B | 4554.75 | 4554.75 | — | — | — |

### Speedups CPU-B vs CPU-A con IC 95% (computo puro = E2E en CPU)

| Carga | CPU-B vs CPU-A |
|---|---|
| matmul 6000x6000 | 0.93x [0.92, 0.95] † |
| solve 5000x5000 | 0.93x [0.93, 0.94] † |
| eigh 3000x3000 | 0.70x [0.69, 0.72] † |
| svd 3000x2000 | 0.43x [0.42, 0.43] † |

## HAL (solo pata CPU) — float64

### Medianas (ms)

| Carga | Variante | compute | e2e | H2D | D2H | transf. % e2e |
|---|---|---:|---:|---:|---:|---:|
| matmul 6000x6000 | cpu-A | 1467.31 | 1467.31 | — | — | — |
| matmul 6000x6000 | cpu-B | 1611.32 | 1611.32 | — | — | — |
| solve 5000x5000 | cpu-A | 418.71 | 418.71 | — | — | — |
| solve 5000x5000 | cpu-B | 439.53 | 439.53 | — | — | — |
| eigh 3000x3000 | cpu-A | 1942.78 | 1942.78 | — | — | — |
| svd 3000x2000 | cpu-A | 1972.62 | 1972.62 | — | — | — |

### Speedups CPU-B vs CPU-A con IC 95% (computo puro = E2E en CPU)

| Carga | CPU-B vs CPU-A |
|---|---|
| matmul 6000x6000 | 0.91x [0.90, 0.91] † |
| solve 5000x5000 | 0.95x [0.95, 0.96] † |

## JAX vs CuPy vs C++ (ratio med(segundo)/med(primero); >1 = el primero mas rapido)

| Carga (FP32, Magi) | Comparacion | Computo | E2E |
|---|---|---|---|
| matmul 6000x6000 | jax_vs_cupy | 0.91x [0.90, 0.92] † | 0.74x [0.73, 0.74] † |
| matmul 6000x6000 | jax_vs_cpp | 0.90x [0.88, 0.91] † | 0.74x [0.73, 0.74] † |
| matmul 6000x6000 | cupy_vs_cpp | 1.00x [0.98, 1.01] | 1.00x [0.98, 1.00] |
| solve 5000x5000 | jax_vs_cupy | 0.95x [0.93, 1.05] | 0.95x [0.93, 1.02] |
| solve 5000x5000 | jax_vs_cpp | 0.92x [0.89, 0.93] † | 0.87x [0.84, 0.88] † |
| solve 5000x5000 | cupy_vs_cpp | 0.97x [0.87, 0.98] † | 0.91x [0.84, 0.92] † |
| eigh 3000x3000 | jax_vs_cupy | 1.00x [1.00, 1.00] | 0.96x [0.95, 0.96] † |
| eigh 3000x3000 | jax_vs_cpp | 0.99x [0.99, 0.99] | 0.95x [0.95, 0.95] † |
| eigh 3000x3000 | cupy_vs_cpp | 1.00x [1.00, 1.00] | 0.99x [0.99, 1.00] |
| svd 3000x2000 | jax_vs_cupy | 1.00x [1.00, 1.00] | 0.99x [0.99, 1.00] |
| svd 3000x2000 | jax_vs_cpp | 1.00x [1.00, 1.00] | 0.98x [0.98, 0.99] |
| svd 3000x2000 | cupy_vs_cpp | 1.00x [1.00, 1.00] | 0.99x [0.99, 0.99] |

Caveat SVD en C++: cuSOLVER `gesvd` (QR) frente a `gesdd` (divide y venceras) en JAX/CuPy/NumPy — los valores singulares coinciden dentro de tolerancia, pero los tiempos de SVD entre C++ y el resto no comparan el mismo algoritmo. Ademas el D2H de C++ en svd solo transfiere los valores singulares S (2000 flotantes, 0.02 ms) mientras JAX/CuPy transfieren U+S+Vt (~40 MB: U 24 MB + Vt 16 MB + S 8 KB): el E2E de svd en C++ no es comparable en transferencias; el contraste E2E valido en svd es JAX vs CuPy.

## FP64 vs FP32 (ratio med(FP64)/med(FP32); >1 = FP64 mas lento)

| Maquina | Carga | Variante | Computo | E2E |
|---|---|---|---|---|
| hal-9000 | matmul 6000x6000 | cpu-A | 2.05x [2.03, 2.07] (mas_lento) | 2.05x [2.03, 2.07] (mas_lento) |
| hal-9000 | matmul 6000x6000 | cpu-B | 2.11x [2.09, 2.12] (mas_lento) | 2.11x [2.09, 2.12] (mas_lento) |
| hal-9000 | solve 5000x5000 | cpu-A | 0.95x [0.94, 0.95] (mas_rapido) | 0.95x [0.94, 0.95] (mas_rapido) |
| hal-9000 | solve 5000x5000 | cpu-B | 0.93x [0.92, 0.93] (mas_rapido) | 0.93x [0.92, 0.93] (mas_rapido) |
| magi | matmul 6000x6000 | C++ | 22.83x [22.62, 23.21] (mas_lento) | 14.61x [14.52, 14.78] (mas_lento) |
| magi | matmul 6000x6000 | cpu-A | 2.01x [2.01, 2.01] (mas_lento) | 2.01x [2.01, 2.01] (mas_lento) |
| magi | matmul 6000x6000 | cpu-B | 2.08x [2.07, 2.09] (mas_lento) | 2.08x [2.07, 2.09] (mas_lento) |
| magi | matmul 6000x6000 | CuPy | 22.60x [22.35, 22.86] (mas_lento) | 14.49x [14.42, 14.67] (mas_lento) |
| magi | matmul 6000x6000 | JAX | 20.68x [20.55, 20.84] (mas_lento) | 11.23x [11.14, 11.28] (mas_lento) |
| magi | solve 5000x5000 | C++ | 10.07x [10.04, 10.25] (mas_lento) | 8.53x [8.51, 8.66] (mas_lento) |
| magi | solve 5000x5000 | cpu-A | 0.96x [0.96, 0.97] (mas_rapido) | 0.96x [0.96, 0.97] (mas_rapido) |
| magi | solve 5000x5000 | cpu-B | 0.97x [0.96, 0.97] (mas_rapido) | 0.97x [0.96, 0.97] (mas_rapido) |
| magi | solve 5000x5000 | CuPy | 9.81x [8.99, 9.90] (mas_lento) | 7.96x [7.45, 8.02] (mas_lento) |
| magi | solve 5000x5000 | JAX | 9.43x [9.23, 9.51] (mas_lento) | 7.64x [7.52, 7.68] (mas_lento) |

## Verificacion numerica (checksums)

**0 fallos de checksum en 46 registros de campana** (tolerancia FP32 1e-4, FP64 1e-11, referencia CPU-A FP64). Maximo error relativo en campana: 3.14e-07. El aviso del smoke de Magi (JAX svd FP32 con error relativo 8.89e-05, al limite de la tolerancia) **no se reprodujo** en campana: JAX svd FP32 a 3000x2000 dio 2.77e-07, igual que CuPy y C++ (2.77e-07).

## Termico y outliers

- **Magi (GTX 1070)**: temperatura pre/post por carga en `resultados/gpu/analisis_gpu.json` (`thermal`); en svd 40 °C pre -> 53 °C post, sin throttling (relojes SM 1847 MHz post).
- **t_compute sin outliers (solo variantes GPU)**: CV maxima 0.047 en campana GPU de Magi (solve CuPy/JAX, repeticion 1 a 1.09-1.11x de la mediana); max/med <= 1.11 en t_compute. La dispersion esta solo en las transferencias y es siempre la primera repeticion: C++ matmul D2H rep 1 a 2.70x de la mediana (CV 0.52), C++ eigh D2H rep 1 a 2.71x (CV 0.51), JAX/CuPy solve D2H rep 1 a 1.31-1.56x. Ninguna mueve medianas ni IQR. En CPU la dispersion es mayor (SVD CPU-A CV 0.087, eigh CPU-B CV 0.068, solve CPU-B FP64 max/med 1.17), por lo que esta frase vale solo para variantes GPU.

## Cobertura

- Magi: 32/32 JSONs GPU+CPU (4 cargas FP32 x 5 variantes + matmul/solve FP64 x 5 variantes). HAL: 14/14 JSONs de pata CPU (mismos tamanos; eigh/svd FP64 solo CPU-A, sin CPU-B). Total **46/46**, 7 repeticiones por configuracion, semilla 12345.
- HAL GPU excluida: 0 JSONs GPU de HAL en campana. Los JSON de smoke GPU de HAL (`/home/rixuko/gpu-benchmarks/resultados/gpu/smoke/hal-9000-*`) quedan como registro del fallo de VRAM y **no se publican**. Nota (2026-11-29): esa ruta vive en HAL, no en Magi, por lo que no es verificable desde Magi; verificada directamente en HAL ese dia: 25 JSON `hal-9000-*` en `smoke/` (6 C++, 8 CPU-A, 6 CPU-B, 5 CuPy).

Generado por `codigo-gpu/analisis_gpu.py` (resultados/gpu/analisis_gpu.json) + `graficas/generar_graficas_gpu.py`. Tabla v2: `tabla_resultados_v2.md` (no modificada).
