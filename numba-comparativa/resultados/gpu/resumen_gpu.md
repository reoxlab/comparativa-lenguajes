# Resumen — fase GPU: JAX vs CuPy vs C++ cuBLAS/cuSOLVER (y CPU vs GPU)

Campana completa (7 reps, semilla 12345, mediana primaria,
IC 95% por bootstrap con 10000 remuestreos, semilla 12345). Precision FP32
con TF32 desactivado en JAX/CuPy/C++; subcampana FP64 en
matmul y solve. Tiempos en ms. Speedup = cociente de medianas;
empate tecnico si la diferencia es < 3% o el IC 95% incluye 1.0.

> ADVERTENCIA: esta comparativa evalua plataformas
> heterogeneas completas (CPU de 4/6 nucleos frente a GPU
> discreta Pascal/Ampere con distinto ancho de banda,
> jerarquia de memoria y bus PCIe) bajo precision
> equivalente; no constituye una comparacion aislada de
> librerias ni deben compararse cifras absolutas entre
> Magi y HAL. Magi: i7-7700 4C/8T, 30 GB RAM, GTX 1070
> 8 GB. HAL: i5-11260H 6C/12T, 18 GB RAM, RTX 3050 Laptop
> 4 GB. La comparacion Magi vs HAL es a nivel de sistema,
> no un duelo puro GPU contra GPU.

## HAL: GPU excluida por VRAM defectuosa

La RTX 3050 Laptop de HAL tiene la VRAM defectuosa
(errores de bits deterministas en round-trip H2D->D2H,
verificado en CuPy/JAX y en C++ CUDA puro; ver
04-benchmarks-gpu-plan.md). Ningun numero GPU de HAL es
fiable: HAL aporta solo su pata CPU (MKL/OpenBLAS). La
comparacion GTX 1070 vs RTX 3050 queda BLOQUEADA hasta
diagnostico/reparacion de la VRAM de HAL.

## Checksums: 0 fuera de tolerancia

Maximo error relativo en campana: 3.14e-07 (tolerancia FP32 1e-4, FP64 1e-11). El aviso del smoke de Magi (JAX svd FP32 al limite, 8.89e-05) NO se reprodujo en campana: JAX svd FP32 a 3000x2000 dio 2.77e-07, igual que CuPy y C++.

### hal-9000 — matmul 6000x6000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 714.35 | 714.35 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 764.11 | 764.11 | — | 0.93x [0.92, 0.95] | 0.93x [0.92, 0.95] | ref | ref |

### hal-9000 — matmul 6000x6000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1467.31 | 1467.31 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 1611.32 | 1611.32 | — | 0.91x [0.90, 0.91] | 0.91x [0.90, 0.91] | ref | ref |

### hal-9000 — solve 5000x5000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 442.64 | 442.64 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 474.13 | 474.13 | — | 0.93x [0.93, 0.94] | 0.93x [0.93, 0.94] | ref | ref |

### hal-9000 — solve 5000x5000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 418.71 | 418.71 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 439.53 | 439.53 | — | 0.95x [0.95, 0.96] | 0.95x [0.95, 0.96] | ref | ref |

### hal-9000 — eigh 3000x3000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1961.75 | 1961.75 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 2802.98 | 2802.98 | — | 0.70x [0.69, 0.72] | 0.70x [0.69, 0.72] | ref | ref |

### hal-9000 — eigh 3000x3000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1942.78 | 1942.78 | — | ref | ref | ref | ref |

### hal-9000 — svd 3000x2000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1959.65 | 1959.65 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 4554.75 | 4554.75 | — | 0.43x [0.42, 0.43] | 0.43x [0.42, 0.43] | ref | ref |

### hal-9000 — svd 3000x2000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1972.62 | 1972.62 | — | ref | ref | ref | ref |

### magi — matmul 6000x6000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ cuBLAS/cuSOLVER | 92.01 | 151.61 | 39.3% | 10.59x [10.49, 10.78] | 6.43x [6.38, 6.50] | 10.58x [10.47, 10.76] | 6.42x [6.37, 6.49] |
| CuPy | 92.18 | 152.31 | 39.5% | 10.57x [10.45, 10.61] | 6.40x [6.36, 6.41] | 10.56x [10.44, 10.59] | 6.39x [6.36, 6.40] |
| JAX | 101.71 | 205.98 | 50.8% | 9.58x [9.52, 9.62] | 4.73x [4.69, 4.74] | 9.57x [9.50, 9.61] | 4.72x [4.68, 4.74] |
| CPU-B (OpenBLAS) | 973.21 | 973.21 | — | 1.00x [1.00, 1.00] | 1.00x [1.00, 1.00] | ref | ref |
| CPU-A (MKL) | 974.67 | 974.67 | — | ref | ref | ref | ref |

### magi — matmul 6000x6000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1958.92 | 1958.92 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 2026.06 | 2026.06 | — | 0.97x [0.97, 0.97] | 0.97x [0.97, 0.97] | ref | ref |
| CuPy | 2082.80 | 2206.97 | 5.6% | 0.94x [0.93, 0.94] | 0.89x [0.88, 0.89] | 0.97x [0.96, 0.97] | 0.92x [0.91, 0.92] |
| C++ cuBLAS/cuSOLVER | 2100.71 | 2215.65 | 5.2% | 0.93x [0.93, 0.93] | 0.88x [0.88, 0.89] | 0.96x [0.96, 0.97] | 0.91x [0.91, 0.92] |
| JAX | 2103.66 | 2313.26 | 8.9% | 0.93x [0.93, 0.93] | 0.85x [0.84, 0.85] | 0.96x [0.96, 0.96] | 0.88x [0.87, 0.88] |

### magi — solve 5000x5000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ cuBLAS/cuSOLVER | 47.35 | 58.47 | 19.0% | 10.82x [10.79, 11.07] | 8.76x [8.74, 8.93] | 12.43x [12.37, 12.68] | 10.07x [10.02, 10.23] |
| CuPy | 48.85 | 64.02 | 23.6% | 10.49x [9.60, 10.63] | 8.00x [7.50, 8.11] | 12.05x [11.02, 12.17] | 9.20x [8.60, 9.29] |
| JAX | 51.27 | 67.31 | 23.9% | 9.99x [9.78, 10.13] | 7.61x [7.49, 7.69] | 11.48x [11.23, 11.59] | 8.75x [8.59, 8.81] |
| CPU-A (MKL) | 512.44 | 512.44 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 588.70 | 588.70 | — | 0.87x [0.87, 0.88] | 0.87x [0.87, 0.88] | ref | ref |

### magi — solve 5000x5000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 494.44 | 494.44 | — | ref | ref | ref | ref |
| C++ cuBLAS/cuSOLVER | 476.85 | 498.89 | 4.4% | 1.04x [1.04, 1.05] | 0.99x [0.99, 1.00] | 1.19x [1.19, 1.20] | 1.14x [1.14, 1.15] |
| CuPy | 479.46 | 509.30 | 5.8% | 1.03x [1.03, 1.04] | 0.97x [0.97, 0.98] | 1.19x [1.19, 1.19] | 1.12x [1.12, 1.12] |
| JAX | 483.53 | 514.05 | 5.9% | 1.02x [1.02, 1.03] | 0.96x [0.96, 0.97] | 1.18x [1.18, 1.18] | 1.11x [1.11, 1.11] |
| CPU-B (OpenBLAS) | 569.39 | 569.39 | — | 0.87x [0.86, 0.88] | 0.87x [0.86, 0.88] | ref | ref |

### magi — eigh 3000x3000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ cuBLAS/cuSOLVER | 298.42 | 309.44 | 3.6% | 6.63x [6.63, 6.64] | 6.40x [6.37, 6.41] | 9.11x [8.41, 9.79] | 8.79x [8.11, 9.44] |
| CuPy | 299.36 | 311.90 | 4.0% | 6.61x [6.60, 6.63] | 6.35x [6.34, 6.36] | 9.08x [8.38, 9.76] | 8.72x [8.04, 9.37] |
| JAX | 300.05 | 325.98 | 7.9% | 6.60x [6.59, 6.61] | 6.07x [6.06, 6.08] | 9.06x [8.36, 9.74] | 8.34x [7.69, 8.96] |
| CPU-A (MKL) | 1979.39 | 1979.39 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 2718.68 | 2718.68 | — | 0.73x [0.68, 0.79] | 0.73x [0.68, 0.79] | ref | ref |

### magi — eigh 3000x3000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 1963.43 | 1963.43 | — | ref | ref | ref | ref |

### magi — svd 3000x2000 float32

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ cuBLAS/cuSOLVER | 1031.35 | 1034.05 | 0.3% | 2.70x [2.35, 2.78] | 2.69x [2.35, 2.77] | 3.68x [3.67, 3.69] | 3.67x [3.66, 3.68] |
| CuPy | 1031.01 | 1042.20 | 1.2% | 2.70x [2.36, 2.78] | 2.67x [2.33, 2.75] | 3.68x [3.68, 3.69] | 3.64x [3.63, 3.65] |
| JAX | 1027.70 | 1053.67 | 2.5% | 2.71x [2.36, 2.78] | 2.64x [2.30, 2.73] | 3.69x [3.67, 3.70] | 3.60x [3.59, 3.64] |
| CPU-A (MKL) | 2784.81 | 2784.81 | — | ref | ref | ref | ref |
| CPU-B (OpenBLAS) | 3796.96 | 3796.96 | — | 0.73x [0.64, 0.75] | 0.73x [0.64, 0.75] | ref | ref |

> ADVERTENCIA (SVD bimodal): la referencia CPU-A de SVD en Magi es bimodal y la mediana 2784.81 ms cae en el cluster lento (reps 1-3 ~2430 ms, reps 4-7 ~2790-2940 ms; HAL no muestra ese salto). Con el cluster rapido (~2430 ms) el speedup de computo puro seria ~2.36x, el limite inferior del IC [2.35, 2.78]: el IC ancho refleja la bimodalidad de la referencia, no dispersion de la GPU.

### magi — svd 3000x2000 float64

| variante | compute ms | e2e ms | transf. % e2e | speedup compute vs CPU-A | speedup e2e vs CPU-A | speedup compute vs CPU-B | speedup e2e vs CPU-B |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU-A (MKL) | 2421.67 | 2421.67 | — | ref | ref | ref | ref |

## JAX vs CuPy vs C++ (ratio med(segundo)/med(primero); >1 = el primero mas rapido; excepcion: las filas `d2h_*` usan la convencion inversa, med(JAX)/med(otro), >1 = JAX mas lento)

### magi|eigh|float32

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 1.00x | [1.00, 1.00] | empate |
| jax_vs_cupy | e2e | 0.96x | [0.95, 0.96] | pierde |
| jax_vs_cpp | compute | 0.99x | [0.99, 0.99] | empate |
| jax_vs_cpp | e2e | 0.95x | [0.95, 0.95] | pierde |
| cupy_vs_cpp | compute | 1.00x | [1.00, 1.00] | empate |
| cupy_vs_cpp | e2e | 0.99x | [0.99, 1.00] | empate |
| d2h_jax_vs_cupy | d2h | 2.94x | [2.80, 3.03] | mas_lento |
| d2h_jax_vs_cpp | d2h | 2.83x | [2.48, 2.89] | mas_lento |

### magi|matmul|float32

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 0.91x | [0.90, 0.92] | pierde |
| jax_vs_cupy | e2e | 0.74x | [0.73, 0.74] | pierde |
| jax_vs_cpp | compute | 0.90x | [0.88, 0.91] | pierde |
| jax_vs_cpp | e2e | 0.74x | [0.73, 0.74] | pierde |
| cupy_vs_cpp | compute | 1.00x | [0.98, 1.01] | empate |
| cupy_vs_cpp | e2e | 1.00x | [0.98, 1.00] | empate |
| d2h_jax_vs_cupy | d2h | 3.40x | [3.33, 3.41] | mas_lento |
| d2h_jax_vs_cpp | d2h | 2.67x | [2.63, 2.68] | mas_lento |

### magi|matmul|float64

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 0.99x | [0.98, 1.00] | empate |
| jax_vs_cupy | e2e | 0.95x | [0.95, 0.97] | pierde |
| jax_vs_cpp | compute | 1.00x | [0.99, 1.00] | empate |
| jax_vs_cpp | e2e | 0.96x | [0.95, 0.96] | pierde |
| cupy_vs_cpp | compute | 1.01x | [1.00, 1.01] | empate |
| cupy_vs_cpp | e2e | 1.00x | [0.99, 1.01] | empate |
| d2h_jax_vs_cupy | d2h | 3.36x | [3.33, 3.42] | mas_lento |
| d2h_jax_vs_cpp | d2h | 2.82x | [2.81, 2.87] | mas_lento |

### magi|solve|float32

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 0.95x | [0.93, 1.05] | empate |
| jax_vs_cupy | e2e | 0.95x | [0.93, 1.02] | empate |
| jax_vs_cpp | compute | 0.92x | [0.89, 0.93] | pierde |
| jax_vs_cpp | e2e | 0.87x | [0.84, 0.88] | pierde |
| cupy_vs_cpp | compute | 0.97x | [0.87, 0.98] | pierde |
| cupy_vs_cpp | e2e | 0.91x | [0.84, 0.92] | pierde |
| d2h_jax_vs_cupy | d2h | 14.91x | [9.57, 16.74] | mas_lento |
| d2h_jax_vs_cpp | d2h | 33.62x | [30.92, 36.75] | mas_lento |

### magi|solve|float64

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 0.99x | [0.99, 0.99] | empate |
| jax_vs_cupy | e2e | 0.99x | [0.99, 0.99] | empate |
| jax_vs_cpp | compute | 0.99x | [0.98, 0.99] | empate |
| jax_vs_cpp | e2e | 0.97x | [0.97, 0.97] | empate |
| cupy_vs_cpp | compute | 0.99x | [0.99, 1.00] | empate |
| cupy_vs_cpp | e2e | 0.98x | [0.98, 0.98] | empate |
| d2h_jax_vs_cupy | d2h | 10.04x | [6.80, 12.15] | mas_lento |
| d2h_jax_vs_cpp | d2h | 22.29x | [14.33, 24.82] | mas_lento |

### magi|svd|float32

| comparacion | metrica | ratio | IC 95% | clase |
|---|---|---:|---|---|
| jax_vs_cupy | compute | 1.00x | [1.00, 1.00] | empate |
| jax_vs_cupy | e2e | 0.99x | [0.99, 1.00] | empate |
| jax_vs_cpp | compute | 1.00x | [1.00, 1.00] | empate |
| jax_vs_cpp | e2e | 0.98x | [0.98, 0.99] | empate |
| cupy_vs_cpp | compute | 1.00x | [1.00, 1.00] | empate |
| cupy_vs_cpp | e2e | 0.99x | [0.99, 0.99] | empate |
| d2h_jax_vs_cupy | d2h | 2.75x | [0.98, 4.09] | empate |
| d2h_jax_vs_cpp | d2h | 1339.03x | [425.54, 1392.53] | mas_lento |

## FP64 vs FP32 (ratio med(fp64)/med(fp32); >1 = FP64 mas lento)

- hal-9000|matmul|cpu-A: compute: 2.05x [2.03, 2.07] (mas_lento); e2e: 2.05x [2.03, 2.07] (mas_lento)
- hal-9000|matmul|cpu-B: compute: 2.11x [2.09, 2.12] (mas_lento); e2e: 2.11x [2.09, 2.12] (mas_lento)
- hal-9000|solve|cpu-A: compute: 0.95x [0.94, 0.95] (mas_rapido); e2e: 0.95x [0.94, 0.95] (mas_rapido)
- hal-9000|solve|cpu-B: compute: 0.93x [0.92, 0.93] (mas_rapido); e2e: 0.93x [0.92, 0.93] (mas_rapido)
- magi|matmul|cpp: compute: 22.83x [22.62, 23.21] (mas_lento); e2e: 14.61x [14.52, 14.78] (mas_lento)
- magi|matmul|cpu-A: compute: 2.01x [2.01, 2.01] (mas_lento); e2e: 2.01x [2.01, 2.01] (mas_lento)
- magi|matmul|cpu-B: compute: 2.08x [2.07, 2.09] (mas_lento); e2e: 2.08x [2.07, 2.09] (mas_lento)
- magi|matmul|cupy: compute: 22.60x [22.35, 22.86] (mas_lento); e2e: 14.49x [14.42, 14.67] (mas_lento)
- magi|matmul|jax: compute: 20.68x [20.55, 20.84] (mas_lento); e2e: 11.23x [11.14, 11.28] (mas_lento)
- magi|solve|cpp: compute: 10.07x [10.04, 10.25] (mas_lento); e2e: 8.53x [8.51, 8.66] (mas_lento)
- magi|solve|cpu-A: compute: 0.96x [0.96, 0.97] (mas_rapido); e2e: 0.96x [0.96, 0.97] (mas_rapido)
- magi|solve|cpu-B: compute: 0.97x [0.96, 0.97] (mas_rapido); e2e: 0.97x [0.96, 0.97] (mas_rapido)
- magi|solve|cupy: compute: 9.81x [8.99, 9.90] (mas_lento); e2e: 7.96x [7.45, 8.02] (mas_lento)
- magi|solve|jax: compute: 9.43x [9.23, 9.51] (mas_lento); e2e: 7.64x [7.52, 7.68] (mas_lento)

Nota: el ratio FP64/FP32 en SVD CPU-A seria 0.87x (2421.67 ms / 2784.81 ms), artefacto del mismo salto bimodal de la referencia FP32; no se publica porque el analisis solo calcula ratios FP64 para matmul y solve.

## Termico GPU (Magi, GTX 1070)

- magi|eigh|float32|cpp: 49.0 °C pre -> 59.0 °C post
- magi|eigh|float32|cupy: 48.0 °C pre -> 57.0 °C post
- magi|eigh|float32|jax: 44.0 °C pre -> 55.0 °C post
- magi|matmul|float32|cpp: 52.0 °C pre -> 60.0 °C post
- magi|matmul|float32|cupy: 47.0 °C pre -> 53.0 °C post
- magi|matmul|float32|jax: 29.0 °C pre -> 38.0 °C post
- magi|matmul|float64|cpp: 53.0 °C pre -> 61.0 °C post
- magi|matmul|float64|cupy: 46.0 °C pre -> 58.0 °C post
- magi|matmul|float64|jax: 32.0 °C pre -> 52.0 °C post
- magi|solve|float32|cpp: 49.0 °C pre -> 56.0 °C post
- magi|solve|float32|cupy: 43.0 °C pre -> 53.0 °C post
- magi|solve|float32|jax: 44.0 °C pre -> 52.0 °C post
- magi|solve|float64|cpp: 50.0 °C pre -> 57.0 °C post
- magi|solve|float64|cupy: 46.0 °C pre -> 56.0 °C post
- magi|solve|float64|jax: 47.0 °C pre -> 57.0 °C post
- magi|svd|float32|cpp: 51.0 °C pre -> 59.0 °C post
- magi|svd|float32|cupy: 47.0 °C pre -> 56.0 °C post
- magi|svd|float32|jax: 40.0 °C pre -> 53.0 °C post
