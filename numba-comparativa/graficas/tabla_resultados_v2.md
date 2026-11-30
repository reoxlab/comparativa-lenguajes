# Tabla de resultados v2 — Intel Python vs conda-forge vs ultimo stack

Mediana de **7 repeticiones** (segundos), semilla 12345, hilos fijados a nucleos fisicos (4 Magi, 6 HAL) salvo subcorrida ootb. Speedup = cociente de medianas con **IC 95% por bootstrap** (10 000 remuestreos, semilla 12345).

Definiciones: **A vs B** = med(B)/med(A), >1 = A (Intel) mas rapido — efecto Intel puro. **C vs B** = med(B)/med(C), >1 = C mas rapido — efecto de actualizar a Python 3.14 / numpy 2.5.5 / scipy 1.18.1. **C vs A** = med(A)/med(C), >1 = C mas rapido. **JIT** = med(C base)/med(C `PYTHON_JIT=1`), >1 = JIT mas rapido. **D vs C** = med(C)/med(D), >1 = D (3.14t sin GIL) mas rapido. **ootb** = med(fisico)/med(ootb), >1 = ootb mas rapido.

Empate tecnico: diferencia < 3% o IC 95% que incluye 1.0. En las columnas de speedup, `*` = diferencia significativa a favor del segundo ambiente de la pareja (el de la derecha en el encabezado), `†` = significativa a favor del primero; sin marca = empate tecnico.

Ambientes: **A** = `intel-python` (Python 3.11.11 Intel, MKL 2025.3.1, numba 0.68.1); **B** = `stock-311` (3.11.11 conda-forge, OpenBLAS, numba 0.68.1); **C** = `latest-314` (3.14.9 cp314, numpy 2.5.5, scipy 1.18.1, numba 0.68.1); **D** = `nogil-314t` (3.14.10 cp314t sin GIL, numpy/scipy por pip, sin numba).

## Magi (i7-7700, 4C/8T)

### Medianas (s)

| Carga | A | B | C | D | C + JIT |
|---|---|---|---|---|---|
| py_nbody | 5.114 | 5.016 | 4.541 | 5.818 | 4.050 |
| py_mandelbrot | 1.012 | 1.047 | 0.953 | 1.334 | 0.807 |
| py_spectral_norm | 2.447 | 2.363 | 1.913 | 2.390 | 1.818 |
| py_raytrace_oo | 0.289 | 0.294 | 0.242 | 0.308 | 0.245 |
| nb_raycast | 2.206 | 2.207 | 1.208 | — | — |
| nb_trans strict | 0.465 | 0.465 | 0.470 | — | — |
| nb_trans fast | 0.462 | 0.473 | 0.461 | — | — |
| nb_stencil2d | 1.069 | 1.069 | 1.069 | — | — |
| nb_mandelbrot | 1.112 | 1.111 | 1.128 | — | — |
| np_ufuncs | 0.214 | 0.770 | 0.805 | 0.808 | — |
| np_matmul | 1.956 | 2.028 | 2.022 | 2.018 | — |
| np_solve | 0.497 | 0.574 | 0.569 | 0.565 | — |
| np_eigh | 1.965 | 2.488 | 2.483 | 2.482 | — |
| np_svd | 2.414 | 3.766 | 3.769 | 3.770 | — |
| np_fft2 | 0.104 | 0.434 | 0.436 | 0.429 | — |
| sp_fft2_mt | 0.115 | 0.100 | 0.082 | 0.078 | — |
| sp_spsolve | 0.870 | 0.887 | 0.888 | 0.863 | — |
| sp_rosenbrock | 0.283 | 0.258 | 0.244 | 0.277 | — |

### Speedups con IC 95%

| Carga | A vs B | C vs B | C vs A | JIT (C) | D vs C |
|---|---|---|---|---|---|
| py_nbody | 0.98x [0.97, 0.99] | 1.10x [1.08, 1.12] * | 1.13x [1.10, 1.15] * | 1.12x [1.10, 1.15] * | 0.78x [0.76, 0.80] † |
| py_mandelbrot | 1.03x [0.94, 1.07] | 1.10x [1.09, 1.15] * | 1.06x [1.05, 1.18] * | 1.18x [1.16, 1.19] * | 0.71x [0.70, 0.72] † |
| py_spectral_norm | 0.97x [0.94, 0.98] † | 1.24x [1.13, 1.26] * | 1.28x [1.17, 1.32] * | 1.05x [1.04, 1.16] * | 0.80x [0.78, 0.88] † |
| py_raytrace_oo | 1.02x [1.00, 1.15] | 1.22x [1.17, 1.36] * | 1.20x [1.14, 1.21] * | 0.99x [0.98, 1.03] | 0.79x [0.74, 0.81] † |
| nb_raycast | 1.00x [0.93, 1.05] | 1.83x [1.78, 1.91] * | 1.83x [1.78, 1.96] * | — | — |
| nb_trans strict | 1.00x [0.99, 1.01] | 0.99x [0.85, 1.01] | 0.99x [0.85, 1.01] | — | — |
| nb_trans fast | 1.02x [0.86, 1.04] | 1.03x [1.00, 1.04] | 1.00x [0.99, 1.17] | — | — |
| nb_stencil2d | 1.00x [1.00, 1.00] | 1.00x [1.00, 1.00] | 1.00x [1.00, 1.00] | — | — |
| nb_mandelbrot | 1.00x [1.00, 1.01] | 0.99x [0.98, 0.99] | 0.99x [0.98, 0.99] | — | — |
| np_ufuncs | 3.60x [3.57, 3.63] * | 0.96x [0.93, 0.96] † | 0.27x [0.26, 0.27] † | — | 1.00x [0.99, 1.02] |
| np_matmul | 1.04x [1.02, 1.04] * | 1.00x [0.99, 1.01] | 0.97x [0.96, 0.98] † | — | 1.00x [1.00, 1.01] |
| np_solve | 1.16x [1.14, 1.16] * | 1.01x [1.00, 1.02] | 0.87x [0.87, 0.88] † | — | 1.01x [1.00, 1.01] |
| np_eigh | 1.27x [1.26, 1.27] * | 1.00x [1.00, 1.00] | 0.79x [0.79, 0.79] † | — | 1.00x [1.00, 1.00] |
| np_svd | 1.56x [1.55, 1.57] * | 1.00x [1.00, 1.01] | 0.64x [0.64, 0.64] † | — | 1.00x [1.00, 1.00] |
| np_fft2 | 4.18x [4.14, 4.66] * | 1.00x [0.95, 1.10] | 0.24x [0.22, 0.24] † | — | 1.02x [1.00, 1.06] |
| sp_fft2_mt | 0.87x [0.81, 0.89] † | 1.21x [1.17, 1.23] * | 1.39x [1.36, 1.48] * | — | 1.05x [1.03, 1.09] * |
| sp_spsolve | 1.02x [0.99, 1.05] | 1.00x [0.98, 1.02] | 0.98x [0.95, 1.00] | — | 1.03x [1.00, 1.05] |
| sp_rosenbrock | 0.91x [0.89, 0.96] † | 1.06x [1.03, 1.12] * | 1.16x [1.14, 1.19] * | — | 0.88x [0.85, 0.90] † |

### Out-of-the-box vs hilos fisicos (med(fisico)/med(ootb))

| Carga | A | B | C | D |
|---|---|---|---|---|
| np_matmul | 1.00x [1.00, 1.01] | 0.67x [0.66, 0.68] † | 0.67x [0.66, 0.68] † | 0.67x [0.66, 0.68] † |
| nb_raycast | 1.21x [1.21, 1.30] * | 1.21x [1.20, 1.27] * | 1.23x [1.22, 1.26] * | — |

## HAL (i5-11260H, 6C/12T)

### Medianas (s)

| Carga | A | B | C | D | C + JIT |
|---|---|---|---|---|---|
| py_nbody | 3.609 | 3.674 | 3.121 | 4.407 | 3.401 |
| py_mandelbrot | 0.788 | 0.790 | 0.697 | 0.978 | 0.556 |
| py_spectral_norm | 1.632 | 1.721 | 1.409 | 1.663 | 1.275 |
| py_raytrace_oo | 0.231 | 0.233 | 0.181 | 0.234 | 0.178 |
| nb_raycast | 0.885 | 0.881 | 0.721 | — | — |
| nb_trans strict | 0.363 | 0.364 | 0.364 | — | — |
| nb_trans fast | 0.364 | 0.363 | 0.362 | — | — |
| nb_stencil2d | 1.784 | 1.787 | 1.777 | — | — |
| nb_mandelbrot | 1.057 | 1.065 | 1.059 | — | — |
| np_ufuncs | 0.405 | 0.621 | 0.622 | 0.637 | — |
| np_matmul | 1.474 | 1.564 | 1.576 | 1.580 | — |
| np_solve | 0.421 | 0.452 | 0.452 | 0.447 | — |
| np_eigh | 1.948 | 2.732 | 2.747 | 2.782 | — |
| np_svd | 2.009 | 4.505 | 4.521 | 4.525 | — |
| np_fft2 | 0.168 | 0.506 | 0.515 | 0.511 | — |
| sp_fft2_mt | 0.204 | 0.190 | 0.122 | 0.124 | — |
| sp_spsolve | 0.688 | 0.726 | 0.727 | 0.686 | — |
| sp_rosenbrock | 0.191 | 0.178 | 0.173 | 0.201 | — |

### Speedups con IC 95%

| Carga | A vs B | C vs B | C vs A | JIT (C) | D vs C |
|---|---|---|---|---|---|
| py_nbody | 1.02x [0.97, 1.03] | 1.18x [1.11, 1.20] * | 1.16x [1.10, 1.21] * | 0.92x [0.90, 0.96] † | 0.71x [0.70, 0.74] † |
| py_mandelbrot | 1.00x [0.96, 1.04] | 1.13x [1.09, 1.15] * | 1.13x [1.07, 1.18] * | 1.25x [1.24, 1.29] * | 0.71x [0.70, 0.74] † |
| py_spectral_norm | 1.05x [1.04, 1.09] * | 1.22x [1.21, 1.25] * | 1.16x [1.14, 1.18] * | 1.10x [1.09, 1.11] * | 0.85x [0.83, 0.86] † |
| py_raytrace_oo | 1.01x [0.99, 1.03] | 1.28x [1.25, 1.31] * | 1.27x [1.24, 1.30] * | 1.01x [0.99, 1.03] | 0.77x [0.76, 0.78] † |
| nb_raycast | 1.00x [0.99, 1.02] | 1.22x [1.20, 1.24] * | 1.23x [1.20, 1.24] * | — | — |
| nb_trans strict | 1.00x [1.00, 1.02] | 1.00x [0.97, 1.02] | 1.00x [0.98, 1.00] | — | — |
| nb_trans fast | 1.00x [0.99, 1.01] | 1.00x [1.00, 1.02] | 1.00x [1.00, 1.02] | — | — |
| nb_stencil2d | 1.00x [0.86, 1.28] | 1.01x [0.85, 1.30] | 1.00x [0.79, 1.28] | — | — |
| nb_mandelbrot | 1.01x [1.00, 1.01] | 1.01x [0.99, 1.01] | 1.00x [0.99, 1.01] | — | — |
| np_ufuncs | 1.53x [1.49, 1.58] * | 1.00x [0.98, 1.01] | 0.65x [0.63, 0.67] † | — | 0.98x [0.95, 0.99] |
| np_matmul | 1.06x [1.04, 1.11] * | 0.99x [0.97, 1.04] | 0.94x [0.91, 0.96] † | — | 1.00x [0.95, 1.02] |
| np_solve | 1.07x [1.03, 1.10] * | 1.00x [0.94, 1.03] | 0.93x [0.90, 0.95] † | — | 1.01x [0.98, 1.06] |
| np_eigh | 1.40x [1.38, 1.45] * | 0.99x [0.98, 1.09] | 0.71x [0.69, 0.77] † | — | 0.99x [0.91, 1.00] |
| np_svd | 2.24x [2.19, 2.37] * | 1.00x [0.97, 1.04] | 0.44x [0.43, 0.45] † | — | 1.00x [0.98, 1.04] |
| np_fft2 | 3.01x [2.86, 3.29] * | 0.98x [0.93, 1.02] | 0.33x [0.29, 0.34] † | — | 1.01x [0.96, 1.06] |
| sp_fft2_mt | 0.93x [0.83, 1.04] | 1.55x [1.31, 1.71] * | 1.67x [1.41, 1.82] * | — | 0.99x [0.87, 1.15] |
| sp_spsolve | 1.06x [1.04, 1.07] * | 1.00x [0.99, 1.01] | 0.95x [0.93, 0.96] † | — | 1.06x [1.02, 1.06] * |
| sp_rosenbrock | 0.93x [0.93, 0.95] † | 1.03x [0.99, 1.04] | 1.11x [1.06, 1.12] * | — | 0.86x [0.84, 0.89] † |

### Out-of-the-box vs hilos fisicos (med(fisico)/med(ootb))

| Carga | A | B | C | D |
|---|---|---|---|---|
| np_matmul | 0.99x [0.98, 1.01] | 0.93x [0.91, 0.96] † | 0.93x [0.93, 0.96] † | 0.93x [0.93, 0.98] † |
| nb_raycast | 1.07x [1.06, 1.08] * | 1.06x [1.06, 1.08] * | 1.13x [1.12, 1.16] * | — |

## Verificacion numerica (checksums)

Checksum entero de `nb_mandelbrot` (suma de iteraciones, 4000x3000, maxiter 200): **A = B = 456390544, C = 456390529 en ambas maquinas** — diferencia de 15 unidades (3.3e-8 relativa), determinista en las 7 repeticiones de cada ambiente. El kernel usa `prange` con `fastmath=True`, asi que el resultado depende del codegen LLVM; la diferencia es efecto de version (build py314), no de Intel: A y B coinciden exactamente pese a llevar distinto BLAS y distinto threading layer (TBB vs OpenMP). No afecta a los tiempos: el trabajo es el mismo en los tres ambientes.

`sp_rosenbrock_lbfgsb` (valor final de la funcion, n=300): Magi **A = 0.50712** frente a **B = C = D = 0.50845** (2.6e-3 relativa); HAL **A = 0.50737** frente a B = C = 0.50802 y D = 0.50841. Solo el ambiente Intel/MKL converge a otro optimo (misma semilla, mismo punto inicial): es diferencia de ruta del optimizador, no un dato de velocidad, y contamina la comparacion de tiempos de esa carga en A (A hace otro trabajo). Todos los demas checksums coinciden entre ambientes dentro de tolerancia.

## Termico y outliers

- **Magi**: T maxima 69 °C en toda la campana (2 h 07 min, 546/546 ejecuciones OK). Sin throttling.
- **HAL**: T despues maxima 100 °C; 7 repeticiones terminaron a >= 100 °C y 35 a >= 95 °C (de 546 ejecuciones). De los 349 cooldowns, 15 llegaron al tope de 45 s sin bajar de 55 °C (mediana de espera 5 s). Cruce con los tiempos: las repeticiones calientes (>= 95 °C) corrieron a 0.98–1.04x de la mediana de su carga — sin penalizacion visible en el tiempo —, asi que no hay evidencia de throttling en las medianas; el calor es real pero no se traduce en lentitud medida. Las lecturas de frecuencia media (~1.1–1.4 GHz en HAL) mezclan nucleos en reposo y no permiten afirmar ni negar bajada de frecuencia por si solas.
- **Outliers**: max/med hasta 1.68 (Magi C `np_solve`, rep 1). La mayoria son repeticion 1 o 2 aislada (calentamiento de paginas/pools); hay casos en rep 3–4 (p. ej. HAL B `py_spectral_norm` rep 4, 1.24x). Ninguno mueve medianas ni IQR: las estadisticas primarias son robustas.

## Cobertura

- Magi: 546/546 ejecuciones OK en 2 h 07 min (base 469 + JIT 28 + ootb 49). HAL: 546 ejecuciones, 0 fallos, en 1 h 49 min. Grupo 2 (numba) no existe en D (sin numba en cp314t): 5 cargas `skipped` por maquina, registradas como tales, no como ceros.
- SVML: auditoria del ensamblado de `nb_trascendentes_fast`: **0 simbolos `__svml_*` en los tres ambientes** (numba 0.68.1), aunque `libsvml.so` esta presente en A. El mito SVML queda descartado tambien en la v2: A y B empatan en las cargas de trascendentes de numba en ambas maquinas.
- Threading layer de numba: A = TBB, B = C = OpenMP; `NUMBA_NUM_THREADS` = nucleos fisicos en base.

Generado por `analisis_v2.py` (resultados/analisis_v2.json) + `generar_graficas_v2.py`. Tabla v1: `tabla_resultados.md` (no modificada).
