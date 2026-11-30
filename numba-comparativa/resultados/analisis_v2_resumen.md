# Analisis v2 — resumen estadistico (generado por script)

Mediana de 7 repeticiones; speedup = med(ref)/med(x), IC 95% por bootstrap (10 000 remuestreos, semilla 12345).
Empate tecnico: |ratio-1| < 3% o IC 95% que incluye 1.0.

## MAGI

### A_vs_B (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 1.001 | [0.995, 1.002] | empate |
| nb_raycast | 1.000 | [0.956, 1.074] | empate |
| nb_stencil2d | 1.000 | [0.998, 1.002] | empate |
| nb_trascendentes_fast | 0.978 | [0.961, 1.162] | empate |
| nb_trascendentes_strict | 1.001 | [0.990, 1.008] | empate |
| np_eigh | 0.790 | [0.787, 0.792] | pierde |
| np_fft2 | 0.239 | [0.215, 0.241] | pierde |
| np_matmul | 0.964 | [0.959, 0.976] | pierde |
| np_solve | 0.866 | [0.862, 0.875] | pierde |
| np_svd | 0.641 | [0.637, 0.644] | pierde |
| np_ufuncs_trascendentes | 0.278 | [0.276, 0.280] | pierde |
| py_mandelbrot | 0.967 | [0.933, 1.061] | empate |
| py_nbody | 1.019 | [1.006, 1.035] | empate |
| py_raytrace_oo | 0.982 | [0.868, 1.002] | empate |
| py_spectral_norm | 1.036 | [1.019, 1.069] | gana |
| sp_fft2_mt | 1.151 | [1.128, 1.229] | gana |
| sp_rosenbrock_lbfgsb | 1.096 | [1.040, 1.126] | gana |
| sp_spsolve_poisson | 0.980 | [0.952, 1.009] | empate |

### B_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 0.985 | [0.984, 0.992] | empate |
| nb_raycast | 1.827 | [1.780, 1.912] | gana |
| nb_stencil2d | 1.000 | [0.998, 1.003] | empate |
| nb_trascendentes_fast | 1.025 | [1.001, 1.041] | empate |
| nb_trascendentes_strict | 0.988 | [0.854, 1.011] | empate |
| np_eigh | 1.002 | [0.999, 1.004] | empate |
| np_fft2 | 0.996 | [0.954, 1.099] | empate |
| np_matmul | 1.003 | [0.994, 1.012] | empate |
| np_solve | 1.009 | [0.998, 1.016] | empate |
| np_svd | 0.999 | [0.996, 1.006] | empate |
| np_ufuncs_trascendentes | 0.956 | [0.932, 0.962] | pierde |
| py_mandelbrot | 1.098 | [1.089, 1.153] | gana |
| py_nbody | 1.105 | [1.081, 1.125] | gana |
| py_raytrace_oo | 1.217 | [1.170, 1.362] | gana |
| py_spectral_norm | 1.235 | [1.127, 1.256] | gana |
| sp_fft2_mt | 1.211 | [1.169, 1.230] | gana |
| sp_rosenbrock_lbfgsb | 1.058 | [1.030, 1.120] | gana |
| sp_spsolve_poisson | 0.999 | [0.976, 1.021] | empate |

### A_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 0.986 | [0.984, 0.988] | empate |
| nb_raycast | 1.826 | [1.781, 1.962] | gana |
| nb_stencil2d | 1.000 | [0.998, 1.003] | empate |
| nb_trascendentes_fast | 1.003 | [0.993, 1.173] | empate |
| nb_trascendentes_strict | 0.989 | [0.854, 1.011] | empate |
| np_eigh | 0.791 | [0.788, 0.793] | pierde |
| np_fft2 | 0.238 | [0.225, 0.242] | pierde |
| np_matmul | 0.967 | [0.962, 0.977] | pierde |
| np_solve | 0.874 | [0.867, 0.884] | pierde |
| np_svd | 0.640 | [0.637, 0.643] | pierde |
| np_ufuncs_trascendentes | 0.266 | [0.259, 0.267] | pierde |
| py_mandelbrot | 1.061 | [1.054, 1.180] | gana |
| py_nbody | 1.126 | [1.099, 1.146] | gana |
| py_raytrace_oo | 1.195 | [1.142, 1.209] | gana |
| py_spectral_norm | 1.280 | [1.166, 1.323] | gana |
| sp_fft2_mt | 1.394 | [1.360, 1.478] | gana |
| sp_rosenbrock_lbfgsb | 1.159 | [1.140, 1.191] | gana |
| sp_spsolve_poisson | 0.979 | [0.950, 1.005] | empate |

### D_vs_B (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| np_eigh | 1.002 | [0.998, 1.005] | empate |
| np_fft2 | 1.012 | [1.004, 1.112] | empate |
| np_matmul | 1.005 | [0.996, 1.010] | empate |
| np_solve | 1.016 | [1.005, 1.021] | empate |
| np_svd | 0.999 | [0.995, 1.007] | empate |
| np_ufuncs_trascendentes | 0.953 | [0.943, 0.961] | pierde |
| py_mandelbrot | 0.784 | [0.774, 0.814] | pierde |
| py_nbody | 0.862 | [0.839, 0.873] | pierde |
| py_raytrace_oo | 0.956 | [0.898, 1.068] | empate |
| py_spectral_norm | 0.989 | [0.969, 1.006] | empate |
| sp_fft2_mt | 1.272 | [1.243, 1.314] | gana |
| sp_rosenbrock_lbfgsb | 0.931 | [0.903, 0.984] | pierde |
| sp_spsolve_poisson | 1.028 | [0.993, 1.042] | empate |

### D_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| np_eigh | 1.001 | [0.997, 1.004] | empate |
| np_fft2 | 1.016 | [1.000, 1.062] | empate |
| np_matmul | 1.002 | [0.995, 1.007] | empate |
| np_solve | 1.007 | [1.000, 1.015] | empate |
| np_svd | 1.000 | [0.995, 1.004] | empate |
| np_ufuncs_trascendentes | 0.996 | [0.991, 1.025] | empate |
| py_mandelbrot | 0.715 | [0.696, 0.723] | pierde |
| py_nbody | 0.781 | [0.760, 0.798] | pierde |
| py_raytrace_oo | 0.785 | [0.744, 0.810] | pierde |
| py_spectral_norm | 0.800 | [0.783, 0.880] | pierde |
| sp_fft2_mt | 1.050 | [1.031, 1.090] | gana |
| sp_rosenbrock_lbfgsb | 0.880 | [0.854, 0.899] | pierde |
| sp_spsolve_poisson | 1.029 | [0.998, 1.048] | empate |

### Cjit1_vs_Cbase (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| py_mandelbrot | 1.182 | [1.157, 1.195] | gana |
| py_nbody | 1.121 | [1.100, 1.152] | gana |
| py_raytrace_oo | 0.987 | [0.981, 1.030] | empate |
| py_spectral_norm | 1.052 | [1.045, 1.164] | gana |

### ootb_vs_phys_A

- nb_raycast: 1.209 [1.208, 1.300] gana
- np_matmul: 1.001 [1.000, 1.008] empate

### ootb_vs_phys_B

- nb_raycast: 1.210 [1.205, 1.266] gana
- np_matmul: 0.669 [0.660, 0.681] pierde

### ootb_vs_phys_C

- nb_raycast: 1.228 [1.222, 1.259] gana
- np_matmul: 0.667 [0.655, 0.678] pierde

### ootb_vs_phys_D

- np_matmul: 0.674 [0.663, 0.676] pierde

## HAL

### A_vs_B (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 0.993 | [0.988, 1.005] | empate |
| nb_raycast | 1.005 | [0.985, 1.013] | empate |
| nb_stencil2d | 0.998 | [0.782, 1.159] | empate |
| nb_trascendentes_fast | 1.002 | [0.990, 1.013] | empate |
| nb_trascendentes_strict | 0.998 | [0.980, 1.005] | empate |
| np_eigh | 0.713 | [0.689, 0.726] | pierde |
| np_fft2 | 0.332 | [0.304, 0.350] | pierde |
| np_matmul | 0.943 | [0.902, 0.962] | pierde |
| np_solve | 0.931 | [0.910, 0.972] | pierde |
| np_svd | 0.446 | [0.421, 0.456] | pierde |
| np_ufuncs_trascendentes | 0.652 | [0.631, 0.669] | pierde |
| py_mandelbrot | 0.997 | [0.962, 1.044] | empate |
| py_nbody | 0.982 | [0.967, 1.033] | empate |
| py_raytrace_oo | 0.993 | [0.970, 1.015] | empate |
| py_spectral_norm | 0.948 | [0.919, 0.958] | pierde |
| sp_fft2_mt | 1.073 | [0.960, 1.201] | empate |
| sp_rosenbrock_lbfgsb | 1.073 | [1.057, 1.077] | gana |
| sp_spsolve_poisson | 0.947 | [0.935, 0.958] | pierde |

### B_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 1.006 | [0.991, 1.011] | empate |
| nb_raycast | 1.221 | [1.197, 1.242] | gana |
| nb_stencil2d | 1.006 | [0.851, 1.301] | empate |
| nb_trascendentes_fast | 1.002 | [0.998, 1.016] | empate |
| nb_trascendentes_strict | 1.000 | [0.974, 1.015] | empate |
| np_eigh | 0.995 | [0.983, 1.088] | empate |
| np_fft2 | 0.982 | [0.931, 1.017] | empate |
| np_matmul | 0.992 | [0.970, 1.038] | empate |
| np_solve | 1.000 | [0.943, 1.029] | empate |
| np_svd | 0.996 | [0.972, 1.039] | empate |
| np_ufuncs_trascendentes | 0.998 | [0.983, 1.007] | empate |
| py_mandelbrot | 1.134 | [1.093, 1.153] | gana |
| py_nbody | 1.177 | [1.112, 1.195] | gana |
| py_raytrace_oo | 1.284 | [1.255, 1.306] | gana |
| py_spectral_norm | 1.221 | [1.213, 1.250] | gana |
| sp_fft2_mt | 1.553 | [1.307, 1.709] | gana |
| sp_rosenbrock_lbfgsb | 1.031 | [0.994, 1.043] | empate |
| sp_spsolve_poisson | 0.998 | [0.989, 1.006] | empate |

### A_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| nb_mandelbrot | 0.998 | [0.990, 1.005] | empate |
| nb_raycast | 1.227 | [1.199, 1.236] | gana |
| nb_stencil2d | 1.004 | [0.786, 1.278] | empate |
| nb_trascendentes_fast | 1.005 | [0.998, 1.020] | empate |
| nb_trascendentes_strict | 0.999 | [0.977, 1.005] | empate |
| np_eigh | 0.709 | [0.694, 0.773] | pierde |
| np_fft2 | 0.326 | [0.293, 0.341] | pierde |
| np_matmul | 0.935 | [0.910, 0.956] | pierde |
| np_solve | 0.931 | [0.897, 0.952] | pierde |
| np_svd | 0.444 | [0.429, 0.451] | pierde |
| np_ufuncs_trascendentes | 0.651 | [0.629, 0.667] | pierde |
| py_mandelbrot | 1.131 | [1.074, 1.178] | gana |
| py_nbody | 1.156 | [1.104, 1.208] | gana |
| py_raytrace_oo | 1.275 | [1.239, 1.298] | gana |
| py_spectral_norm | 1.158 | [1.141, 1.178] | gana |
| sp_fft2_mt | 1.667 | [1.414, 1.822] | gana |
| sp_rosenbrock_lbfgsb | 1.106 | [1.058, 1.119] | gana |
| sp_spsolve_poisson | 0.945 | [0.933, 0.956] | pierde |

### D_vs_B (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| np_eigh | 0.982 | [0.980, 1.015] | empate |
| np_fft2 | 0.990 | [0.934, 1.029] | empate |
| np_matmul | 0.990 | [0.949, 1.032] | empate |
| np_solve | 1.011 | [0.967, 1.043] | empate |
| np_svd | 0.995 | [0.971, 1.045] | empate |
| np_ufuncs_trascendentes | 0.975 | [0.951, 0.987] | empate |
| py_mandelbrot | 0.808 | [0.793, 0.822] | pierde |
| py_nbody | 0.834 | [0.813, 0.848] | pierde |
| py_raytrace_oo | 0.992 | [0.962, 1.006] | empate |
| py_spectral_norm | 1.035 | [1.015, 1.061] | gana |
| sp_fft2_mt | 1.530 | [1.317, 1.694] | gana |
| sp_rosenbrock_lbfgsb | 0.884 | [0.872, 0.894] | pierde |
| sp_spsolve_poisson | 1.058 | [1.014, 1.061] | gana |

### D_vs_C (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| np_eigh | 0.987 | [0.911, 1.000] | empate |
| np_fft2 | 1.008 | [0.959, 1.060] | empate |
| np_matmul | 0.998 | [0.952, 1.022] | empate |
| np_solve | 1.011 | [0.982, 1.057] | empate |
| np_svd | 0.999 | [0.979, 1.045] | empate |
| np_ufuncs_trascendentes | 0.977 | [0.954, 0.990] | empate |
| py_mandelbrot | 0.713 | [0.703, 0.735] | pierde |
| py_nbody | 0.708 | [0.695, 0.743] | pierde |
| py_raytrace_oo | 0.773 | [0.757, 0.785] | pierde |
| py_spectral_norm | 0.847 | [0.832, 0.855] | pierde |
| sp_fft2_mt | 0.985 | [0.868, 1.151] | empate |
| sp_rosenbrock_lbfgsb | 0.858 | [0.841, 0.893] | pierde |
| sp_spsolve_poisson | 1.059 | [1.017, 1.064] | gana |

### Cjit1_vs_Cbase (ratio = med(ref)/med(x); >1 = x mas rapido)

| Carga | ratio | IC 95% | clase |
|---|---|---|---|
| py_mandelbrot | 1.253 | [1.245, 1.293] | gana |
| py_nbody | 0.918 | [0.900, 0.960] | pierde |
| py_raytrace_oo | 1.015 | [0.994, 1.028] | empate |
| py_spectral_norm | 1.105 | [1.090, 1.109] | gana |

### ootb_vs_phys_A

- nb_raycast: 1.070 [1.063, 1.077] gana
- np_matmul: 0.990 [0.981, 1.012] empate

### ootb_vs_phys_B

- nb_raycast: 1.064 [1.058, 1.083] gana
- np_matmul: 0.925 [0.911, 0.965] pierde

### ootb_vs_phys_C

- nb_raycast: 1.128 [1.122, 1.156] gana
- np_matmul: 0.935 [0.926, 0.957] pierde

### ootb_vs_phys_D

- np_matmul: 0.935 [0.927, 0.975] pierde

## Checksums con discrepancia

- magi nb_mandelbrot: diff abs 15 valores={'A': 456390544, 'B': 456390544, 'C': 456390529}
- magi sp_rosenbrock_lbfgsb: diff rel max 2.623e-03 valores={'A': 0.5071200660647335, 'B': 0.5084538666149842, 'C': 0.5084538666149842, 'D': 0.5084538666149842}
- hal nb_mandelbrot: diff abs 15 valores={'A': 456390544, 'B': 456390544, 'C': 456390529}
- hal sp_rosenbrock_lbfgsb: diff rel max 2.045e-03 valores={'A': 0.5073688951232713, 'B': 0.5080152722137806, 'C': 0.5080152722137806, 'D': 0.508408415110315}

## Termico (maximos por archivo)

- hal-A-ootb-jitoff: T_antes_max=76.0 T_despues_max=86.0 reps>=100C=0 reps>=95C=0 n=14
- hal-A-physical-jitoff: T_antes_max=92.0 T_despues_max=99.0 reps>=100C=0 reps>=95C=10 n=126
- hal-B-ootb-jitoff: T_antes_max=83.0 T_despues_max=89.0 reps>=100C=0 reps>=95C=0 n=14
- hal-B-physical-jitoff: T_antes_max=85.0 T_despues_max=100.0 reps>=100C=2 reps>=95C=5 n=126
- hal-C-ootb-jitoff: T_antes_max=87.0 T_despues_max=90.0 reps>=100C=0 reps>=95C=0 n=14
- hal-C-physical-jitoff: T_antes_max=87.0 T_despues_max=100.0 reps>=100C=3 reps>=95C=9 n=126
- hal-C-physical-jiton: T_antes_max=87.0 T_despues_max=100.0 reps>=100C=2 reps>=95C=5 n=28
- hal-D-ootb-jitoff: T_antes_max=77.0 T_despues_max=89.0 reps>=100C=0 reps>=95C=0 n=7
- hal-D-physical-jitoff: T_antes_max=87.0 T_despues_max=99.0 reps>=100C=0 reps>=95C=6 n=91
- magi-A-ootb-jitoff: T_antes_max=54.0 T_despues_max=62.0 reps>=100C=0 reps>=95C=0 n=14
- magi-A-physical-jitoff: T_antes_max=57.0 T_despues_max=64.0 reps>=100C=0 reps>=95C=0 n=126
- magi-B-ootb-jitoff: T_antes_max=56.0 T_despues_max=65.0 reps>=100C=0 reps>=95C=0 n=14
- magi-B-physical-jitoff: T_antes_max=63.0 T_despues_max=62.0 reps>=100C=0 reps>=95C=0 n=126
- magi-C-ootb-jitoff: T_antes_max=56.0 T_despues_max=66.0 reps>=100C=0 reps>=95C=0 n=14
- magi-C-physical-jitoff: T_antes_max=60.0 T_despues_max=69.0 reps>=100C=0 reps>=95C=0 n=126
- magi-C-physical-jiton: T_antes_max=53.0 T_despues_max=59.0 reps>=100C=0 reps>=95C=0 n=28
- magi-D-ootb-jitoff: T_antes_max=53.0 T_despues_max=65.0 reps>=100C=0 reps>=95C=0 n=7
- magi-D-physical-jitoff: T_antes_max=58.0 T_despues_max=63.0 reps>=100C=0 reps>=95C=0 n=91
