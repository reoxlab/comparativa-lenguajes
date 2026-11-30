# Analisis Cobra — Grupo 2 (numba) vs A/B/C

HAL cobra: python 3.14.7 | numba 0.66.0 | llvmlite 0.48.0 | numpy 2.4.6 | scipy 1.18.0

## HAL — medianas (s) y speedup COBRA vs REF (med REF / med COBRA; >1 = COBRA mas rapido)

| Carga | med COBRA | vs A | IC 95% | vs B | IC 95% | vs C | IC 95% |
|---|---|---|---|---|---|---|---|
| nb_raycast | 0.719293 | 1.230 | [1.221, 1.238] | 1.224 | [1.220, 1.244] | 1.003 | [1.000, 1.022] |
| nb_trascendentes_strict | 0.361660 | 1.005 | [0.992, 1.009] | 1.006 | [0.998, 1.018] | 1.006 | [0.999, 1.029] |
| nb_trascendentes_fast | 0.362587 | 1.004 | [0.995, 1.020] | 1.001 | [0.995, 1.016] | 0.999 | [0.990, 1.008] |
| nb_stencil2d | 1.815909 | 0.983 | [0.789, 1.091] | 0.984 | [0.860, 1.095] | 0.978 | [0.775, 1.105] |
| nb_mandelbrot | 1.055600 | 1.001 | [0.999, 1.008] | 1.009 | [0.998, 1.012] | 1.003 | [1.000, 1.011] |

## HAL — verificacion de checksums

- nb_raycast: cobra=956166055.6714256   A=COINCIDE   B=COINCIDE   C=COINCIDE
- nb_trascendentes_strict: cobra=89053145.68545792   A=COINCIDE   B=COINCIDE   C=COINCIDE
- nb_trascendentes_fast: cobra=89053145.68545792   A=COINCIDE   B=COINCIDE   C=COINCIDE
- nb_stencil2d: cobra=8001269.234697156   A=COINCIDE   B=COINCIDE   C=COINCIDE
- nb_mandelbrot: cobra=456390529   A=DIFIERE (ref A=456390544)   B=DIFIERE (ref B=456390544)   C=COINCIDE

Magi cobra: python 3.14.7 | numba missing | numpy 2.5.5 | scipy 1.18.0
Estados Grupo 2 en Magi: {'nb_raycast': 'skipped', 'nb_trascendentes_strict': 'skipped', 'nb_trascendentes_fast': 'skipped', 'nb_stencil2d': 'skipped', 'nb_mandelbrot': 'skipped'}
Motivo: numba 0.65.1 exige numpy <=2.4 y el ambiente tiene numpy 2.5.5; `import numba` falla y el runner marca los benches como skipped ('no numba in this env'). Sin datos de Magi.
