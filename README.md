# Comparativa de lenguajes de programación

El mismo problema numérico, resuelto en varios lenguajes, midiendo el
tiempo y verificando que todos den el mismo resultado. Proyecto de
Reox Lab (https://reoxlab.com).

## Problemas

- **Bratu** (`lenguajes/bratu/`): Δu + λe^u = 0, con verificación contra
  la solución exacta y λ_c ≈ 3.513830719. N = 200 y N = 2000.
- **N-cuerpos / Kepler** (`lenguajes/nbody/`): velocidad con N = 1024 y
  1000 pasos (integrador velocity Verlet); verificación de Kepler
  (cierre de órbita y tercera ley).

Lenguajes y variantes: Octave, Wolfram, Python, Fortran (gfortran, ifx),
C (gcc, icx), C++ (g++, icpx), Cython y Numba. Todo corre en la misma
máquina (HAL) para que la comparación sea justa. Los resultados crudos
por corrida están en `lenguajes/resultados_raw/`.

## Benchmarks Numba / Intel Python

`numba-comparativa/`: ambientes A (Intel Python + MKL), B (conda-forge +
OpenBLAS), C (Python 3.14, último stack) y D (sin GIL). Metodología en
`METODOLOGIA.md`; resultados en `resultados/`.

## Fase GPU

`numba-comparativa/codigo-gpu/` y `resultados/gpu/`: JAX vs CuPy vs C++
(cuBLAS/cuSOLVER) contra CPU (MKL/OpenBLAS), en FP32 y FP64, con cómputo
puro y de extremo a extremo (con transferencias).

Los datos de entrada (`.bin`, ~1.5 GB) no están en el repo: se regeneran
exactos con `python3 codigo-gpu/gen_datos.py` (semilla 12345; formas en
`codigo-gpu/datos/manifest.json`).

## Resultados

- `comparativa-lenguajes/resultados/`: JSON por variante y tablas resumen.
- `numba-comparativa/resultados/`: JSON de v1, v2 y GPU, análisis y
  gráficas en `numba-comparativa/graficas/`.

## Notas

El manuscrito del artículo y los borradores del blog no están en este
repo: están en preparación para revista.

## Licencia

GPL v3 (ver `LICENSE`).
