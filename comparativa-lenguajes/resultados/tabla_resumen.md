# Bratu 1D — tabla resumen (HAL, solo HAL)

Bratu es SOLO VERIFICACIÓN (decisión de Francisco 2026-11-29 17:44): a N=200 el solve tarda ~0.03 s y dominan el arranque del intérprete y el ruido. Lo que se reporta es el error contra la solución exacta 1D y contra λ_c ≈ 3.513830719, LOC, complejidad y tiempo de desarrollo. Los tiempos van al final como dato secundario, sin conclusiones de velocidad.

Método: diferencias finitas + Newton, λ=2.0, tol 1e-10, máx 50 it. N=200 referencia, N=2000 escalado. 7 repeticiones, mediana + IC 95% bootstrap (10 000 remuestreos, semilla 12345). Error vs solución exacta 1D (β=1.178775526938701, u_max=0.328952421341114).

## Verificación: error vs solución exacta (λ=2.0)

| Variante | Lenguaje | N=200: err máx | it | residuo | converge | N=2000: err máx | it | residuo | converge | err200/err2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| c-gcc | C | 2.20e-06 | 4 | 3.5e-12 | sí | 2.22e-08 | 50 | 3.9e-10 | NO | 99 |
| c-icx | C | 2.20e-06 | 4 | 6.9e-12 | sí | 2.22e-08 | 50 | 7.5e-10 | NO | 99 |
| cpp-gxx | C++ | 2.20e-06 | 4 | 3.5e-12 | sí | 2.22e-08 | 50 | 3.9e-10 | NO | 99 |
| cpp-icpx | C++ | 2.20e-06 | 4 | 6.9e-12 | sí | 2.22e-08 | 50 | 7.5e-10 | NO | 99 |
| f-gfortran | Fortran | 2.20e-06 | 4 | 3.5e-12 | sí | 2.22e-08 | 50 | 3.9e-10 | NO | 99 |
| f-ifx | Fortran | 2.20e-06 | 4 | 7.2e-12 | sí | 2.22e-08 | 50 | 7.7e-10 | NO | 99 |
| python | Python | 2.20e-06 | 4 | 4.2e-12 | sí | 2.22e-08 | 49 | 3.8e-10 | NO | 99 |
| octave | Octave | 2.20e-06 | 4 | 4.3e-12 | sí | 2.22e-08 | 49 | 3.9e-10 | NO | 99 |
| cython | Cython | 2.20e-06 | 4 | 3.5e-12 | sí | 2.22e-08 | 49 | 3.9e-10 | NO | 99 |
| wolfram | Wolfram | 2.20e-06 | 4 | 3.2e-12 | sí | 2.22e-08 | 50 | 4.1e-10 | NO | 99 |
| numba | Numba | 2.20e-06 | 4 | 3.4e-12 | sí | 2.22e-08 | 50 | 4.5e-10 | NO | 99 |

El cociente err200/err2000 debe ser ~100 (error O(h²): h se divide por 10). A N=2000 el residuo ~4e-10 está por debajo de la tolerancia 1e-10: es el piso de redondeo en doble precisión (ε·u/h² ≈ 3e-10), por eso todos los lenguajes llegan al máximo de 50 iteraciones sin que el residuo baje de 1e-10; la solución sigue siendo correcta a 2.2e-08. «it» es actualizaciones de Newton aplicadas (C/C++/Fortran/Wolfram/Numba reportan 50 al llegar al máximo; Python/Octave/Cython 49: diferencia de conteo en el reporte, no en la matemática).

## Chequeos de verificación (N=200, 1 rep, no temporizado)

| Variante | λ=1.0: converge / err máx | λ=3.5: converge / err máx | λ=3.6: converge |
|---|---|---|---|
| c-gcc | sí / 3.52e-07 (it=3, res=1.6e-12) | sí / 1.53e-04 (it=7, res=1.3e-11) | NO / n/a (it=50, res=null) |
| c-icx | sí / 3.52e-07 (it=3, res=2.8e-12) | sí / 1.53e-04 (it=7, res=2.1e-11) | NO / n/a (it=50, res=3.1e+76) |
| cpp-gxx | sí / 3.52e-07 (it=3, res=1.6e-12) | sí / 1.53e-04 (it=7, res=1.3e-11) | NO / n/a (it=50, res=null) |
| cpp-icpx | sí / 3.52e-07 (it=3, res=2.8e-12) | sí / 1.53e-04 (it=7, res=2.1e-11) | NO / n/a (it=50, res=3.1e+76) |
| f-gfortran | sí / 3.52e-07 (it=3, res=1.6e-12) | sí / 1.53e-04 (it=7, res=1.3e-11) | NO / n/a (it=50, res=null) |
| f-ifx | sí / 3.52e-07 (it=3, res=3.1e-12) | sí / 1.53e-04 (it=7, res=3.1e-11) | NO / n/a (it=50, res=4.8e-01) |
| python | sí / 3.52e-07 (it=3, res=1.7e-12) | sí / 1.53e-04 (it=7, res=1.2e-11) | NO / n/a (it=49, res=1.6e+73) |
| octave | sí / 3.52e-07 (it=3, res=2.2e-12) | sí / 1.53e-04 (it=7, res=1.4e-11) | NO / n/a (it=49, res=1.8e+69) |
| cython | sí / 3.52e-07 (it=3, res=1.6e-12) | sí / 1.53e-04 (it=7, res=1.3e-11) | NO / n/a (it=49, res=null) |
| wolfram | sí / 3.52e-07 (it=3, res=2.3e-12) | sí / 1.53e-04 (it=7, res=1.5e-11) | NO / n/a (it=50, res=7.7e+62) |
| numba | sí / 3.52e-07 (it=3, res=1.5e-12) | sí / 1.53e-04 (it=7, res=1.8e-11) | NO / n/a (it=50, res=5.1e+39) |

λ_c = 3.513830719 (β_c = 2.399357280515467). λ=3.6 no tiene solución: lo correcto es NO converger. En λ=3.6 el residuo es null en las variantes cuyo Newton divergió hasta NaN/inf (correcto: no convergido); las demás reportan el residuo final divergente. Corrección 2026-11-29: C/gcc, C++/g++, Fortran/gfortran y Cython reportaban falsamente «converged: true» en λ=3.6 porque el máximo del residuo ignoraba los NaN (las comparaciones con NaN son falsas) y el JSON quedaba inválido (-nan); se corrigió el cálculo del residuo (NaN → +inf) y la salida JSON (no finitos → null), y se repitieron solo esos 4 chequeos λ=3.6.

## Implementación

| Variante | Lenguaje | LOC | Compl. | Dev (agente, h) |
|---|---|---|---|---|
| c-gcc | C | 112 | 3 | 0.3 |
| c-icx | C | 112 | 3 | 0.1 |
| cpp-gxx | C++ | 108 | 3 | 0.2 |
| cpp-icpx | C++ | 108 | 3 | 0.1 |
| f-gfortran | Fortran | 158 | 3 | 0.4 |
| f-ifx | Fortran | 158 | 3 | 0.1 |
| python | Python | 68 | 2 | 0.2 |
| octave | Octave | 51 | 1 | 0.5 |
| cython | Cython | 104 | 3 | 0.4 |
| wolfram | Wolfram | 61 | 1 | 0.6 |
| numba | Numba | 91 | 3 | 0.2 |

LOC = líneas sin blancos ni comentarios del archivo de la implementación (Cython: .pyx + runner; Octave: bratu.m + solve_bratu.m). Complejidad 1–5: 1 = pocas líneas idiomáticas sin build; 5 = memoria manual + build + FFI. Dev = horas de agente (escritura + depuración); el tiempo humano será distinto.

## Tiempos (dato secundario — Bratu NO es el benchmark de velocidad)

A N=200 el solve es de microsegundos en los compilados y ~1 ms en los interpretados; dominan el arranque del intérprete y el ruido. No se sacan conclusiones de velocidad de estos números: el problema de velocidad es N-cuerpos/Kepler (ver SPEC-nbody.md).

| Variante | Lenguaje | N=200 mediana [IC 95%] | N=2000 mediana [IC 95%] |
|---|---|---|---|
| c-gcc | C | 0.009 ms [0.009, 0.009] | 1.105 ms [1.091, 1.108] |
| c-icx | C | 0.008 ms [0.008, 0.008] | 0.848 ms [0.831, 0.869] |
| cpp-gxx | C++ | 0.010 ms [0.010, 0.010] | 1.087 ms [1.071, 1.092] |
| cpp-icpx | C++ | 0.008 ms [0.008, 0.008] | 0.863 ms [0.847, 0.886] |
| f-gfortran | Fortran | 0.010 ms [0.010, 0.010] | 1.063 ms [1.058, 1.085] |
| f-ifx | Fortran | 0.009 ms [0.008, 0.009] | 0.973 ms [0.961, 0.986] |
| python | Python | 0.790 ms [0.774, 0.825] | 41.205 ms [41.134, 41.434] |
| octave | Octave | 0.368 ms [0.362, 0.373] | 15.348 ms [14.883, 15.796] |
| cython | Cython | 0.013 ms [0.013, 0.015] | 1.284 ms [1.280, 1.291] |
| wolfram | Wolfram | 1.125 ms [1.117, 1.139] | 151.845 ms [151.429, 152.137] |
| numba | Numba | 0.013 ms [0.012, 0.014] | 1.318 ms [1.315, 1.319] |
