# N-cuerpos / Kepler — tabla resumen (HAL, solo HAL)

Problema de VELOCIDAD de la serie. Velocity Verlet (KDK), fuerza directa O(N²), G=1, N=1024, 1000 pasos, dt=0.001, eps=0.01, CI idénticas para los 7 lenguajes (semilla 12345, virial 2K/|U|=1). 7 repeticiones, mediana + IC 95% bootstrap (10 000 remuestreos, semilla 12345).

| Variante | Lenguaje | Mediana [IC 95%] | Deriva energética rel. | LOC | Compl. | Dev (agente, h) |
|---|---|---|---|---|---|---|
| c-gcc | C | 2.187 s [2.187, 2.187] | 3.48e-07 | 119 | 3 | 0.3 |
| c-icx | C | 1.735 s [1.734, 1.736] | 3.48e-07 | 119 | 3 | 0.1 |
| cpp-gxx | C++ | 2.081 s [2.081, 2.081] | 3.48e-07 | 111 | 3 | 0.2 |
| cpp-icpx | C++ | 2.008 s [2.006, 2.012] | 3.48e-07 | 111 | 3 | 0.1 |
| f-gfortran | Fortran | 1.858 s [1.858, 1.858] | 3.48e-07 | 145 | 3 | 0.3 |
| f-ifx | Fortran | 1.807 s [1.807, 1.808] | 3.48e-07 | 145 | 3 | 0.1 |
| python | Python | 64.703 s [64.587, 65.039] | 3.48e-07 | 76 | 2 | 0.3 |
| octave | Octave | 60.946 s [60.931, 60.988] | 3.48e-07 | 67 | 2 | 0.3 |
| cython | Cython | 2.433 s [2.407, 2.434] | 3.48e-07 | 110 | 3 | 0.4 |
| wolfram | Wolfram | 43.355 s [43.203, 43.441] | 3.48e-07 | 66 | 2 | 0.4 |
| numba | Numba | 2.882 s [2.882, 2.884] | 3.48e-07 | 120 | 3 | 0.3 |

## Verificación de Kepler (no temporizada, un período exacto, eps=0)

r=1: T=2π (6283 pasos, dt=2π/6283). r=4: T=16π (50265 pasos, dt=16π/50265). Cociente de períodos T4/T1 = 8 = 4^{3/2} (Kepler III, por construcción de los dt; lo que se verifica es que ambas órbitas cierren tras su período nominal).

| Variante | r=1: cierre \|x_f − x_0\| máx | r=1: deriva E | r=4: cierre | r=4: deriva E |
|---|---|---|---|---|
| c-gcc | 1.05e-06 | 1.62e-14 | 6.55e-08 | 2.82e-14 |
| c-icx | 1.05e-06 | 1.64e-14 | 6.55e-08 | 2.69e-14 |
| cpp-gxx | 1.05e-06 | 1.62e-14 | 6.55e-08 | 2.82e-14 |
| cpp-icpx | 1.05e-06 | 1.64e-14 | 6.55e-08 | 2.69e-14 |
| f-gfortran | 1.05e-06 | 1.35e-14 | 6.55e-08 | 2.55e-14 |
| f-ifx | 1.05e-06 | 1.64e-14 | 6.55e-08 | 2.69e-14 |
| python | 1.05e-06 | 1.49e-14 | 6.55e-08 | 2.86e-14 |
| octave | 1.05e-06 | 1.49e-14 | 6.55e-08 | 2.86e-14 |
| cython | 1.05e-06 | 1.62e-14 | 6.55e-08 | 2.82e-14 |
| wolfram | 1.05e-06 | 1.42e-14 | 6.55e-08 | 2.95e-14 |
| numba | 1.05e-06 | 1.42e-14 | 6.55e-08 | 2.95e-14 |

Notas: LOC = líneas sin blancos ni comentarios (Cython: .pyx + runner; Octave: nbody.m + nb_accel.m + nb_energy.m). Complejidad 1–5: 1 = pocas líneas idiomáticas sin build; 5 = memoria manual + build + FFI. Dev = horas de agente (escritura + depuración); el tiempo humano será distinto. La deriva energética de la corrida de velocidad (N=1024) también valida que todas las implementaciones integran lo mismo.
