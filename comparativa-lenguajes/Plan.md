# Plan: Serie comparativa de lenguajes para Reox Lab

- **Fecha:** 2026-11-29. Idea de Francisco. Estado: plan, nada grabado ni construido.
- **Concepto:** el mismo problema numérico, implementado en siete lenguajes, con dos compiladores donde aplique. Hilo: física computacional.
- **Decidido 2026-11-29 17:44–17:45: Bratu = SOLO verificación; N-cuerpos/Kepler = velocidad** (ver «Decisiones de Francisco 2026-11-29 (Bratu y velocidad)» al final). Campaña en curso SOLO en HAL.

## Lenguajes y compiladores

- **Lenguajes:** Octave, Mathematica (Wolfram), Python, Fortran, C, C++, Cython.
- **Compiladores:** gcc 15 (gcc/g++/gfortran) vs Intel oneAPI 2026.1 (icx/icpx/ifx). Cython 3.3.2 genera C y se compila con gcc o con el compilador Intel.

## Toolchain verificado 2026-11-29 (Magi y HAL)

- **gcc 15.2.0** en ambas (Ubuntu 15.2.0-16ubuntu1).
- **Intel oneAPI 2026.1** en ambas: `icx` (C), `icpx` (C++), `ifx` (Fortran) en `/opt/intel/oneapi/compiler/2026.1/bin/` (hay `latest` y `setvars.sh`; hay que hacer `source /opt/intel/oneapi/setvars.sh` para ponerlos en el PATH).
- **gfortran INSTALADO en HAL 2026-11-29 (apt, 15.2.0)**; en Magi sigue pendiente.
- **Octave 11.1.0 instalado en ambas (2026-11-29, apt)** — CLI verificado por terminal (`octave --no-gui`, sin GUI): solve 1000×1000 en 0.033 s (Magi) / 0.037 s (HAL); Bratu FD+Newton N=200 en 0.027 s / 0.026 s, 5 iteraciones, residuo ~1e-12. gnuplot instalado (`/usr/bin/gnuplot`), `graphics_toolkit` = gnuplot (único disponible): los plots headless a PNG/PDF son posibles por terminal.
- **Wolfram Engine en ambas (kernel, sin frontend de Mathematica)** — `wolfram` y `math` en /usr/local/bin, `wolframscript` en /usr/bin; sin binario `Mathematica`. **Licencia ACTIVADA para reox (verificado 2026-11-29 como reox): Wolfram Language 15.0.1, expira 2027-02-14.** La comprobación como rixuko falla porque la activación es por usuario y vive bajo reox — correr Wolfram como reox.
- **Cython 3.3.2 en ambas (entorno `intel-python`, verificado 2026-11-29).**
- **Disco:** Magi / 286 GB libres, /home 35 GB libres; HAL 314 GB libres.

## Problemas (decididos por Francisco 2026-11-29)

- **Bratu = SOLO VERIFICACIÓN (no velocidad).** A N=200 el solve tarda ~0.03 s y dominan el arranque del intérprete y el ruido; en cambio es excelente para verificar porque tiene solución exacta y λ_c conocido. Se reporta: error contra la solución exacta 1D y contra λ_c ≈ 3.513830719, LOC, complejidad de implementación y tiempo humano de desarrollo. Los tiempos de Bratu se registran como dato secundario, sin conclusiones de velocidad.
- **N-cuerpos / Kepler = VELOCIDAD.** Velocity Verlet (KDK), fuerza directa O(N²), G=1. **N=1024 cuerpos, 1000 pasos, dt=0.001 (T=1.0, ~1 tiempo de cruce), eps=0.01.** Condiciones iniciales idénticas en los 7 lenguajes: se generan una vez (semilla 12345, esfera unidad, virial 2K/|U|=1) y todos leen el mismo archivo. Piloto HAL: C ~2.2 s/rep, Python ~65 s/rep. Verificación: deriva energética relativa; y en 2 cuerpos, leyes de Kepler (órbita cerrada tras un período exacto: r=1 T=2π, r=4 T=16π, cociente 8 = 4^{3/2}).

## Métricas

- **Verificación (Bratu):** error contra la solución exacta 1D, convergencia en λ=1.0/3.5, no-convergencia en λ=3.6 (> λ_c), LOC, complejidad de implementación (escala 1-5 + qué la hace difícil) y tiempo humano de desarrollo (horas por implementación, registrado al escribirla). Los tiempos de Bratu son dato secundario, sin conclusiones de velocidad.
- **Velocidad (N-cuerpos):** tiempo de ejecución (mediana de 7 repeticiones + IC 95% por bootstrap), deriva energética relativa, LOC, complejidad 1-5 y tiempo humano de desarrollo. Rigor de artículo (igual que la comparativa numba): versiones exactas, hardware, reproducibilidad, sin cherry-picking.

## Posts y reels

- **Posts:** uno por lenguaje (7, se suma Cython) + uno gcc vs Intel en C/C++/Fortran + uno de síntesis/ranking + uno de metodología.
- **Reels:** la "carrera" (mismo cálculo, cronómetros lado a lado), un reel por lenguaje con la idea clave, un reel del resultado final.

## Orden sugerido

1. Verificar/instalar lo que falta (gfortran instalado en HAL 2026-11-29; en Magi pendiente; Octave 11.1.0 instalado 2026-11-29; licencia Wolfram verificada activa hasta 2027-02-14).
2. Problema elegido (2026-11-29): Bratu = verificación, N-cuerpos/Kepler = velocidad; harness de medición hecho (run_campaign.sh / run_campaign_nbody.sh, analyze.py / analyze_nbody.py).
3. Implementar por lenguaje (7 lenguajes, 2 compiladores donde aplique).
4. Medir SOLO en HAL (esta campaña; Magi como segunda referencia por máquina después, sin mezclar números).
5. Posts y reels con los resultados reales.

## Pendiente

El problema de velocidad ya está elegido (N-cuerpos/Kepler, 2026-11-29 17:45). Queda por elegir el tercer/cuarto problema (Ising 2D, álgebra lineal densa) para después de esta campaña. La comparativa numba/Intel Python (en curso) es el piloto de metodología para esta serie.

---

## Problemas propuestos (2026-11-29, elegir 3-4)

1. **Ecuación de Bratu (insignia, PDE no lineal) — VERIFICACIÓN, no velocidad (decisión 2026-11-29 17:44).** Ver sección siguiente. Es el problema donde se cruzan lenguajes y métodos.
2. **N-cuerpos / órbitas de Kepler (EDOs) — VELOCIDAD (decisión 2026-11-29 17:45).** Integración gravitacional (velocity Verlet / simpléctico); muestra bucles vs vectorización y conservación de energía a tiempos largos. Visual: órbitas (reels). Parámetros: N=1024, 1000 pasos, dt=0.001, eps=0.01; verificación Kepler en 2 cuerpos (r=1 T=2π, r=4 T=16π).
3. **Monte Carlo: modelo de Ising 2D (estocástico + paralelo).** Metrópolis, temperatura crítica; muestra RNG y paralelismo entre lenguajes. Candidato para después.
4. **Álgebra lineal densa (descomposición en valores propios / resolver Ax=b a escala).** BLAS/LAPACK; enlaza con la comparativa Intel Python (MKL vs OpenBLAS) y muestra dónde la librería pesa más que el lenguaje. Candidato para después.
- Alternativa si se prefiere una PDE más suave: ecuación del calor 2D por diferencias finitas.

## Ecuación de Bratu (literatura verificada 2026-11-29)

- **Ecuación:** Δu + λ·exp(u) = 0 (1D: u'' + λ·e^u = 0, u(0)=u(1)=0). Introducida por Gheorghe Bratu (1914), modelo de ignición de combustible sólido / combustión térmica.
- **Bifurcación crítica (1D): λ_c ≈ 3.513830719.** Por debajo de λ_c hay dos soluciones (ramas superior e inferior); en λ_c una única; por encima ninguna. La 1D tiene solución exacta conocida (ideal para verificar).
- **Es un benchmark reconocido de métodos numéricos** (Buckmire 2003: "often used as a benchmarking tool for numerical methods").
- **Precedente directo:** "Numerical experiments with the Bratu equation in one, two and three dimensions" (Comput. Appl. Math., Springer 2013) resuelve Bratu en 1D/2D/3D con exactamente tres métodos: pseudoespectral, diferencias finitas y funciones de base radial (RBF). El caso 3D ya exige cómputo en paralelo.
- **Métodos para comparar:** diferencias finitas (estándar y no estándar de Mickens), pseudoespectral/espectral (Chebyshev), base radial (RBF multicuadrática, Kansa 1990, método sin malla), elemento finito (cuasi-linealización + Lagrange, Muzara 2016; validado contra bvp4c y colocación espectral de Chebyshev). No linealidad resuelta con Newton + continuación.
- **En 2D** (cuadrado unidad) no hay solución analítica; λ_c conocido numéricamente en la literatura (verificar el valor antes de publicar).

## Alcance: dos fases (para que la matriz no explote)

- **Fase 1 (lenguajes):** cada problema con UN método de referencia por lenguaje (Bratu → diferencias finitas + Newton, SOLO como verificación; N-cuerpos → velocity Verlet, como velocidad; Ising → Metrópolis; álgebra lineal → llamada a librería). Eso es la comparativa de lenguajes.
- **Fase 2 (métodos, solo Bratu):** diferencias finitas vs pseudoespectral vs RBF vs elemento finito, en los 2-3 mejores lenguajes (Python + uno compilado + Mathematica/Octave), no en los siete. Es su propia subserie.

---

## Decisiones de Francisco 2026-11-29 (comparadores y alcance)

- **Compiladores (recordatorio): gcc/gfortran vs Intel.** La comparativa es gcc 15 (gcc/g++/gfortran) contra Intel oneAPI 2026.1 (icx/icpx/ifx). OJO de nombres: `ifort` e `icc` son los compiladores clásicos de Intel, ya en desuso; en oneAPI 2026.1 los nombres son `ifx` (Fortran) e `icx`/`icpx` (C/C++). La comparación que pidió (ifort/icc contra gcc/gfortran) es esta, con los nombres actuales.
- **Principio de diseño: poco código propio.** Las pruebas deben ejecutarse fácilmente en cada lenguaje: usar las librerías idiomáticas de cada uno en vez de reescribir algoritmos a mano (p. ej. álgebra lineal = llamada a librería, no solver escrito a mano). La Fase 1 ya va así (un método de referencia por lenguaje).
- **Álgebra lineal en GPU (CUDA): sí, con las mismas librerías por debajo.** En Python existen CuPy (envoltura de cuBLAS/cuSOLVER/cuSPARSE), PyTorch (torch.linalg) y JAX; en C++ se llama directo a cuBLAS/cuSOLVER (o MAGMA). Por debajo son las mismas librerías de NVIDIA, así que la comparación Python vs C++ en GPU es justa: lo que se mide es el sobrecosto del envoltorio/lanzamiento y las transferencias host-dispositivo, no matemática distinta.
- **Estado CUDA verificado 2026-11-29:** drivers presentes en ambas (Magi GTX 1070 8 GB, driver 580.178.04; HAL RTX 3050 Laptop 4 GB, driver 595.91.07), pero **toolkit CUDA 12.9.2 INSTALADO en ambas desde 2026-11-29 15:47** (nvcc 12.9.86) + JAX 0.12.1 y CuPy 14.2.0 en el entorno `jax-gpu` (ver `Proyectos/numba-comparativa/cuda-jax-instalacion.md`). HAL con 4 GB limita el tamaño de las matrices.
- **Regla de máquina (por la prueba de MATLAB):** las comparaciones solo valen dentro de la misma máquina; MATLAB solo corre en HAL (prueba de 30 días, una activación a la vez). Los números de Magi y de HAL no se mezclan.

- **Cython (decisión de Francisco 2026-11-29): se agrega a los tests, principalmente para comparar contra C, C++ y Fortran.** Cython genera C a partir de sintaxis Python con tipos estáticos opcionales: la pregunta es cuánto de la velocidad de C se recupera sin salir de Python. Se implementa el mismo problema en Cython (con tipos en los bucles calientes) y se compara con las mismas métricas (runtime, LOC, tiempo de compilación —incluye el paso Cython→C→binario—, tiempo humano). Tiene su propio post en la serie. Alcance: solo como entrada de comparación en esta serie, no como lenguaje de implementación de los simuladores (esos quedan en Python + Numba).

## Decisiones de Francisco 2026-11-29 (Bratu y velocidad)

- **Bratu = SOLO VERIFICACIÓN (17:44).** A N=200 el solve tarda ~0.03 s y dominan el arranque del intérprete y el ruido; en cambio es excelente para verificar porque tiene solución exacta y λ_c conocido. Se reporta error contra la solución exacta 1D y contra λ_c ≈ 3.513830719, LOC, complejidad y tiempo humano de desarrollo. Los tiempos de Bratu se registran como dato secundario, sin conclusiones de velocidad.
- **N-cuerpos / Kepler = VELOCIDAD (17:45), con integrador velocity Verlet.** Parámetros fijados por el piloto HAL 2026-11-29 (C ~2.2 ms/paso, Python ~65 ms/paso): **N=1024 cuerpos, 1000 pasos, dt=0.001 (T=1.0, ~1 tiempo de cruce), eps=0.01**, de modo que el cómputo queda en segundos y domina sobre el arranque del intérprete. Mismas condiciones iniciales en los 7 lenguajes (archivo único, semilla 12345, esfera unidad, virial 2K/|U|=1). Verificación por conservación de la energía (deriva energética relativa) y, en 2 cuerpos, por las leyes de Kepler (órbita cerrada tras un período exacto, T=2π para r=1 y T=16π para r=4; cociente 8 = 4^{3/2}). Metodología igual que v2: semilla fija, 7 repeticiones, mediana + IC 95% por bootstrap, pausa térmica de HAL.
