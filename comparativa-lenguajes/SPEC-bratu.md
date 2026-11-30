# Bratu 1D — Serie comparativa de lenguajes, Fase 1 (HAL, solo HAL)

Problema insignia. Método de referencia único para los 7 lenguajes:
diferencias finitas + Newton, mismo algoritmo, misma malla, misma tolerancia.

## Decisión 2026-11-29 17:44 (Francisco): Bratu = SOLO VERIFICACIÓN

Bratu NO es el benchmark de velocidad: a N=200 el solve tarda ~0.03 s
y dominan el arranque del intérprete y el ruido. Es excelente para
verificar porque tiene solución exacta y λ_c conocido. Se reporta el
error contra la solución exacta 1D y contra λ_c ≈ 3.513830719, LOC,
complejidad de implementación y tiempo humano de desarrollo. Los tiempos
se registran como dato secundario, sin conclusiones de velocidad. El
problema de velocidad es N-cuerpos/Kepler (ver SPEC-nbody.md).

## Problema

u'' + λ·exp(u) = 0, x ∈ (0,1), u(0) = u(1) = 0.

- λ de referencia (verificación): **λ = 2.0** (rama inferior, lejos de λ_c).
- Malla: N puntos interiores, h = 1/(N+1), x_i = i·h. **N = 200** referencia;
  **N = 2000** escalado (mismo método, para que los lenguajes compilados
  no queden en el piso de ruido del temporizador).
- Newton: F_i = (u_{i-1} − 2u_i + u_{i+1})/h² + λ·exp(u_i), u_0 = u_{N+1} = 0.
  Jacobiano tridiagonal (1/h², −2/h² + λ·exp(u_i), 1/h²), resuelto por
  Thomas directo en los lenguajes compilados/Cython; en Python con
  scipy.sparse (diags + spsolve), en Octave con matriz dispersa + `\`,
  en Wolfram con SparseArray + LinearSolve. Todos resuelven el mismo
  sistema tridiagonal en O(N); la diferencia es la librería idiomática,
  no el método (principio del plan: poco código propio, librerías
  idiomáticas de cada lenguaje).
- Arranque u = 0. Tolerancia max|F| < **1e-10**, máx 50 iteraciones.
- Temporización: 1 calentamiento sin medir + **7 repeticiones** medidas
  en proceso (el arranque del intérprete/compilado queda fuera, como en v2).
  Anti-eliminación: se imprime el checksum sum(u) y el error exacto.
  Los tiempos son dato secundario (ver la decisión de arriba).
- Semilla: el método es determinista (sin aleatoriedad); "semilla fija"
  aquí es el arranque u = 0 y λ, N, tol documentados.

## Solución exacta (verificación)

u_exact(x) = −2·ln( cosh(β(x−1/2)) / cosh(β/2) ), con β solución de
β = sqrt(λ/2)·cosh(β/2) (Newton en doble precisión):

| λ | β | u_max exacto |
|---|---|---|
| 1.0 | 0.758582299525377 | 0.140539214400472 |
| 2.0 | 1.178775526938701 | 0.328952421341114 |
| 3.5 | 2.275926831419173 | 1.085158947794012 |

λ_c verificado: β_c = 2.399357280515467 → **λ_c = 3.513830719125161**
(ref. literatura 3.513830719). Chequeos no temporizados por lenguaje:
λ=1.0 y λ=3.5 deben converger (error vs exacta reportado); λ=3.6 no
tiene solución: Newton no debe converger en 50 iteraciones.

El smoke de Octave (N=200) dio max(u)=0.328946, a 6e-6 del exacto
0.328952: consistente con error de discretización O(h²).

## Lenguajes y variantes

| Lenguaje | Variante(s) | Compilador / entorno |
|---|---|---|
| Octave | octave | GNU Octave 11.1.0, `octave --no-gui` |
| Wolfram | wolfram (reox) | Wolfram Engine 15.0.1, licencia L3655-9102 (reox) |
| Python | python-intel | intel-python HAL: Python 3.11.11, numpy 2.3.2, scipy 1.16.3 |
| Fortran | fortran-gfortran, fortran-ifx | gfortran 15.2.0 / ifx oneAPI 2026.1 |
| C | c-gcc, c-icx | gcc 15.2.0 / icx oneAPI 2026.1 |
| C++ | cpp-gxx, cpp-icpx | g++ 15.2.0 / icpx oneAPI 2026.1 |
| Cython | cython-gcc | Cython 3.3.2 (intel-python, conda-forge), compilado con gcc |

Flags: `-O3 -march=native` (gcc/g++/gfortran/Cython); `-O3 -xHost`
(icx/icpx/ifx). Python: se usa intel-python por ser el entorno de
referencia de los benchmarks v2 (mismo stack, BLAS MKL); la carga es
tan pequeña que el BLAS apenas interviene, pero la consistencia manda.

## Metodología

- Solo HAL (i5-11260H, 12 hilos lógicos, Ubuntu 26.04.1). Nunca mezclar
  con Magi. Series en un solo hilo (el método es serial);
  OMP_NUM_THREADS=1 para Python/Octave.
- Pausa térmica HAL antes de cada corrida temporizada: esperar a que la
  zona más caliente baje de 55 °C, máximo 45 s (igual que v2).
- Estadística como v2: mediana de 7 reps + IC 95% por bootstrap
  (10 000 remuestreos, semilla 12345).
- LOC: líneas sin contar blancos ni comentarios de cada implementación
  (solver + temporización + salida). Complejidad 1–5: 1 = pocas líneas
  idiomáticas sin build; 5 = memoria manual + build + FFI.
- Tiempo de desarrollo: horas de agente (escritura + depuración hasta
  el primer resultado correcto), etiquetado como tal; el tiempo humano
  será distinto.

## Archivos

- `bratu.c`, `bratu.cpp`, `bratu.f90`, `bratu.py`, `bratu.m`,
  `bratu.wl`, `bratu_cy.pyx` + `setup_cython.py` + `bratu_cy_run.py`
- `run_campaign.sh`: construye y corre todo, guarda JSON crudos en
  `results_raw/` y `versions.txt`.
- `analyze.py`: mediana + IC 95% + tabla resumen.
- Entregables: `resultados/bratu-hal-*.json` + `bratu-hal-checks.json` +
  `tabla_resumen.md` en el baúl (Magi) y espejo Nextcloud.

## Notas de la campaña 2026-11-29 (HAL)

- **Piso de residuo a N=2000:** el residuo ~4e-10 no baja de la tolerancia
  1e-10 en ningún lenguaje: es el piso de redondeo en doble precisión
  (ε·u/h² ≈ 3e-10), no falta de convergencia. Todos llegan a 50 it. con
  el mismo residuo y el mismo error 2.2e-08. La solución es correcta.
- **Bug λ=3.6 (corregido 2026-11-29):** C/gcc, C++/g++, Fortran/gfortran
  y Cython reportaban falsamente «converged: true» porque el máximo del
  residuo ignoraba los NaN (comparaciones con NaN son falsas) y el JSON
  quedaba inválido (-nan). Corregido: NaN en el residuo → +inf
  (no convergido) y valores no finitos en JSON → null. Se repitieron
  solo esos 4 chequeos λ=3.6. Python/Octave/Wolfram y los compiladores
  Intel no tuvieron el bug (su residuo divergente se mantuvo finito).
- **Wolfram:** en este Wolfram Engine 15.0.1, `WolframKernel -script`
  NO llena `$ScriptCommandLine` (queda `{}`); los argumentos vienen en
  `$CommandLine` después del script. Los .wl leen los argumentos de ahí
  (con guarda de uso). Además reox no puede escribir en
  /home/rixuko/...: las salidas de Wolfram van a /tmp y se mueven con
  sudo -n chown a rixuko.
