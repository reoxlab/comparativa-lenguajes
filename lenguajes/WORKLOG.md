## WORKLOG — campaña Bratu HAL

- 17:34 tarea recibida; toolchain verificado: gcc 15.2.0, gfortran 15.2.0 (apt, recién instalado), icx/icpx/ifx oneAPI 2026.1, Octave 11.1.0, Wolfram 15.0.1 (reox), intel-python (py 3.11.11, numpy 2.3.2, scipy 1.16.3, cython 3.3.2).
- beta exacta verificada: lam=2 beta=1.178775526938701 umax=0.328952421341114; lam_c=3.513830719125161 (beta_c=2.399357280515467).
- 17:40 builds: gcc/g++/gfortran/icx/icpx/ifx + Cython OK. Fortran: gfortran rechazó 0.0/0.0 en tiempo de compilación; corregido con ieee_arithmetic (ieee_value/ieee_is_nan).
- 17:40 smokes N=200 lam=2: C/C++/Fortran/Python/Cython correctos (it=4 updates, residuo ~1e-12, err máx 2.20e-06, umax 0.328946027, checksum 43.6033838837325). ifx: libimf.so faltaba sin setvars (se resuelve con setvars.sh). Octave: las funciones locales en script no se ven antes de definirse; solver movido a solve_bratu.m.

## 2026-11-29 17:44 — Decisión de Francisco: Bratu = SOLO verificación
- A N=200 el solve tarda ~0.03 s; dominan arranque del intérprete y ruido.
- Se reporta error vs exacta 1D y vs λ_c, LOC, complejidad, dev. Tiempos
  Bratu = dato secundario, sin conclusiones de velocidad. SPEC-bratu.md y
  analyze.py reenfocados (tabla lidera con verificación; tiempos al final).
- Plan.md actualizado en Magi (Bratu = verificación).

## 2026-11-29 17:45 — Decisión de Francisco: velocidad = N-cuerpos/Kepler (velocity Verlet)
- Parámetros (piloto HAL): N=1024, 1000 pasos, dt=0.001 (T=1.0), eps=0.01.
  C ~2.20 ms/paso (1000 pasos ≈ 2.2 s); Python numpy ~65.4 ms/paso (≈65 s/rep).
- CI idénticas en los 7 lenguajes: gen_ic.py (semilla 12345, esfera unidad,
  virial 2K/|U|=1, U=-0.595714328345, K=0.297857164172). Archivos ic_n1024.txt,
  ic_kepler_r1.txt (T=2π), ic_kepler_r4.txt (T=16π).
- Kepler smokes 17:52: TODOS los lenguajes cierran la órbita (r=1: 1.047e-06,
  r=4: 6.545e-08) con deriva energética ~1e-14; E0 idéntica a 1e-14 entre
  lenguajes; n1024x100 drift 7.7e-07 (compilados) / 2.3e-07 (Python/Cython).
- Bugs corregidos en los smokes: (1) vectorizados (Python/Octave/Wolfram)
  daban NaN con eps=0: diagonal r2=0 → 0*inf; diagonal r2=inf ahora.
  (2) Cython: m no contiguo (data[:,0]) → ascontiguousarray.
- SPEC-nbody.md, nbody.c/.cpp/.f90/.py/.m (+nb_accel.m, nb_energy.m),
  nbody.wl, nbody_cy.pyx + setup_nbody.py + nbody_cy_run.py,
  run_campaign_nbody.sh, analyze_nbody.py. Builds OK (gcc/icx/g++/icpx/
  gfortran/ifx/Cython). Plan.md actualizado.

## 2026-11-29 17:55 — Wolfram Bratu: args y smoke
- `WolframKernel -script` NO llena $ScriptCommandLine (={}) en Engine 15.0.1;
  los args vienen en $CommandLine tras el script. bratu.wl y nbody.wl leen
  de ahí (con guarda de uso). El primer smoke (17:41) quedó colgado al 100%
  CPU 13 min por los args vacíos (residuo $Failed) y se mató (kill -9).
- Wolfram Bratu 17:55 (5 corridas, 6 s): N200 err 2.204e-06 (idéntico a los
  demás), N2000 err 2.223e-08; lam1 err 3.5e-07; lam35 err 1.53e-04;
  lam36 NO converge (res 7.7e62) como debe ser.
- reox no escribe en /home/rixuko/...: salidas Wolfram a /tmp, luego
  sudo -n chown a rixuko + mv a results_raw/.

## 2026-11-29 17:56 — Campaña Bratu (no-Wolfram) TERMINADA
- Driver run_campaign.sh (2ª corrida) terminó 17:54:59, exit=0, 45 JSONs.
  Con Wolfram: 50 JSONs. Lentitud (~3 min/variante) por la pausa térmica:
  el kernel Wolfram colgado calentó el CPU a 76-79 °C y cada pausa esperó
  los 45 s completos. Sin el kernel colgado, las pausas serán cortas.
- N2000: TODOS los lenguajes it=49/50, res ~3.9e-10, conv=False,
  err 2.223e-08. Es el piso de redondeo (ε·u/h² ≈ 3e-10), no falta de
  convergencia; la tolerancia 1e-10 está por debajo del piso a N=2000.
- Bug λ=3.6 (2026-11-29 17:58): c-gcc, cpp-gxx, cython y f-gfortran
  reportaban converged=true y JSON inválido (-nan): el máximo del residuo
  ignoraba los NaN. Corregido (NaN→+inf en el residuo; no finitos→null en
  JSON) y repetidos solo esos 4 chequeos: ahora conv=False, res null,
  it=50 (49 en Cython). c-icx/cpp-icpx/f-ifx/octave/python/wolfram ya
  estaban correctos (residuo divergente finito).

## 2026-11-29 18:00 — Bratu: análisis y entrega
- analyze.py reenfocado (verificación primero; tiempos al final, secundarios).
  Resultados: las 10 variantes idénticas — N=200 err 2.20e-06 (4 it),
  N=2000 err 2.22e-08, cociente 99 (≈100, O(h²) confirmado).
  λ=1.0 err 3.52e-07 (3 it), λ=3.5 err 1.53e-04 (7 it), λ=3.6 NO converge
  en las 10. LOC 51 (Octave) – 158 (Fortran). Tiempos secundarios N=200:
  compilados 0.008–0.010 ms, Cython 0.013 ms, Octave 0.368 ms, Python
  0.790 ms, Wolfram 1.125 ms.
- Entregables en Magi (reox:reox 664 + ACL): resultados/bratu-hal-*.json
  (10), bratu-hal-checks.json, tabla_resumen.md. Espejo Nextcloud OK
  (rsync Magi→Skynet, scan 15 actualizados 0 errores, 2º pase 0/0).

## 2026-11-29 18:03–18:08 — Wolfram N-body: dos bugs de empaquetado
- Bug 1: diagonal Infinity (símbolo) en accel + división por cero en
  energy con eps=0: kep1/kep4 daban $Failed (Power::infy, Indeterminate).
- Bug 2: DiagonalMatrix[Table[Infinity]] desempaqueta los arreglos
  (Infinity es símbolo): n1024x20 a 103% CPU, 3.3 GB, >4 min para 20 pasos.
  Primer intento con 1e300 + DiagonalMatrix: sigue desempaquetado
  (DiagonalMatrix devuelve SparseArray) y además munfl (1e-450) ensucia
  el JSON por stdout.
- Arreglo final: diagonal a 1e100 con Do[r2[[i,i]] = 1e100, ...] (asignación
  Part, mantiene empaquetado) + Off[General::munfl]. Reintento en curso.
- Lección: en Wolfram, cualquier símbolo (Infinity) o SparseArray en una
  operación con arreglos empaquetados los desempaqueta y el cálculo se
  vuelve 1000x más lento; verificar con Developer`PackedArrayQ.
- /tmp tiene sticky bit: los archivos de reox solo los borra reox o sudo.

## 2026-11-29 18:12 — Wolfram N-body: empaquetado resuelto (4º intento)
- Causa raíz: 2 tokens con notación e ("6.5487112597517605e-05",
  "-9.8323661665737649e-05") se parseaban como 6.5*e-5 (símbolo) y
  desempaquetaban todo desde readIC. Además Outer desempaqueta (0.17 s
  por llamada) e Infinity/DiagonalMatrix también.
- Arreglo final en nbody.wl: parseNum (e->*^), ToPackedArray
  explícito, diferencias por pares con ConstantArray/Transpose,
  diagonal con Do-Part a 1e100, 1/Sqrt al cubo, Off[General::munfl].
  Accel: 0.66 s -> 0.035 s por paso (19x).
- Smokes Wolfram 18:12 (7 s los 3): kep1 cierre 1.047e-06, kep4 6.545e-08,
  n1024x20 E0/drift/checksum idénticos a Python/Cython; ~46 ms/paso
  (1000 pasos ≈ 46 s/rep).
- Driver N-cuerpos lanzado 18:12:49 (pid 370851, nohup). Wolfram de la
  campaña se corre aparte, después del driver.

## 2026-11-29 18:13–18:37 — Campaña N-cuerpos COMPLETA (driver + Wolfram)
- Driver 18:13:59–18:32:06, exit 0: builds 7/7 OK; 27 JSONs (9 variantes
  x n1024 + kep1 + kep4); 0 .err no vacíos; todos los JSON válidos.
  Primer intento falló por run_campaign_nbody.sh sin +x (scp no lo
  pone); chmod +x y relanzado 18:13:59.
- Wolfram n1024 (7 reps, 1000 pasos): 18:32:22–18:37:27 (5:05), exit 0,
  mediana 43.355 s, drift 3.48e-07 idéntica a las demás.
- RESULTADOS (mediana [IC 95%], N=1024, 1000 pasos): c-icx 1.735 s,
  f-ifx 1.807, f-gfortran 1.858, cpp-icpx 2.008, cpp-gxx 2.081, c-gcc
  2.187, cython 2.433, wolfram 43.355, octave 60.946, python 64.703.
  Intel vence a GNU ~20% en C; Fortran es lo más rápido de GNU.
- Verificación: deriva energética 3.48e-07 IDÉNTICA en las 10
  variantes; E0 = -0.297857164172 en todas (Octave difiere en 1e-12);
  Kepler: cierre r=1 1.05e-06 y r=4 6.55e-08 en TODAS, deriva ~1e-14.
  Octave (60.9 s) ligeramente más rápido que Python (64.7 s).
- Entregables en el baúl Proyectos/comparativa-lenguajes/resultados/:
  nbody-hal-<variante>.json (10), nbody-hal-kepler.json,
  tabla_resumen_nbody.md; SPEC-bratu.md y SPEC-nbody.md en la raíz
  del proyecto. Espejo Nextcloud 18:38: 16 actualizados / 0 errores,
  2.º pase 0/0. Copias en VM ~/workspace/bratu/resultados-nbody/.

## 2026-11-29 18:47–18:53 — Variante Numba (adicional de Python)
- Orden de Francisco 18:44: ejecutar los benchmarks con Numba, solo HAL.
- Implementación: nbody_numba.py (@njit, KDK) y bratu_numba.py (@njit + Thomas),
  mismo CLI y mismo JSON que nbody.py / bratu.py; entorno intel-python HAL
  (numba 0.68.1, sin SVML). Driver run_numba.sh (pausa térmica como la campaña).
- Lección de velocidad: la primera versión (bucle N×N + r2**-1.5) dio 16.6 s/rep.
  Corregido a bucle por pares i<j con tercera ley de Newton + 1/sqrt(r2) al cubo
  (igual que nbody.c / nbody_cy.pyx): 2.88 s/rep. pow() bloquea la vectorización.
- Campaña 18:48:37–18:49:39, exit 0, 8 JSONs, 0 .err no vacíos, temp máx 50 °C.
- RESULTADOS N-cuerpos (N=1024, 1000 pasos, 7 reps): mediana 2.882 s
  [2.882, 2.884], deriva 3.48e-07 idéntica a la campaña; Kepler r=1 cierre
  1.05e-06, r=4 cierre 6.55e-08, derivas ~1e-14. Ranking: 7.º de 11
  (entre Cython 2.433 s y Wolfram 43.355 s); 22.4x más rápido que Python
  numpy (64.703 s); 1.32x más lento que C/gcc, 1.66x que C/icx.
- Bratu verificación: N=200 err 2.20e-06 (it=4), N=2000 err 2.22e-08
  (it=50, res 4.5e-10, piso de redondeo); lam1 err 3.52e-07, lam35 err
  1.53e-04, lam36 NO converge. Tiempos secundarios: N=200 0.013 ms,
  N=2000 1.318 ms.
- analyze.py y analyze_nbody.py parcheados (variante numba, LOC 120 nbody /
  91 bratu, complejidad 3, dev 0.3 h / 0.2 h). Entregables en el baúl:
  nbody-hal-numba.json, bratu-hal-numba.json, nbody-hal-kepler.json y
  bratu-hal-checks.json actualizados, tablas actualizadas. Espejo Nextcloud
  18:52: 1.er pase 7 actualizados / 0 errores, 2.º pase 0/0; md5 verificados.
