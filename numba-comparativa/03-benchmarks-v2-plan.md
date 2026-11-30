# Plan — Benchmarks v2: Intel Python vs conda-forge (mismas versiones) vs último stack

Diseño de Neon High (gemini-4-neon-high, Skynet, 2026-11-29), con dos
verificaciones de disponibilidad en conda-forge hechas el mismo día
(python 3.11.11 y numba 0.68.1 para py314 existen). Este documento es
SOLO el plan: el código se escribe después de que Francisco apruebe la
lista de benchmarks.

## Por qué existe la v2

La v1 varió a la vez el distribuidor (Intel vs conda-forge) y la versión
de numba (0.59.1 vs 0.68.1), y eso atribuyó a Intel un 1.49x en raycast
y un 0.87x en stencil que en realidad eran efecto de versión (el control
059 lo demostró). La v2 usa un diseño de dos contrastes ortogonales para
eliminar ese confusor por construcción: A vs B pinea las mismas
versiones y aísla el efecto Intel; B vs C mantiene el distribuidor fijo
y mide el efecto de actualizar versiones.

## Los tres ambientes

| Componente | (A) Intel Python | (B) conda-forge, mismas versiones | (C) último stack conda-forge |
|---|---|---|---|
| Canal | Intel `intelpython3_full 2025.3.0` + numba conda-forge | conda-forge estricto (`--strict-channel-priority`) | conda-forge estricto |
| Python | 3.11.11, build Intel | **3.11.11** (disponible en conda-forge, builds h9e4cc4f_1/_2; verificado 2026-11-29) | **3.14.9** cp314 (build hcd007b5_100; verificado 2026-11-29) |
| GCC del intérprete | 14.2.0 (verificado) | Registrar desde `sys.version` al crear el env | Registrar desde `sys.version` al crear el env |
| NumPy | 2.3.2 (Intel, MKL) | 2.3.2 (conda-forge, OpenBLAS) | **2.5.5** (última py314; verificado 2026-11-29) |
| SciPy | 1.16.3 (Intel) | 1.16.3 (conda-forge) | **1.18.1** (última py314; verificado 2026-11-29) |
| Numba | 0.68.1 (conda-forge) | 0.68.1 (conda-forge) | **0.68.1** (build py314; verificado 2026-11-29) |
| BLAS / FFT | MKL 2025.3.1 + mkl_fft + mkl_umath | OpenBLAS + pocketfft | OpenBLAS + pocketfft (últimas) |

- A vs B aísla el efecto Intel. B vs C mide el efecto de actualizar.
  A vs C responde si hoy conviene seguir en Intel Python 3.11 o migrar
  al conda-forge actualizado en 3.14.
- En C, usar SIEMPRE el build estándar con GIL (`cp314`): el build
  `3.14.9 cp314t` (free-threaded) NO va en C — vive en el ambiente D
  (ver «Variantes JIT y no-GIL»), igual que `PYTHON_JIT=1` no se usa
  como configuración base de C, sino solo como variante medida en el
  Grupo 1 (ver misma sección).
- Las versiones de C se re-verifican y se pinean al congelar el entorno;
  las de arriba son las últimas disponibles el 2026-11-29.
- Caveat de B: 3.11.11 vs 3.11.18 es mismo minor y mismo bytecode
  (PEP 659), pero el build conda-forge usa otro GCC que el de Intel
  (15.3.0 en el 3.11.18 de v1; registrar el del 3.11.11 al crear B).
  Eso puede mover los benchmarks de Python puro un 2–8%.

## Lista de benchmarks propuestos (18 cargas, 3 grupos)

### Grupo 1 — Python puro (solo intérprete + stdlib `math`)

| # | Benchmark | Qué mide | Tamaño | Ambientes |
|---|---|---|---|---|
| 1 | `py_nbody` | Bucles numéricos anidados + aritmética float en el intérprete | 5 cuerpos, 1,000,000 pasos (Euler-Cromer) | A, B, C |
| 2 | `py_mandelbrot` | Bucles con ramificación por escape temprano + float escalar | 600×450, maxiter 200 | A, B, C |
| 3 | `py_spectral_norm` | Costo de llamadas Python-a-Python en bucles O(N²) | N=600, 10 iteraciones del método de potencias | A, B, C |
| 4 | `py_raytrace_oo` | Costo de objetos: instanciación, `__dict__`, métodos, GC | 16 esferas, 200×150, 1 rayo/px, profundidad 3, clases sin `__slots__` | A, B, C |

Descartes (con motivo): `fannkuch` (combinatorio, ajeno a física
computacional; el recorrido de listas ya lo cubren nbody y spectral
norm); `pidigits` con `decimal` (delega en C `libmpdec`, no mide el
intérprete); `chaos` (se solapa con Mandelbrot y raytrace_oo); `regex` /
`JSON` (motores en C, miden el compilador de la stdlib, no cómputo
científico).

### Grupo 2 — Numba `@njit` (LLVM)

| # | Benchmark | Qué mide | Tamaño | Ambientes |
|---|---|---|---|---|
| 5 | `nb_raycast` | Geometría + `prange`, sensible a la capa de hilos | 25,200,000 rayos (mismo kernel v1) | A, B, C |
| 6 | `nb_trascendentes_strict` | Trascendentes con precisión IEEE estricta | 30M float64, secuencial, fastmath=False | A, B, C |
| 7 | `nb_trascendentes_fast` | Vectorización de trascendentes (SVML/SLEEF) | 30M float64, secuencial, fastmath=True | A, B, C |
| 8 | `nb_stencil2d` | Ancho de banda de memoria, stencil 5 puntos | 4000×4000 float64 (256 MB), 50 iter | A, B, C |
| 9 | `nb_mandelbrot` | Cómputo en registros FP64, ramificación irregular | 4000×3000, maxiter 200, secuencial | A, B, C |

El Grupo 2 corre en C porque numba 0.68.1 py314 existe en conda-forge
(verificado 2026-11-29); se confirma de nuevo al congelar C.

### Grupo 3 — NumPy / SciPy (MKL vs OpenBLAS)

| # | Benchmark | Qué mide | Tamaño | Ambientes |
|---|---|---|---|---|
| 10 | `np_ufuncs_trascendentes` | ufuncs vectorizadas: `mkl_umath`/VML vs SIMD de NumPy | 30M float64 (misma entrada que 6–7) | A, B, C |
| 11 | `np_matmul` | DGEMM BLAS-3, compute-bound | 6000×6000 float64 (~432 GFLOPs) | A, B, C |
| 12 | `np_solve` | LU densa `dgesv` | 5000×5000, matriz bien condicionada | A, B, C |
| 13 | `np_eigh` | Diagonalización simétrica `dsyevd` | 3000×3000 simétrica real | A, B, C |
| 14 | `np_svd` | SVD densa `dgesdd` | 3000×2000, full_matrices=False | A, B, C |
| 15 | `np_fft2` | `np.fft.fft2` tal cual (mkl_fft vs pocketfft) | 4096×4096 complex128 | A, B, C |
| 16 | `sp_fft2_mt` | `scipy.fft.fft2` multihilo (workers = núcleos físicos) | 4096×4096 complex128 | A, B, C |
| 17 | `sp_spsolve_poisson` | SuperLU disperso (sin PARDISO) | Laplaciano 5 puntos, 400×400 (160,000 nodos) | A, B, C |
| 18 | `sp_rosenbrock_lbfgsb` | Overhead de despacho Python→optimizador | Rosenbrock n=300, L-BFGS-B | A, B, C |

## Trazabilidad v1 → v2

- **Se conservan tal cual (9):** `nb_raycast`, `nb_trascendentes`
  (strict y fast), `nb_mandelbrot`, `np_matmul`, `np_solve`, `np_svd`,
  `np_fft2`, `sp_rosenbrock_lbfgsb`, y el kernel de raycast idéntico.
- **Se modifican (3):** `nb_stencil2d` pasa de 20 a 50 iteraciones
  (misma huella 256 MB, pero ~1.0–1.5 s por corrida para bajar el ruido
  relativo); `eigvals` 2500×2500 no simétrico → `np_eigh` 3000×3000
  simétrico (el algoritmo simétrico es paralelo y es el relevante en
  mecánica cuántica, modos normales y PCA); `spsolve` Poisson pasa de
  200×200 a 400×400 (en 200 el tiempo lo domina el overhead simbólico).
- **Se descarta (1):** `sparse CSR matvec` (scipy.sparse es un bucle C++
  monohilo propio: no llama a MKL ni a OpenBLAS, no discrimina A vs B;
  5M nnz tarda milisegundos con mucho jitter; el régimen memory-bound
  ya lo mide mejor el stencil).
- **Se agregan (6):** los 4 de Python puro, `np_ufuncs_trascendentes`
  (el efecto `mkl_umath`/VML faltaba en v1 y es el contraste directo
  con numba 0.68.1) y `sp_fft2_mt` (elimina el sesgo "MKL multihilo vs
  pocketfft monohilo" de `np.fft`).

## Metodología v2

- **Semilla:** 12345 (heredada de v1), reinicializada de forma
  determinista dentro de cada benchmark (`default_rng(12345)` para
  NumPy/SciPy/Numba, `random.Random(12345)` para Python puro), para que
  los datos no dependan del orden de ejecución. Generación de datos
  fuera de la ventana cronometrada.
- **Repeticiones: 7 por benchmark, ambiente y máquina** (v1 usaba 3).
  Con n=7 la mediana es un dato observado exacto, un outlier aislado no
  mueve mediana ni IQR, y se pueden hacer intervalos de confianza por
  bootstrap. Tiempo estimado de campaña: ~35–45 min por máquina.
- **Estadísticas:** primarias robustas — mediana, IQR (Q3−Q1) y mínimo.
  Secundarias — media, desviación estándar muestral, coeficiente de
  variación y máximo (indicador de throttling o ruido del SO).
  Speedups como cociente de medianas con IC 95% por bootstrap. Toda
  diferencia menor al 3% (o con IC 95% que incluya 1.0) se clasifica
  como "empate técnico / dentro del ruido".
- **Verificación numérica:** cada benchmark registra un checksum
  (suma, norma L2 o entero) y se valida que A, B y C den resultados
  equivalentes dentro de tolerancia, reportando discrepancias de ULPs
  bajo fastmath=True.
- **JIT y warmup:** 1 corrida de warmup completa fuera del cronómetro
  para numba (compila; `NUMBA_CACHE` desactivado) y para NumPy/SciPy
  (arranca pools de hilos, calienta páginas). Para Python puro, 1
  warmup breve para que el especializador adaptativo (PEP 659) alcance
  estado estacionario. El tiempo de compilación JIT se registra aparte
  como metadato, nunca sumado al kernel. Cronómetro
  `time.perf_counter()` solo sobre el kernel. `gc.collect()` entre
  repeticiones (fuera del reloj); GC habilitado durante la medición
  (imprescindible en `py_raytrace_oo`).
- **Registro obligatorio por corrida:** `sys.version` completo (GCC,
  marca de build), `sys.executable`, `sysconfig` (CC, CFLAGS, estado
  del GIL en 3.14), versiones de numpy/scipy/numba/llvmlite,
  `numpy.show_config()` y `scipy.show_config()` completos (BLAS/LAPACK,
  LP64/ILP64), estado de numba (`threading_layer`, hilos,
  `DISABLE_INTEL_SVML`, presencia de `libsvml.so`, auditoría de
  símbolos `__svml_*` en el ensamblado de `nb_trascendentes_fast`),
  variables de entorno (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `NUMBA_NUM_THREADS`,
  `NUMBA_THREADING_LAYER`, `MKL_DYNAMIC`, `OMP_PROC_BIND`,
  `PYTHON_JIT`), hardware y SO (`uname -a`, `lscpu`, gobernador de
  energía, Turbo Boost, loadavg) y **temperatura de CPU + frecuencia
  real antes y después de cada benchmark**. Identificador de máquina,
  ronda, posición, timestamp UTC y checksum del resultado.
- **Orden de ejecución (anti-sesgo):** prohibido correr las 7
  repeticiones de A, luego 7 de B y luego 7 de C. Diseño en 7 bloques
  balanceados con permutación rotativa, cada ambiente en un proceso
  Python separado: R1 A→B→C, R2 B→C→A, R3 C→A→B, R4 A→C→B, R5 C→B→A,
  R6 B→A→C, R7 orden sorteado con semilla 12345.
- **Enfriamiento térmico:** pausa de 15 s entre cargas multihilo
  pesadas en Magi; en HAL, mínimo 45 s o hasta que el paquete CPU baje
  de 55 °C antes del siguiente kernel multihilo o ambiente. Máquinas
  sin aplicaciones de usuario ni actualizaciones activas, gobernador
  `performance`, HAL siempre con AC conectado.

## Riesgos y confusores

1. **GCC distinto del intérprete** (14.2.0 Intel vs el de conda-forge
   en B vs el de C): puede mover el Grupo 1 un 2–10%. No se recompila
   Python (validez ecológica: el lector usa los binarios publicados);
   se registra `sys.version` + CFLAGS y se reporta como caveat que A
   vs B en Python puro compara binarios distribuidos distintos.
2. **OpenBLAS vs MKL + componentes Intel** (`mkl_fft`, `mkl_umath`):
   el confusor se convierte en variable medida con el par
   `np_fft2`/`sp_fft2_mt` y la carga `np_ufuncs_trascendentes`, más el
   volcado de `show_config()`.
3. **Hilos y Hyper-Threading:** Magi 4 físicos/8 lógicos, HAL 6/12.
   MKL tiende a núcleos físicos; OpenBLAS o `prange` pueden lanzar en
   todos los lógicos. Decisión pendiente (abajo): fijar hilos a núcleos
   físicos o medir out-of-the-box.
4. **Turbo Boost y throttling térmico (crítico en HAL):** bajo AVX2/
   AVX-512 sostenido HAL agota PL2 y baja frecuencia, comprimiendo
   diferencias reales (posible explicación del matmul 1.07x en HAL vs
   1.56x en Magi en v1). Control: rondas rotadas, cooldown < 55 °C,
   gobernador `performance`, registro de temperatura y frecuencia.
5. **Caché L3 y downclocking AVX-512:** Magi 8 MB L3/AVX2, HAL 12 MB
   L3/AVX-512 (MKL usa AVX-512 agresivo en Tiger Lake y a veces baja
   la frecuencia). Todas las cargas memory-bound quedan claramente por
   encima de 12 MB (stencil 256 MB, trascendentes 480 MB, matmul
   864 MB, fft2 256 MB) y las escalares compute-bound por debajo de
   L1/L2.
6. **Ausencia de SVML en numba 0.68.1:** auditar el ensamblado de
   `nb_trascendentes_fast` en los tres ambientes y reportar en tabla
   si hubo o no emisión de símbolos SVML.
7. **Builds de Python 3.14:** el build `cp314t` free-threaded y
   `PYTHON_JIT=1` no forman parte de la configuración base de C;
   se miden como variantes aparte (ambiente D y variante JIT en C,
   ver «Variantes JIT y no-GIL»); verificar el estado del GIL en los
   metadatos de cada ambiente.

## Decisiones pendientes de Francisco

1. **Política de hilos:** ¿fijar hilos a núcleos físicos (4 Magi, 6
   HAL) en A, B y C para aislar el rendimiento algorítmico, o medir
   sin tocar variables de entorno (lo que experimenta un usuario por
   defecto)? Intermedia: físicos como experimento principal + una
   subcorrida out-of-the-box solo en `np_matmul` y `nb_raycast`.
2. **Parche de Python en B:** ¿pinear exactamente `python=3.11.11`
   en conda-forge (existe: builds h9e4cc4f_1/_2, verificado 2026-11-29)
   o usar el `3.11.18` actual documentando el caveat? Recomendación
   del diseño: 3.11.11 exacto, porque existe.
3. **Contingencia numba en 3.14:** ya no hace falta — numba 0.68.1
   py314 existe en conda-forge (verificado 2026-11-29). Solo queda
   confirmar al congelar C. Si algo cambia, ¿Grupo 2 solo en A y B,
   o C en el Python más reciente con stack completo?
4. **`eigvals` → `eigh`:** ¿confirmas migrar a diagonalización
   simétrica (mayor relevancia física y paralelismo real) o conservar
   `eigvals` no simétrico para comparar fila por fila con v1?
5. **Régimen térmico en HAL:** ¿Turbo activado con cooldown < 55 °C y
   monitoreo (escenario real de laptop), o además un control con Turbo
   desactivado para aislar el rendimiento por ciclo?
6. **Formato de publicación y presupuesto:** ¿un solo artículo extenso
   con los tres ambientes y tres grupos, o dos entregas (1: A vs B,
   "efecto Intel puro + mito SVML/MKL"; 2: B vs C, "qué gana actualizar
   a Python 3.14")? ¿Te parece el presupuesto de ~35–45 min por
   máquina y los tamaños propuestos?

## Variantes JIT y no-GIL (aprobadas 2026-11-29)

Aprobadas por Francisco el 2026-11-29 14:06 junto con la lista de
benchmarks y la pausa térmica («Sí, me agrada incluyendo la pausa
térmica»).

### (a) JIT on/off en el ambiente C (`PYTHON_JIT`)

- Solo Grupo 1 (Python puro): se corre cada carga del Grupo 1 dos
  veces en C, una con `PYTHON_JIT=1` y otra con `PYTHON_JIT=0`
  (configuración base de C).
- Al crear C se verifica que el build de conda-forge de Python 3.14
  tenga JIT (`python -c "import sys; print(sys._jit)"` o equivalente).
  Si el build no trae JIT, la variante se omite y se registra el motivo
  en el informe (no se inventa el dato).
- El tiempo de compilación JIT no se suma al kernel; se registra aparte
  como metadato, igual que el warmup de numba.
- La variante JIT se reporta dentro de la entrega 02 (B vs C), no como
  entrega aparte.

### (b) Ambiente D: Python 3.14t free-threaded (`nogil-314t`)

- Python 3.14t (`cp314t`, conda-forge, hasta 3.14.10) con numpy/scipy
  instalados por pip (ruedas cp314t de PyPI). Al crear D se verifican
  import, versiones y `numpy.show_config()`, y el estado sin GIL
  (`sysconfig.get_config_var('Py_GIL_DISABLED')` o equivalente).
- Grupo 2 (numba) EXCLUIDO de D: numba no soporta builds sin GIL.
- Si el pip de numpy/scipy falla, D corre solo el Grupo 1; se registra
  el alcance real en el informe.
- D se reporta dentro de la entrega 02 (B vs C), en la misma sección
  que la variante JIT («JIT y no-GIL»).

## Decisiones aplicadas (resoluciones de Francisco, 2026-11-29 14:06)

Resuelven las 6 decisiones pendientes de arriba; la aprobación cubre
la lista de benchmarks, estas resoluciones, las variantes JIT/no-GIL
y la pausa térmica.

1. **Política de hilos (intermedia):** experimento principal con hilos
   fijados a núcleos físicos (4 Magi, 6 HAL;
   `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
   `NUMBA_NUM_THREADS` = físicos) + una subcorrida out-of-the-box
   (sin tocar variables de entorno) solo en `np_matmul` y `nb_raycast`.
2. **Parche de Python en B:** `python=3.11.11` exacto en conda-forge
   (recomendación del plan).
3. **Numba en C:** se confirma al congelar C (0.68.1 py314); el Grupo 2
   corre en A, B y C.
4. **`eigvals` → `eigh`:** migración confirmada (diagonalización
   simétrica 3000×3000, como propone el plan).
5. **Régimen térmico en HAL:** Turbo activado con cooldown < 55 °C y
   monitoreo (escenario real de laptop); sin control adicional con
   Turbo desactivado (presupuesto de tiempo).
6. **Formato de publicación:** dos entregas como en la v1 — 01: A vs B
   («efecto Intel puro»); 02: B vs C («qué gana actualizar») con la
   sección JIT/no-GIL dentro de la 02. Presupuesto ~35–45 min por
   máquina y tamaños propuestos, aceptados.

## Estado

- Plan aprobado: SÍ, por Francisco el 2026-11-29 14:06 («Sí, me agrada
  incluyendo la pausa térmica»). Aprobación cubre: lista de 18
  benchmarks, variantes JIT y no-GIL, las 6 decisiones aplicadas y la
  pausa térmica (15 s Magi / 45 s o < 55 °C HAL).
- Código: no escrito (se escribe tras la aprobación de esta lista).
  Entornos B, C y D: en creación (Fase 1), con las versiones pineadas
  de la tabla de arriba.
