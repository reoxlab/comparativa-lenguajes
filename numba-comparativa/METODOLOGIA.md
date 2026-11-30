# Metodologia — numba-comparativa (2026-11-29)

Comparativa medida, no estimada: Numba Intel vs Numba normal, Intel Python vs
Python conda, y numpy/scipy MKL vs OpenBLAS, en Magi y HAL. Todo local en las
maquinas de Francisco. Modelos usados solo para redactar y revisar: Neon High
(borradores) y Carbon High (revision); nunca Argon.

## Hardware verificado
- Magi: Intel Core i7-7700 a 3.60 GHz (max 4.2 GHz), 4 nucleos / 8 hilos,
  30 GB RAM, Ubuntu 26.04.1 LTS, kernel 7.0.0-44. Disco raiz 286 GB libres.
- HAL: Dell G15 5511, Intel Core i5-11260H a 2.60 GHz (max 4.4 GHz),
  6 nucleos / 12 hilos, 18 GB RAM, Ubuntu 26.04.1 LTS, kernel 7.0.0-43.
  Disco 314 GB libres. OJO: HAL se creia i7-11800H; verificado por cpuinfo
  es i5-11260H. Usar el dato correcto en cualquier publicacion.
- Conda: /opt/conda, conda 26.7.1, en ambas maquinas.

## Ambientes (4 por maquina, identicos en ambas; detalle en resultados/versiones-*.txt)
| Env | Python | numpy | scipy | numba | llvmlite | BLAS | SVML |
|---|---|---|---|---|---|---|---|
| numba-normal | 3.11.18 conda-forge | 2.3.2 OpenBLAS conda-forge | 1.16.3 conda-forge | 0.68.1 conda-forge | 0.50.0 | OpenBLAS | no |
| numba-intel | 3.11.18 conda-forge | 1.26.4 MKL canal intel | 1.13.1 conda-forge | 0.59.1 canal intel | 0.42.0 | MKL 2024.2.0 | si |
| intel-python | 3.11.11 build Intel | 2.3.2 MKL 2025.3 Intel | 1.16.3 Intel | 0.68.1 conda-forge | 0.50.0 | MKL 2025.3 | no |
| numba-normal-059 (control) | 3.11.18 | 1.26.4 OpenBLAS | 1.13.1 | 0.59.1 conda-forge | 0.42.0 | OpenBLAS | no |

- numba-intel: el canal anaconda.org/intel esta muerto (repodata 301, luego
  403). El numba 0.59.1 se instalo del espejo TUNA de anaconda/cloud/intel:
  https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/intel
- intel-python: del canal oficial actual
  https://software.repos.intel.com/python/conda/ (python + numpy + scipy
  Intel; ese canal NO trae numba, por eso numba es 0.68.1 conda-forge).
- Creacion: conda como usuario reox con sudo desde /tmp (como rixuko falla
  por ToS no aceptado en pkgs/main/r; con cwd /home/rixuko falla el spawn
  de multiprocessing). Env intel-python se creo por pasos (python, luego
  numpy, luego scipy 1.16.3, luego numba+matplotlib) porque scipy 1.17.0
  exige mkl 2026 y Python 3.14 segun el resolvedor.
- Cobra (el env que Francisco creia con ambos numbas): Magi Cobra tiene
  numba NORMAL 0.65.1 de pkgs/main, Python 3.14.7, numpy 2.4.6; HAL cobra
  tiene numba NORMAL 0.66.0 de pkgs/main, Python 3.14.7, numpy 2.4.6.
  Ninguno tenia numba Intel.

## Hallazgo central: el numba Intel es byte-identico al normal
- numba 0.59.1 Intel (TUNA) y numba 0.59.1 conda-forge tienen el mismo sha256:
  d04a4ae9207492a7e40135eef2a0c79da2d6ed53baf4b72a0ff533dd5fd838a9.
  Igual llvmlite 0.42.0 (21d3d7d7cd5cd42d9783d828c885a5bc6f4caf91c95afedcf097ed18b5b08a15).
- SVML se activa por libsvml.so visible (LD_LIBRARY_PATH al lib del env
  Intel): 51 menciones en el IR LLVM con el, 0 sin el. Numba 0.68.1 nunca
  emite SVML aunque libsvml.so este presente (soporte eliminado aguas arriba).
- Capa de hilos verificada por /proc/self/maps tras correr codigo paralelo:
  TBB en los 4 envs (tbbpool.so); numba.config.THREADING_LAYER no lo revela
  (queda en default). Envs 1 y 4 recibieron tbb de conda-forge para
  estandarizar; fuera de la caja eran OpenMP/libgomp.

## Intel Python oficial: no se descargo el instalador oneAPI
- La pagina oficial de Intel dice que el instalador standalone de Intel
  Distribution for Python se retira y que el metodo actual es conda, mamba
  o pip con el canal software.repos.intel.com/python/conda.
- El instalador offline de oneAPI Toolkit 2026.2 pesa 2,313,929,405 bytes
  (2.31 GB) y NO contiene componente Python (la guia de instalacion 2026.2
  lista Intel Python como instalacion aparte); el oneAPI 2026.1 ya instalado
  en HAL tampoco trae Python (su installer lista cero productos Python).
- Decision: NO descargar 2.31 GB para nada. El env intel-python (canal
  conda Intel) YA ES la distribucion oficial. Espacio verificado antes de
  decidir: Magi 286 GB libres en raiz, HAL 314 GB libres (cabia de sobra;
  el motivo de no bajarlo es que no contiene Python, no el espacio).

## Benchmark
- Script unico: codigo/benchmark_numba.py (mismo codigo, 4 envs, 2 maquinas).
- Semilla fija 12345. Warmup sin medir (compila kernels njit, arranca pools
  de hilos). 3 repeticiones por carga; se reporta mediana, media y desviacion
  estandar. La compilacion JIT NO se mide. Medicion con time.perf_counter
  solo del kernel; la generacion de datos queda fuera. Hilos: los que cada
  libreria decide por defecto (todos los nucleos).
- Cargas (13): (a) raycast 30 gen x 200 coches x 600 pasos x 7 rayos =
  25.2M rayos, 64 segmentos; (b) trascendentes 30M elementos sin+cos+exp+sqrt,
  con y sin fastmath; (c) stencil 4000x4000, 20 iter, prange; (d) Mandelbrot
  4000x3000, maxiter 200; (e) matmul 6000x6000; (f) solve 5000x5000, eigvals
  2500x2500, svd 3000x2000; (g) fft2 4096x4096; (h) sparse CSR 200000x200000,
  5M nnz, 100 matvec por rep, mas spsolve Poisson 200x200; (i) Rosenbrock
  n=300, L-BFGS-B.
- Incidente: la primera corrida murio en scipy.sparse.random, que intenta
  reservar un arreglo int64 de 200000 al cuadrado (298 GiB,
  _ArrayMemoryError). Se corrigio construyendo la CSR a mano con indices
  aleatorios y la misma semilla. Sin JSON validos de esa corrida; la segunda
  corrida (tras el parche) es la que cuenta.
- Nota de rigor: en el brief y en los borradores la carga (b) se llamo
  trascendentes; sqrt es algebraica, no trascendente. Los borradores ya lo
  aclaran (funciones elementales sin, cos, exp y sqrt; SVML las vectoriza).

## Resultados
- 8 JSON en resultados/: magi_numba-normal.json, magi_numba-intel.json,
  magi_intel-python.json, magi_numba-normal-059.json, hal_*.json (mismos 4).
  13 cargas cada uno. Tabla: graficas/tabla_resultados.md.
- Graficas: graficas/magi_tiempos.png, magi_speedup.png, hal_tiempos.png,
  hal_speedup.png. Generadas con graficas/generar_graficas.py (matplotlib,
  env numba-normal). Verificadas: 2250x975 y 2250x900, contenido real.
- Numeros principales (speedup = tiempo normal / tiempo env):
  Magi: trascendentes fastmath Intel 4.27x, sin fastmath 2.54x; raycast
  Intel 1.49x pero control 059 igual (efecto version, no build); stencil
  Intel 0.87x (mas lento); matmul MKL 1.56x; solve 1.28x; eig 1.51x;
  SVD 1.67x; FFT2 3.82x; sparse 1.01x; Rosenbrock 0.88x.
  HAL: trascendentes fastmath Intel 1.63x, sin fastmath 1.77x; raycast
  Intel 1.25x, control 1.28x (version); stencil 0.82x; matmul MKL 1.07x;
  solve 1.70x; eig 1.68x; SVD 2.96x; FFT2 3.03x; sparse 1.01-1.06x;
  Rosenbrock 0.88x. Intel Python iguala a numba-intel en cargas MKL y a
  numba-normal en cargas numba.

## Limitaciones y amenazas a la validez
- 3 repeticiones, una sola semilla (12345), tamanos concretos elegidos para
  que MKL se note; con tamanos pequenos las diferencias se achican.
- El canal Intel tiene numba congelado en 0.59.1 (junio 2024, max Python
  3.11, exige numpy menor que 2.0); no es comparable con numba actual en
  todo: el control 059 existe justo para separar version de build.
- scipy 1.13.1 en los envs con numpy 1.26.4 frente a scipy 1.16.3 en los
  demas: parte de las diferencias pequenas (Rosenbrock, FFT2 del control)
  puede venir de la version de scipy/numpy, no del build.
- Frecuencias y turbo no fijados; las corridas se hicieron con las maquinas
  en uso normal de fondo (sin otra carga pesada).
- Recomendacion justificada con los numeros en los borradores; no se
  extrapola fuera de estos tamanos y procesadores.

## Archivos del proyecto
- codigo/benchmark_numba.py — benchmark (parche sparse aplicado 01:03).
- resultados/ — 8 JSON + versiones-magi.txt + versiones-hal.txt.
- graficas/ — generar_graficas.py, 4 PNG, tabla_resultados.md.
- borradores/ — 01-numba-intel-vs-normal.md (Neon, revisado por Carbon),
  02-intel-python-vs-conda.md (Neon, revisado por Carbon),
  revision-carbon.md (informe de revision), brief.md (datos dados a los
  modelos). Correcciones de Carbon aplicadas; marcador TUNA sustituido por
  la URL real y verificado.
- METODOLOGIA.md — este archivo.

## Addendum 2026-11-29 — Reinstalación de Intel Python desde el canal oficial

Por orden de Francisco (2026-11-29 13:23), el entorno intel-python se
reinstaló siguiendo la receta OFICIAL de Intel
(https://www.intel.com/content/www/us/en/developer/articles/technical/get-started-with-intel-distribution-for-python.html,
leída el 2026-11-29):

    conda create -n intel-python intelpython3_full python=3.11 \
        --override-channels \
        -c https://software.repos.intel.com/python/conda/ \
        -c conda-forge --strict-channel-priority

El entorno anterior (Python 3.11.11, instalado desde el espejo TUNA del
canal de Intel) se borró el 2026-11-29. El entorno nuevo vive en
/home/rixuko/.conda/envs/intel-python (propiedad de rixuko; el anterior
vivía en /opt/conda/envs/intel-python, propiedad de reox).

Versiones del entorno nuevo (idénticas a las del anterior en todo lo
relevante para el benchmark):
- Python 3.11.11, build de Intel Corporation, [GCC 14.2.0]
- intelpython3_full 2025.3.0, mkl 2025.3.1, numpy 2.3.2, scipy 1.16.3,
  numba 0.68.1 (conda-forge), tbb 2022.3.1
- numpy con BLAS/LAPACK MKL verificado (mkl-dynamic-ilp64-iomp 2025.3)
- Smoke test del ejemplo de Intel (solve 1000x1000): 0.030 s
- Única diferencia: intel-cmplr-lib-rt 2025.3.3 (antes 2026.2.1, el
  entorno viejo había quedado por encima del pin de intelpython3_full
  2025.3.0); es solo la librería runtime de C++, no afecta a los kernels
  de cómputo.

Notas de la reinstalación:
- El conda actual exige aceptar los ToS de Anaconda para los canales
  defaults (pkgs/main, pkgs/r); NO se aceptaron: se usó
  --override-channels para que conda solo tocara el canal oficial de
  Intel y conda-forge. Tampoco se modificó ~/.condarc.
- conda create --clone falla en este entorno por el post-link de
  intel-gpu-ocl-icd-system (el enlace .icd ya existe tras la copia y
  el script aborta); la reinstalación se hizo con un conda create
  limpio bajo el nombre definitivo.
- HAL reinstalado el mismo día (2026-11-29 13:29, por orden de Francisco):
  misma receta oficial, mismo resultado (Python 3.11.11, GCC 14.2.0,
  intelpython3_full 2025.3.0, mkl 2025.3.1, numpy 2.3.2, scipy 1.16.3,
  numba 0.68.1, MKL verificado; smoke solve 1000x1000: 0.016 s).
  El entorno viejo de HAL (vía TUNA, en /opt/conda/envs) se borró y el
  nuevo vive en /home/rixuko/.conda/envs/intel-python. Fricción igual
  que en Magi: conda env remove se niega por el ToS de Anaconda no
  aceptado; el borrado del temporal se hizo con rm -rf.
