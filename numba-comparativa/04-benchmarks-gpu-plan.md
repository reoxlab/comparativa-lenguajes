# Plan — Benchmarks fase GPU: JAX vs CuPy vs C++ cuBLAS/cuSOLVER, y CPU vs GPU

Diseño de Hydrogen Medium (gemini-4-hydrogen-medium, Skynet, cuenta
reox.labs, 2026-11-29), con verificación empírica propia del agente
(precisión TF32 en HAL, disponibilidad de APIs) hecha el mismo día en
Magi y HAL. Este documento es SOLO el plan: el código vive en
`codigo-gpu/` y la campaña completa NO se ha corrido todavía.

## Desviación respecto al encargo original

El encargo pedía diseñar con Neon High en Skynet como rixuko
(reoxforlife). Neon High, Neon Medium, Hydrogen Medium, Flash 3.8
Medium y GPT-OSS en esa cuenta están **agotados (429)**: la cuota
individual de Gemini se resetea en ~78 h, el **jue 3 dic 2026 ~01:30
CST** (sondeo mínimo 2026-11-29 19:29–19:31; el reseteo de Opus/Sonnet
5.5 sigue siendo ~mié 2 dic 18:00 CST, es otra cuota). Carbon High
también agotado hasta ~2 dic (ya sabido). El diseño se hizo con
**Hydrogen Medium en la cuenta reox.labs (Skynet como reox)**, modelo
permitido (regla: nunca Argon), y cada afirmación de precisión del
diseño se verificó empíricamente en ambas máquinas (ver §7). La
revisión Carbon del plegado GPU sigue esperando al regreso de Carbon.

## Por qué existe la fase GPU

La v2 cerró la comparación CPU (MKL vs OpenBLAS, Python 3.11 vs 3.14,
JIT y no-GIL). Quedaba fuera el acelerador: en estas mismas máquinas
hay una GPU discreta que para álgebra lineal densa puede ser 10–50x
más rápida en cómputo puro, pero con un costo de transferencia
host↔dispositivo que en matrices medianas puede comerse la ventaja.
Por debajo, JAX, CuPy y C++ usan las mismas librerías de NVIDIA
(cuBLAS/cuSOLVER): lo que se mide es **sobrecosto del envoltorio y
del lanzamiento, y transferencias**, no librerías distintas.

## Hardware y software (verificado 2026-11-29, nota `cuda-jax-instalacion.md`)

| | Magi | HAL |
|---|---|---|
| GPU | GTX 1070, Pascal, CC 6.1, 8 GB | RTX 3050 Laptop, Ampere, CC 8.6, 4 GB |
| Driver | 580.178.04 | 595.91.07 |
| CPU | i7-7700, 4C/8T, 30 GB RAM | i5-11260H, 6C/12T, 18 GB RAM |
| CUDA Toolkit | 12.9.2 (nvcc 12.9.86), `/usr/local/cuda-12.9` | mismo |
| Compilación `.cu` | `-ccbin g++-14 -arch=sm_61` | `-ccbin g++-14 -arch=sm_86` |
| (nota 2026-11-29: `gcc-14` vale para `.cu` en C puro como `verify_cublas.cu`; `bench_cublas.cu` usa `std::string` y el enlazado con `gcc-14` no resuelve `libstdc++` — hace falta `g++-14` como compilador host) | | |
| Entorno GPU | conda `jax-gpu`: Python 3.12.16, JAX 0.12.1, jaxlib 0.12.1, CuPy 14.2.0, numpy 2.5.5, scipy 1.18.1 | mismo |
| Ambientes CPU | A = `intel-python` (Python 3.11.11, numpy 2.3.2, MKL 2025.3.1); B = `stock-311` (Python 3.11.11, numpy 2.3.2, OpenBLAS) | mismos |

- **Cada máquina se reporta por separado, nunca se mezclan números
  entre máquinas.** HAL (4 GB VRAM) es el límite de tamaños.
- No reinstalar el toolkit sin reaplicar el parche glibc 2.41 en
  `crt/math_functions.h` (respaldo `.bak-glibc241`). No tocar
  `intel-python` ni `stock-311`.
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` en todos los procesos JAX
  (la preasignación del 75 % de XLA no cabe junto a CuPy en 4 GB).

## D1. Precisión: campaña principal `float32` + subcampaña de paridad `float64`

- **Campaña principal (`float32`):** las 4 cargas (`matmul`,
  `solve`, `eigh`, `svd`) en JAX, CuPy, C++ **y** en CPU A (MKL) y B
  (OpenBLAS) en `float32` con los mismos tamaños. Comparación válida
  a igual precisión.
- **Subcampaña de paridad (`float64`):** solo `matmul` y `solve`
  (6000 y 5000, tamaños v2), en JAX (proceso aislado con
  `JAX_ENABLE_X64=1`), CuPy, C++ (DGEMM/DGESV) y CPU A/B, comparados
  contra las referencias CPU `float64` de la v2. Cuantifica el costo
  arquitectónico de FP64 en GPUs de consumo.
- **Justificación:** en Pascal FP64 rinde ~1/32 de FP32 y en Ampere
  Laptop ~1/64; casi todas las cargas GPU reales usan FP32. Medir la
  campaña principal en FP64 mezclaría hardware con precisión y
  produciría números dominados por una limitación conocida del
  silicio, no por el envoltorio. `eigh`/`svd` quedan fuera de FP64
  (cuSOLVER `syevd`/`gesdd` en FP64 sobre GPUs de consumo es
  lentísimo y no aporta a la pregunta principal).
- **TF32 — obligatorio y verificado (2026-11-29):** en Ampere, JAX
  con su ajuste por defecto usa TF32 para matmul FP32 (error relativo
  medido en HAL, 1024×1024: **1.62e-05**, frente a 4.28e-07 con
  precisión completa). Por tanto, en JAX se fija siempre
  `jax.config.update('jax_default_matmul_precision', 'float32')`.
  CuPy 14.2.0 ya trae `CUBLAS_DEFAULT_MATH` (modo 0) por defecto en
  ambas máquinas (error relativo medido 2.2e-07 en HAL, 4.3e-07 en
  Magi) y aun así se fija explícitamente con `setMathMode` sobre el
  handle del dispositivo. En C++ se fija
  `cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH)`. Sin esto, HAL
  mediría TF32 (~1e-3 de precisión) contra FP32 IEEE de Magi y CPU.

## D2. Cargas y tamaños (iguales a v2 CPU: caben en 4 GB)

Fórmula por matriz M×N: MiB = M·N·b / 1024², b = 4 (FP32) u 8
(FP64). Presupuesto seguro en HAL: ~3400 MiB libres (4096 totales
menos ~650 MiB de contexto CUDA/cuBLAS/cuSOLVER y escritorio).

| Carga | Dimensiones | Rol | VRAM / matriz FP32 | VRAM total aprox. FP32 | VRAM / matriz FP64 | VRAM total aprox. FP64 |
|---|---|---|---|---|---|---|
| `matmul` | 6000×6000 | FP32 + FP64 | 137.3 MiB | ~412 MiB (A+B+C) | 274.7 MiB | ~824 MiB |
| `solve` | 5000×5000, A = rng + N·I, b vector n | FP32 + FP64 | 95.4 MiB | ~191 MiB (A + copia de trabajo in-place) | 190.7 MiB | ~382 MiB |
| `eigh` | 3000×3000 simétrica (X+Xᵀ)/2, jobz=V | FP32 (FP64 solo 2048 si hace falta) | 34.3 MiB | ~140 MiB (A + workspace syevd) | 68.7 MiB | ~280 MiB |
| `svd` | 3000×2000, full_matrices=False (gesvd jobz=S en C++; gesdd en NumPy/CuPy/JAX — ver caveat §D4) | FP32 | 22.9 MiB (A, U), 15.3 MiB (Vᵀ) | ~150 MiB (A+U+S+Vᵀ+workspace) | — | — (excluida) |

- Los tamaños v2 CPU sirven tal cual en GPU: el mayor (matmul FP64,
  824 MiB) es < 25 % del presupuesto seguro de HAL. Todas las cargas
  están en decenas a cientos de ms (o segundos) por repetición,
  órdenes de magnitud por encima del overhead de lanzamiento
  (~0.05–0.5 ms), así que el overhead se mide pero no domina.
- **Smoke (verificación, no campaña):** matmul 2000, solve 2000,
  eigh 1000, svd 1000×800 — los mismos tamaños smoke de la v2.
- **Fuera de alcance explícito:** FFT2 (cuFFT es otra librería y otro
  régimen; trabajo futuro). `sp_spsolve` y Rosenbrock no tienen
  equivalente GPU directo en este diseño.

## D3. Sincronización y medición (esquema de tiempos por repetición)

Tras **2 warmups fuera del cronómetro** (el 1.º compila XLA / carga
cubins; el 2.º saca la GPU del estado de reloj bajo P8 — en HAL el
verify 512×512 dio 35 ms en frío por este efecto) y con los datos ya
en RAM host, cada repetición r = 1…7 ejecuta, con barrera de
sincronización entre fases:

1. **`t_h2d`**: Host→Device (`jax.device_put` / `cp.asarray` /
   `cudaMemcpyH2D`) hasta completar en GPU. Reloj
   `time.perf_counter()` + sincronización.
2. **`t_compute_puro`**: solo el kernel/rutina sobre buffers ya
   residentes en VRAM. JAX: `perf_counter` + `.block_until_ready()`.
   CuPy: `cp.cuda.Event` (`record`/`synchronize`/`elapsed_time`).
   C++: `cudaEventRecord`/`cudaEventSynchronize`/`cudaEventElapsedTime`.
3. **`t_d2h`**: Device→Host del resultado (`np.asarray` /
   `cp.asnumpy` / `cudaMemcpyD2H`), con sincronización.
4. **`t_e2e` (derivado)**: `t_h2d + t_compute_puro + t_d2h` (suma de
   las tres fases sincronizadas; los huecos entre fases son
   despreciables frente a los tiempos medidos).
5. Fuera del reloj: checksum de la repetición, `gc.collect()`,
   liberación de buffers/pools temporales.

- **Exclusión de compilación XLA:** en JAX, el warmup usa los shapes
  y dtypes exactos de campaña y `.block_until_ready()` fuera del
  cronómetro; el tiempo de compilación se registra aparte como
  metadato, nunca sumado al kernel. En C++, la primera llamada a
  cuBLAS/cuSOLVER (carga de cubins) ocurre en el warmup.
- **CPU (pata comparativa):** `time.perf_counter()` solo sobre el
  kernel NumPy/SciPy, igual que la v2. No hay transferencia: se
  reporta `t_compute` y `t_e2e = t_compute` (se anota explícitamente
  que en CPU no hay H2D/D2H).

## D4. Verificación numérica y entrada unificada

- **Entrada idéntica en los 5 stacks:** los datos se generan **una
  sola vez** en host con `numpy.random.default_rng(12345)` en
  `float64` (la misma receta de la v2: `rng.random`, `A = rng + N·I`
  en solve, `A = 0.5·(X+Xᵀ)` en eigh) y se guardan como binarios
  crudos row-major en `codigo-gpu/datos/` (`.bin` FP64 + `.bin`
  FP32 por `astype(float32)`, con `manifest.json` de formas/dtypes).
  Python (JAX/CuPy/CPU) lee con `np.fromfile`; C++ lee con `fread`
  y traspone en host a column-major donde cuBLAS/cuSOLVER lo exige
  (solve, svd; matmul usa el truco de `OP_N` con operandos
  intercambiados; eigh es simétrica y no necesita trasponer). La
  generación y la trasposición quedan fuera de toda ventana
  cronometrada.
- **Checksums por carga** (calculados en host en FP64 sobre el
  resultado ya transferido, fuera del reloj): suma de elementos y
  norma de Frobenius en `matmul`; norma L2 de x y residual relativo
  ‖Ax−b‖₂/(‖A‖_F·‖x‖₂) en `solve`; norma L2 de autovalores y
  ortogonalidad ‖VᵀV−I‖_F/√N en `eigh`; norma L2 de valores
  singulares en `svd`. Referencia: CPU FP64 (ambiente A) sobre los
  mismos datos.
- **Tolerancias (error relativo vs referencia CPU FP64):**

| Carga | Métrica | FP32 (TF32 off) | FP64 |
|---|---|---|---|
| `matmul` | ‖C−C_ref‖_F/‖C_ref‖_F | 1e-4 | 1e-11 |
| `solve` | ‖x−x_ref‖₂/‖x_ref‖₂; residual | 1e-4; residual < 1e-5 | 1e-11; residual < 1e-12 |
| `eigh` | ‖λ−λ_ref‖₂/‖λ_ref‖₂; ortogonalidad | 1e-4; < 1e-4 | 1e-10; < 1e-10 |
| `svd` | ‖σ−σ_ref‖₂/‖σ_ref‖₂ | 1e-4 | 1e-10 |

- Un checksum fuera de tolerancia invalida esa variante/carga (no se
  promedia ni se publica); se investiga antes de seguir.
- **Caveat SVD en C++:** CUDA 12.9 no expone `cusolverDnSgesdd`
  en la API legacy (tampoco el `gesv` de una llamada: el solve C++
  usa `getrf`+`getrs`, lo mismo que LAPACK `dgesv` hace por
  dentro). El SVD C++ usa `gesvd` (QR, jobu/jobvt='S'), mientras
  NumPy, CuPy y JAX usan `gesdd` (divide y vencerás). Los valores
  singulares coinciden dentro de tolerancia, pero los tiempos de
  SVD entre C++ y el resto **no comparan el mismo algoritmo**:
  en la campaña, el contraste SVD válido es JAX vs CuPy (ambos
  `gesdd` vía cuSOLVER) y C++ se reporta aparte como `gesvd`.

## D5. Pata CPU vs GPU

- CPU A (MKL) y B (OpenBLAS) corren las 4 cargas en `float32` a los
  mismos tamaños GPU (6000, 5000, 3000, 3000×2000), con hilos fijados
  a núcleos físicos como en la v2 (4 Magi, 6 HAL). En `float64`
  (`matmul` 6000, `solve` 5000) se reutilizan las referencias CPU de
  la v2 (mismos tamaños, misma semilla, misma receta de datos) y se
  re-miden en la pata CPU solo para checksums consistentes.
- Por cada carga y máquina se publican **dos números GPU** frente a
  la mediana CPU: speedup de **cómputo puro** (sin transferencias) y
  speedup **extremo a extremo** (con H2D y D2H). La lectura que
  importa para decidir es el E2E: el cómputo puro es el techo
  teórico, el E2E es lo que paga el usuario.
- **Frase de advertencia exacta (va en el plan y en el artículo):**
  > "Esta comparativa evalúa plataformas heterogéneas completas (CPU
  > de 4/6 núcleos frente a GPU discreta Pascal/Ampere con distinto
  > ancho de banda, jerarquía de memoria y bus PCIe) bajo precisión
  > equivalente; no constituye una comparación aislada de librerías
  > ni deben compararse cifras absolutas entre Magi y HAL."

## D6. Repeticiones, orden, warmup, cooldown y metadatos

- **Repeticiones:** 7 por carga/variante/máquina en campaña (como
  v2); 2 en smoke. Estadística igual que v2: mediana primaria, IQR,
  mínimo; speedup como cociente de medianas con IC 95% por bootstrap;
  empate técnico si la diferencia es < 3 % o el IC incluye 1.0.
- **Orden:** 7 rondas rotativas entre variantes (JAX → CuPy → C++
  → CPU A → CPU B, rotando el orden inicial por ronda), cada
  variante en un **proceso separado** (aísla XLA, pools de CuPy y
  `jax_enable_x64`; evita que la preasignación de VRAM de una
  variante contamine a la siguiente).
- **Warmup:** 2 corridas por carga/variante fuera del reloj.
- **Cooldown:** 15 s en Magi; 45 s o hasta GPU < 55 °C en HAL entre
  cargas pesadas (el criterio CPU de la v2 se aplica aquí a la GPU).
  Se registra `temperature.gpu` y `clocks.sm`/`clocks.mem` antes y
  después de cada carga con `nvidia-smi`.
- **Metadatos por corrida (JSON):** máquina, timestamp UTC, gobernador
  CPU (`performance`), driver NVIDIA, CUDA Toolkit, versiones
  (Python, JAX, jaxlib, CuPy, NumPy, SciPy, MKL/OpenBLAS según
  ambiente), modelo GPU, VRAM pico, temperatura y relojes GPU
  pre/post, estado TF32 (`off`), semilla (12345), tiempo de warmup /
  compilación XLA, checksum y tolerancia aplicada.

## D7. Riesgos y mitigaciones

1. **FP64 a 1/32 (Magi) y 1/64 (HAL):** tiempos y calor disparados.
   Mitigación: campaña principal FP32; FP64 acotado a matmul/solve.
2. **Preasignación XLA (75 %) + fragmentación en 4 GB:** OOM al
   alternar JAX y CuPy. Mitigación:
   `XLA_PYTHON_CLIENT_PREALLOCATE=false`, procesos separados por
   variante, liberación de pools entre cargas.
3. **TF32 activo por defecto en Ampere (HAL) en JAX:** degrada la
   precisión FP32 y falsea la paridad con Pascal/CPU. Mitigación:
   fijar precisión FP32 explícita en JAX, `DEFAULT_MATH` en CuPy y
   C++ (ver §D1, verificado empíricamente).
4. **Relojes bajos al inicio (P8) y throttling térmico en HAL:**
   sesga las primeras repeticiones. Mitigación: 2 warmups, cooldown
   < 55 °C, registro de relojes SM pre/post.
5. **Workspace impredecible y lentitud de cuSOLVER (`syevd` /
   `gesdd`):** puede exceder VRAM o tiempos. Mitigación: consultar
   `bufferSize` dinámicamente en C++, mantener el pico < 1 GB en
   HAL, aplicar D8.

## D8. Alcance mínimo viable (orden de recorte ante fallos)

1. Eliminar `eigh` y `svd` en `float64` (ya están fuera por diseño;
   solo `matmul` y `solve` van en la subcampaña FP64).
2. Si `jax_enable_x64` falla o es inviable en HAL, limitar FP64 a
   CuPy y C++, manteniendo JAX solo en FP32.
3. Si `svd` o `eigh` en FP32 exceden VRAM o > 15 s/rep en HAL,
   reducir tamaños en **ambas máquinas** (`eigh` 3000 → 2048×2048,
   `svd` 3000×2000 → 2048×1536) para preservar comparabilidad.
4. Último recurso: si `svd` sigue siendo inviable en HAL,
   reportarlo solo en Magi (8 GB) o excluirlo, dejando `matmul`,
   `solve` y `eigh` como núcleo mínimo viable.

## Archivos (código en `codigo-gpu/`)

| Archivo | Contenido |
|---|---|
| `gen_datos.py` | Genera `datos/*.bin` (FP64 base + FP32) + `manifest.json`, semilla 12345 |
| `bench_gpu.py` | Runner JAX + CuPy (env `jax-gpu`): args carga/variante/dtype/reps/smoke; tiempos t_h2d/t_compute/t_d2h/t_e2e; checksums; JSON |
| `bench_cublas.cu` | Runner C++ cuBLAS/cuSOLVER (SGEMM/DGEMM, gesv, syevd, gesdd), eventos CUDA, mismos args y JSON |
| `bench_cpu_leg.py` | Pata CPU: NumPy/SciPy en env A o B, mismos datos y tamaños, FP32 (+FP64 referencia), JSON |
| `run_gpu.py` | Driver: procesos separados por variante, rondas rotativas, cooldown, `resultados/gpu/`; `--smoke` para verificación |
| `datos/` | Binarios de entrada compartidos (generados, ~1.3 GB; no se versionan en git si hay repo) |

## Hallazgo bloqueante: VRAM defectuosa en la GPU de HAL (2026-11-29)

**La GPU de HAL (RTX 3050 Laptop, 4 GB) tiene la VRAM defectuosa.
Ningún número GPU de HAL es fiable: ni los del smoke de esta fase
ni los de la verificación de instalación (JAX 18.7 ms / CuPy 31.1 ms
de `cuda-jax-instalacion.md` son tiempos plausibles de cómputos
corruptos). La campaña GPU corre solo en Magi; HAL aporta solo su
pata CPU (sus resultados CPU son correctos: checksums exactos).**

Evidencia (todo verificado el 2026-11-29, GPU en reposo, 47–50 °C,
sin errores Xid en dmesg, ECC N/A en GeForce):

- Round-trip H2D→D2H de un patrón `arange` int64, verificado en host:
  HAL 0.25 GiB → **14,632 errores**; 1.0 GiB → **51,140 errores**;
  Magi 0.25 y 1.0 GiB → **0 errores** (misma prueba, mismo código).
- Direcciones e valores deterministas entre corridas y procesos:
  índice 9393: esperado 9393, leído 85899355313; índice 9457:
  esperado 9457, leído 360777262321 (los 16 bits bajos están bien,
  los altos son basura: fallo de bits/región de VRAM, no de
  redondeo).
- Confirmación independiente en C++ CUDA puro (sin CuPy ni JAX):
  256 MiB → **5,945 y 5,962 errores** en dos procesos distintos,
  mismos índices y valores corruptos.
- Síntomas en el smoke de HAL, todos explicados por el fallo:
  CuPy matmul/solve con checksums **NaN** (2,048,976 de 4,000,000
  de elementos NaN en matmul FP32 2000²); C++ DGEMM con error
  relativo 1.36e-08 (debería ser ~1e-14) y solve FP64 con residual
  1.87e-08 (debería ser ~1e-16); JAX con `JaxRuntimeError:
  NOT_FOUND: All configs failed during profiling... REDZONE CHECK
  FAILED` (los bytes guarda del autotune de XLA aparecen
  modificados); CuPy SVD colgado > 9 min al 100 % de GPU (gesdd
  sin converger sobre datos corruptos); incluso el matmul JAX que
  "funcionó" sin `XLA_PYTHON_CLIENT_PREALLOCATE=false` dio
  checksum NaN. La correlación inicial con `preallocate=false`
  era espuria: con el fallo de VRAM, que un intento pase o falle
  depende de dónde caigan los buffers.
- Magi (GTX 1070) no muestra nada de esto: smoke 32/32 en verde.

Alcance ajustado (D8, recorte aplicado): **HAL GPU queda excluida
de la campaña** hasta que Francisco decida el diagnóstico /
reparación (prueba de VRAM dedicada, p. ej. cuda-memtest o
equivalente; la Dell G15 5511 es de 2021, revisar garantía). No hay
mitigación por software fiable para un benchmark (no se puede
mapear fuera la VRAM mala desde CUDA). Los JSON de smoke GPU de
HAL (`/home/rixuko/gpu-benchmarks/resultados/gpu/smoke/hal-9000-*`)
quedan como registro del fallo y **no deben publicarse** como
resultados. La pata CPU en HAL sigue siendo válida y se incluye
en la campaña.

## Estado

- Plan: escrito 2026-11-29 (este archivo). Diseño Hydrogen Medium +
  verificación empírica de precisión (JAX TF32 en HAL, CuPy
  DEFAULT_MATH, C++ por construir).
- Código: en `codigo-gpu/` (ver tabla). Smoke tests en ambas máquinas
  antes de la campaña.
- **Copia de trabajo en HAL:** HAL no tiene el baúl de Obsidian
  (`/home/reox/reoxlab/...` no existe ahí; la v2 en HAL corría desde
  `/home/rixuko/v2-campaign/`). La copia GPU vive en
  `/home/rixuko/gpu-benchmarks/codigo-gpu/`, sincronizada Magi→HAL
  por rsync vía NetBird (100.84.142.43), sin el binario `bench_cublas`
  (se recompila en HAL con `-arch=sm_86`). Sus resultados quedan en
  `/home/rixuko/gpu-benchmarks/resultados/gpu/`; el espejado al baúl
  de Magi NO se hace en esta fase.
- **Aviso del smoke en Magi (2026-11-29):** JAX `svd` FP32 dio
  error relativo 8.89e-05 frente a la referencia CPU FP64 (tolerancia
  1e-4): pasa, pero al límite. En campaña, vigilarlo: si a 3000×2000
  supera la tolerancia, investigar antes de publicar (posible
  algoritmo SVD distinto en XLA). CuPy (3.69e-07) y C++ gesvd
  (3.69e-07) no muestran ese efecto.
- Campaña completa: **NO corrida** (siguiente paso). Solo puede
  correr en Magi (GPU) + pata CPU en ambas máquinas: HAL GPU está
  excluida por VRAM defectuosa (ver sección anterior). Plegado en
  el artículo (Sección 5, `PENDIENTE DE PLEGAR`): **no tocado**
  en esta fase.
- Smoke Magi: 32/32 en verde, 0 fallos de checksum (ver informe de
  la fase). Smoke HAL: GPU inválida por el fallo de VRAM (6 fallos
  de checksum + 6 JAX fallidos + 1 CuPy SVD colgado); CPU de HAL
  correcta.

## Actualizacion — campana corrida 2026-11-29 ~20:03-20:14 CST (Neon)

- Magi (GPU completa + pata CPU): 32 JSON, 0 fallos de checksum.
  Driver nohup en /home/rixuko/gpu-campaign-magi.log.
- HAL (solo pata CPU, GPU excluida por VRAM): 14 JSON, 0 fallos.
- Total 46 JSON en resultados/gpu/campaign/ (+ analisis_gpu.json,
  resumen_gpu.md, codigo analisis_gpu.py). Copia de los 46 JSON en
  Proyectos/comparativa-lenguajes/resultados/ (mismos nombres).
- VRAM de HAL re-verificada tras la campana (round-trip CuPy):
  14,784 errores / 0.25 GiB y 54,553 / 1.0 GiB, mismos indices
  (9393, 9457) que en el hallazgo original; Magi 0 errores.
  La comparacion GTX 1070 vs RTX 3050 sigue bloqueada.
- Termica: GPU Magi max 61 C. Sin dato termico de CPU en HAL
  (la pata CPU no registra telemetria).
- JAX svd FP32 en campana: error relativo 2.77e-07 (el aviso del
  smoke, 8.89e-05, no se reprodujo).
- Pendiente: graficas (Carbon), verificacion (Hydrogen), plegado
  en el articulo (Seccion 5, PENDIENTE DE PLEGAR, no tocado).
