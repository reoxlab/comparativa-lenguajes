# Instalación CUDA + JAX/CuPy para benchmarks GPU (2026-11-29)

Objetivo: dejar listas Magi y HAL para los benchmarks de GPU (álgebra lineal
CUDA: Python con CuPy/JAX contra C++ con cuBLAS/cuSOLVER). Todo verificado
en ambas máquinas el 2026-11-29. El benchmark en sí lo hace otro agente
después, con lo instalado aquí.

## Decisión de versión: CUDA 12.9 (NO 13.x)

- Magi tiene GTX 1070 = Pascal, compute capability 6.1.
- **CUDA 13.0 eliminó la compilación offline y el soporte de librerías para
  Maxwell/Pascal/Volta (CC < 7.5)** — verificado en las notas de NVIDIA.
  La guía oficial de NVIDIA dice: para GPUs pre-7.5, quedarse en driver
  rama 580 + **CUDA Toolkit 12.9**.
- Por eso se instaló CUDA **12.9.2-1** (nvcc 12.9.86) en AMBAS máquinas,
  misma versión en las dos para que la comparativa sea limpia.
- El repo oficial de NVIDIA para ubuntu2604 solo ofrece 13.x (13.3/13.4/13.5),
  sin 12.9. El apt de Ubuntu 26.04 trae `nvidia-cuda-toolkit` 12.4.131
  (viejo, no se usó).

## Método de instalación del toolkit (igual en Magi y HAL)

Repo de NVIDIA para **ubuntu2404** (el de ubuntu2604 no tiene 12.9):

```bash
cd /tmp
curl -sL -o cuda-keyring_1.1-1_all.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-9
```

- Dry-run verificado antes en ambas: 61 paquetes nuevos en Magi, 66 en HAL,
  **0 a eliminar, 0 paquetes de driver** — los drivers que funcionan NO se
  tocaron (ver abajo).
- Instalado en `/usr/local/cuda-12.9` (nvcc, cuBLAS, cuSOLVER, cuSPARSE,
  cuFFT, cuRAND, NCCL, nsight...).
- `/etc/profile.d/cuda.sh` creado en ambas máquinas:
  `PATH=/usr/local/cuda-12.9/bin:$PATH` y
  `LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:$LD_LIBRARY_PATH`.

### Caminos que NO funcionaron (registrado para no repetir)

1. **Runfile CUDA 12.9.1** (`cuda_12.9.1_575.57.08_linux.run`, 5.5 GB):
   el instalador no arranca en Ubuntu 26.04 —
   `./cuda-installer: error while loading shared libraries: libxml2.so.2:
   cannot open shared object file`. Ubuntu 26.04 ya no trae libxml2.so.2.
2. **rsync del runfile Magi→HAL**: `/tmp` en HAL es tmpfs de 9.4 GB con
   quota (`Disk quota exceeded`); el archivo de 5.5 GB no cabe.
   La descarga directa en HAL se canceló; ya no hace falta (se usó apt).

## Parche glibc 2.41 (OBLIGATORIO para compilar con nvcc 12.9)

Ubuntu 26.04 trae glibc 2.41, que declara `rsqrt/rsqrtf/sinpi/sinpif/
cospi/cospif` con `noexcept(true)`; los headers de CUDA 12.9 los declaran
sin especificación de excepción → **ningún .cu compila** (6 errores
`exception specification is incompatible`).

Parche aplicado en AMBAS máquinas a
`/usr/local/cuda-12.9/targets/x86_64-linux/include/crt/math_functions.h`
(con respaldo `math_functions.h.bak-glibc241` en el mismo directorio):
añadir `noexcept` a esas 6 declaraciones (líneas 597, 621, 2556, 2579,
2601, 2623). Sin este parche, `nvcc` falla siempre en Ubuntu 26.04 con
CUDA 12.9. Si se reinstala el toolkit, hay que reaplicarlo.

## Compilador host: gcc-14 (NO gcc 15)

- nvcc 12.9 no acepta gcc 15 (el de Ubuntu 26.04) como compilador host.
- Instalados `gcc-14` y `g++-14` **14.3.0-14ubuntu1** en ambas máquinas.
- **Compilar siempre con `-ccbin gcc-14`**, p. ej.:
  `nvcc -ccbin gcc-14 -arch=sm_61 -O2 -lcublas -o prog prog.cu`
  (`sm_61` en Magi, `sm_86` en HAL).

## Entorno conda `jax-gpu` (NO se tocó `intel-python`)

- Creado en ambas máquinas: `conda create -n jax-gpu python=3.12
  --override-channels -c conda-forge --strict-channel-priority`
  (el ToS de Anaconda sigue sin aceptarse; se trabaja con
  `--override-channels` como siempre).
- Ubicación: `/home/rixuko/.conda/envs/jax-gpu`, **5.8 GB** en ambas.
- Python **3.12.16** en ambas.

### pip: PyPI oficial es lentísimo desde estas máquinas

- `files.pythonhosted.org` descarga a **~45 KB/s** desde Magi/HAL
  (medido con curl: 2.7 MB en 60 s). Con eso, los ~2 GB de ruedas de
  JAX/CuPy tardarían 12+ horas; el pip se quedaba atorado horas sin
  avanzar (dos intentos fallidos en ambas máquinas).
- Solución: espejo **TUNA** (https://pypi.tuna.tsinghua.edu.cn/simple),
  medido a 6–16 MB/s. Comando exacto usado en ambas máquinas:

```bash
conda run -n jax-gpu python -u -m pip install --no-cache-dir \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn "jax[cuda12]" cupy-cuda12x
```

- En HAL hizo falta además `TMPDIR=/home/rixuko/pip-tmp`: `/tmp` en HAL
  es tmpfs de 9.4 GB y el pip murió DOS veces a ~179 MB del wheel de
  NCCL (336.5 MB) por falta de espacio temporal (había 2.1 GB de restos
  en `/tmp/pip-unpack-*`, ya limpiados). Con TMPDIR en disco instaló
  bien. (En Magi no hizo falta: su /tmp es tmpfs de 16 GB.)
- OJO: no lanzar dos `pip install` a la vez en el mismo entorno —
  se pisan. Y `pgrep -f "pip install"` da falsos positivos porque el
  propio comando ssh contiene el texto; verificar con `ps aux | grep
  "[p]ip install"`.

### Versiones pip instaladas (idénticas en ambas máquinas)

| Paquete | Versión |
|---|---|
| jax | 0.12.1 |
| jaxlib | 0.12.1 |
| jax-cuda12-pjrt / jax-cuda12-plugin | 0.12.1 |
| cupy-cuda12x | 14.2.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| ml_dtypes | 0.7.0 |
| nvidia-cublas-cu12 | 12.9.3.13 |
| nvidia-cusolver-cu12 | 11.7.5.82 |
| nvidia-cudnn-cu12 | 9.28.1.4 |
| nvidia-nccl-cu12 | 2.32.6 |
| nvidia-cuda-runtime/nvrtc/nvcc-cu12 | 12.9.79 / 12.9.86 |

## Drivers: INTACTOS (verificado)

| Máquina | GPU | Driver | VRAM |
|---|---|---|---|
| Magi | GTX 1070 (Pascal, CC 6.1) | 580.178.04 | 8 GB |
| HAL | RTX 3050 Laptop (Ampere, CC 8.6) | 595.91.07 | 4 GB |

## Verificación (todo OK en ambas máquinas)

Scripts en `codigo-gpu/` de esta misma carpeta
(`verify_cublas.cu`, `verify_gpu.py`).

### Magi (GTX 1070)

- `nvcc --version`: Cuda compilation tools, release **12.9, V12.9.86**.
- cuBLAS SGEMM 512×512 (`verify_cublas.cu`, `-arch=sm_61`):
  **1.555 ms, error máximo vs CPU 8.106e-06 → CUBLAS OK**.
  (Aviso de nvcc: la compilación offline para CC < 7.5 se eliminará en
  una versión futura; es solo un aviso.)
- `jax.devices()` → `[CudaDevice(id=0)]`, JAX **0.12.1**.
- JAX matmul 4096×4096 float32: **33.3 ms** (promedio de 5).
- CuPy **14.2.0**, `getDeviceCount()` = 1 (GTX 1070).
- CuPy matmul 4096×4096 float32: **27.0 ms** (promedio de 5).

### HAL (RTX 3050 Laptop)

- `nvcc --version`: Cuda compilation tools, release **12.9, V12.9.86**.
- cuBLAS SGEMM 512×512 (`-arch=sm_86`):
  **35.524 ms, error máximo vs CPU 3.839e-05 → CUBLAS OK**.
  (35 ms es alto para 512³; la GPU estaba en relojes bajos al arrancar.
  Es una prueba de corrección, no un benchmark.)
- `jax.devices()` → `[CudaDevice(id=0)]`, JAX **0.12.1**.
- JAX matmul 4096×4096 float32: **18.7 ms** (promedio de 5).
- CuPy **14.2.0**, `getDeviceCount()` = 1 (RTX 3050 Laptop GPU).
- CuPy matmul 4096×4096 float32: **31.1 ms** (promedio de 5).

## Pendiente / notas para el benchmark GPU

- Nada bloqueante: toolkit, JAX y CuPy verificados en ambas máquinas.
- HAL tenía corriendo en paralelo la campaña de benchmarks v2
  (`run_v2.py`, workers de `benchmark_numba_v2.py`) durante la
  instalación; no se interfirió con ella (no se mató ningún proceso
  del benchmark; solo se mataron pips duplicados/atorados de JAX).
- HAL tiene 4 GB de VRAM: limita el tamaño de las matrices en los
  benchmarks (4096×4096 float32 = 64 MB por matriz, cabe sin problema;
  matrices mucho mayores, no).
- Limpieza hecha: runfile de 5.5 GB borrado de Magi, `pip-tmp` (2.7 GB)
  borrado de HAL, restos de `/tmp/pip-*` en HAL borrados.
- `intel-python` NO se tocó (prohibido instalar extras ahí).
