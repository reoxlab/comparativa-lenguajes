#!/usr/bin/env python3
"""Suite de benchmarks v2: Intel Python vs conda-forge (3.11) vs ultimo stack (3.14 / 3.14t).

Implementa las 18 cargas del plan 03-benchmarks-v2-plan.md en 3 grupos:
  Grupo 1 — Python puro (stdlib math + random.Random(12345)):
    1. py_nbody                 5 cuerpos, 1_000_000 pasos Euler-Cromer (smoke: 20_000)
    2. py_mandelbrot            600x450, maxiter 200 (smoke: 150x112, maxiter 50)
    3. py_spectral_norm         N=600, 10 iter metodo de potencias (smoke: N=150, 3 iter)
    4. py_raytrace_oo           16 esferas, 200x150, 1 rayo/px, prof. 3, sin __slots__ (smoke: 100x75, prof. 2)

  Grupo 2 — Numba @njit (LLVM; kernels v1 reutilizados, excluido en env D nogil-314t):
    5. nb_raycast               kernel raycast_kernel v1 (prange, fastmath=True), 25_200_000 rayos (smoke: 252_000)
    6. nb_trascendentes_strict  kernel trans_nofast v1 (prange, fastmath=False), 30M float64 (smoke: 3M)
    7. nb_trascendentes_fast    kernel trans_fast v1 (prange, fastmath=True), 30M float64 (smoke: 3M) + auditoria SVML
    8. nb_stencil2d             kernel stencil v1 (prange, fastmath=True), 4000x4000, 50 iter (smoke: 1000x1000, 5 iter)
    9. nb_mandelbrot            kernel mandelbrot v1 (prange, fastmath=True), 4000x3000, maxiter 200 (smoke: 1000x750, 50)

  Grupo 3 — NumPy / SciPy (np.random.default_rng(12345)):
   10. np_ufuncs_trascendentes  30M float64 (misma entrada que 6-7), sin+cos+exp+sqrt (smoke: 3M)
   11. np_matmul                6000x6000 float64, flops=2*N^3 (smoke: 2000x2000)
   12. np_solve                 5000x5000 bien condicionada A=rng+N*I (smoke: 2000x2000)
   13. np_eigh                  3000x3000 simetrica (X+X.T)/2 (smoke: 1000x1000)
   14. np_svd                   3000x2000 full_matrices=False (smoke: 1000x800)
   15. np_fft2                  np.fft.fft2 4096x4096 float64 real (smoke: 1024x1024)
   16. sp_fft2_mt               scipy.fft.fft2 4096x4096 float64, workers=nucleos fisicos (smoke: 1024x1024)
   17. sp_spsolve_poisson       Laplaciano 5 puntos 400x400 CSC spsolve (smoke: 100x100)
   18. sp_rosenbrock_lbfgsb     Rosenbrock n=300 L-BFGS-B x0=full(0.5) (smoke: n=100)

Metodologia:
  - Semilla 12345 reinicializada dentro de cada benchmark (generacion fuera del reloj).
  - 1 warmup fuera del cronometro:
      * Numba: compilacion medida en llamada minima contigua (jit_compile_s) + 1 warmup completo.
      * NumPy/SciPy: 1 warmup completo para inicializar pools de hilos y paginas.
      * Python puro: 1 warmup breve para el especializador PEP 659 / JIT 3.14.
  - Cronometro time.perf_counter() SOLO sobre el kernel.
  - gc.collect() entre repeticiones, fuera del reloj; GC habilitado durante la medicion.
  - Si numba no esta disponible (env D), Grupo 2 registra status="skipped" y exit 0.

================================================================================
ESQUEMA JSON v2 (compatibilidad ampliada sobre esquema v1)
================================================================================
{
  "meta": {
    "schema_version": 2,
    "machine": "magi" | "hal" | "<hostname>",
    "hostname": "<platform.node()>",
    "env_label": "A" | "B" | "C" | "D" | null,
    "env_name": "intel-python" | "stock-311" | "latest-314" | "nogil-314t" | "<CONDA_DEFAULT_ENV>",
    "jit": "off" | "on",
    "threads_mode": "physical" | "ootb" | "custom",
    "threads_physical": 4 | 6,
    "round": 1..7 | "all" | null,
    "position": 1..4 | null,
    "timestamp_utc": "2026-11-29T20:00:00+00:00",
    "seed": 12345,
    "smoke": false,
    "reps": 7,
    "cpu": "<modelo CPU>",
    "nproc": 8,
    "ram_gb": 32.5,
    "os": "<platform.platform()>",
    "python": "3.11.11",
    "sys_version": "<sys.version completo>",
    "sys_executable": "<sys.executable>",
    "sysconfig": {
      "CC": "...",
      "CFLAGS": "...",
      "Py_GIL_DISABLED": 0 | 1 | null,
      "gil_enabled": true | false
    },
    "numpy": "2.3.2" | "missing",
    "scipy": "1.16.3" | "missing",
    "numba": "0.68.1" | "missing",
    "llvmlite": "0.50.0" | "missing",
    "numpy_show_config": "<texto completo>",
    "scipy_show_config": "<texto completo>",
    "numba_info": {
      "available": true | false,
      "threading_layer_config": "default",
      "threading_layer_active": "tbb" | "omp" | "workqueue" | null,
      "num_threads": 4 | null,
      "disable_intel_svml": false | true | null,
      "libsvml_in_env": true | false,
      "libsvml_paths": ["..."]
    },
    "env_vars": {
      "OMP_NUM_THREADS": "...",
      "MKL_NUM_THREADS": "...",
      "OPENBLAS_NUM_THREADS": "...",
      "NUMBA_NUM_THREADS": "...",
      "NUMBA_THREADING_LAYER": null,
      "MKL_DYNAMIC": null,
      "OMP_PROC_BIND": null,
      "PYTHON_JIT": "0",
      "NUMBA_CACHE": "0"
    },
    "python_jit": {
      "available": true | false | "n/a",
      "enabled": true | false | "n/a"
    },
    "hardware": {
      "uname": "...",
      "lscpu": {...},
      "governors": ["powersave"],
      "turbo_boost": "on" | "off" | "unknown",
      "loadavg": [0.1, 0.2, 0.3]
    },
    "libs_cargadas": ["/path/to/libmkl...so", "..."],
    "svml_audit": { ... }          // poblado si corrio nb_trascendentes_fast
  },
  "results": {
    "<bench_name>": {
      "group": 1 | 2 | 3,
      "heavy_mt": true | false,
      "status": "ok" | "skipped" | "failed",
      "reason": null | "<motivo si skipped>",
      "error": null | "<mensaje exacto si failed>",
      "reps": [1.2345, ...],
      "median": 1.2345,
      "mean": 1.2350,
      "stdev": 0.0012,
      "min": 1.2330,
      "max": 1.2370,
      "q1": 1.2338,
      "q3": 1.2360,
      "iqr": 0.0022,
      "cv": 0.0010,
      "unit": "s",
      "size": "<descripcion del tamano>",
      "checksum": 123.456,
      "checksum_kind": "sum_float64" | "l2_norm" | "int_sum_iters" | ...,
      "temp_c_before": 42.0 | [42.0, ...] | null,
      "temp_c_after": 54.0 | [54.0, ...] | null,
      "freq_mhz_before": {"mean": 3900.0, "max": 4200.0} | [...] | null,
      "freq_mhz_after": {"mean": 3800.0, "max": 4100.0} | [...] | null,
      "jit_compile_s": 0.4123 | null,
      "warmup_s": 0.5123 | null,
      "extra": { ... }             // flops, rays, pixels, workers, svml_audit, opt_*, etc.
    }
  }
}
================================================================================

Uso aislado:
  python benchmark_numba_v2.py --list-benches
  python benchmark_numba_v2.py --bench np_matmul --reps 3 [--smoke] [--out out.json]
"""

import argparse
import contextlib
import datetime
import gc
import glob
import io
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import sysconfig
import time
import traceback

SEED = 12345
SCHEMA_VERSION = 2

# ------------------------------------------------------------------ registro --
BENCH_SPECS = [
    # Grupo 1 — Python puro
    {
        "name": "py_nbody",
        "group": 1,
        "heavy_mt": False,
        "campaign_size": "5 cuerpos, 1_000_000 pasos Euler-Cromer",
        "smoke_size": "5 cuerpos, 20_000 pasos Euler-Cromer",
        "desc": "N-body 5 cuerpos Euler-Cromer en Python puro",
    },
    {
        "name": "py_mandelbrot",
        "group": 1,
        "heavy_mt": False,
        "campaign_size": "600x450, maxiter 200",
        "smoke_size": "150x112, maxiter 50",
        "desc": "Mandelbrot escalar con escape temprano en Python puro",
    },
    {
        "name": "py_spectral_norm",
        "group": 1,
        "heavy_mt": False,
        "campaign_size": "N=600, 10 iteraciones metodo de potencias",
        "smoke_size": "N=150, 3 iteraciones metodo de potencias",
        "desc": "Norma espectral O(N^2) con llamadas Python-a-Python",
    },
    {
        "name": "py_raytrace_oo",
        "group": 1,
        "heavy_mt": False,
        "campaign_size": "16 esferas, 200x150, 1 rayo/px, prof. 3, sin __slots__",
        "smoke_size": "16 esferas, 100x75, 1 rayo/px, prof. 2, sin __slots__",
        "desc": "Raytracer OO sin __slots__ (instanciacion, __dict__, GC)",
    },
    # Grupo 2 — Numba @njit
    {
        "name": "nb_raycast",
        "group": 2,
        "heavy_mt": True,
        "campaign_size": "30 gen x 200 coches x 600 pasos x 7 rayos = 25200000 rayos, 64 segmentos",
        "smoke_size": "3 gen x 12000 poses x 7 rayos = 252000 rayos, 64 segmentos",
        "desc": "Raycast 2D v1 (prange, fastmath=True)",
    },
    {
        "name": "nb_trascendentes_strict",
        "group": 2,
        "heavy_mt": True,
        "campaign_size": "30000000 elementos, sin+cos+exp+sqrt, fastmath=False",
        "smoke_size": "3000000 elementos, sin+cos+exp+sqrt, fastmath=False",
        "desc": "Trascendentes Numba v1 strict (prange, fastmath=False)",
    },
    {
        "name": "nb_trascendentes_fast",
        "group": 2,
        "heavy_mt": True,
        "campaign_size": "30000000 elementos, sin+cos+exp+sqrt, fastmath=True",
        "smoke_size": "3000000 elementos, sin+cos+exp+sqrt, fastmath=True",
        "desc": "Trascendentes Numba v1 fastmath (prange, fastmath=True) + auditoria SVML",
    },
    {
        "name": "nb_stencil2d",
        "group": 2,
        "heavy_mt": True,
        "campaign_size": "malla 4000x4000 float64, 50 iteraciones",
        "smoke_size": "malla 1000x1000 float64, 5 iteraciones",
        "desc": "Stencil 5 puntos 2D v1 (prange, fastmath=True, 50 iter)",
    },
    {
        "name": "nb_mandelbrot",
        "group": 2,
        "heavy_mt": True,
        "campaign_size": "4000x3000, maxiter 200",
        "smoke_size": "1000x750, maxiter 50",
        "desc": "Mandelbrot Numba v1 (prange, fastmath=True)",
    },
    # Grupo 3 — NumPy / SciPy
    {
        "name": "np_ufuncs_trascendentes",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "30000000 float64, ufuncs sin+cos+exp+sqrt",
        "smoke_size": "3000000 float64, ufuncs sin+cos+exp+sqrt",
        "desc": "Trascendentes ufuncs NumPy (mkl_umath/VML vs SIMD)",
    },
    {
        "name": "np_matmul",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "6000x6000 float64",
        "smoke_size": "2000x2000 float64",
        "desc": "Multiplicacion matricial DGEMM float64",
    },
    {
        "name": "np_solve",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "5000x5000 float64 bien condicionada",
        "smoke_size": "2000x2000 float64 bien condicionada",
        "desc": "Sistema lineal denso np.linalg.solve (A = rng + N*I)",
    },
    {
        "name": "np_eigh",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "3000x3000 simetrica real eigh",
        "smoke_size": "1000x1000 simetrica real eigh",
        "desc": "Diagonalizacion simetrica np.linalg.eigh",
    },
    {
        "name": "np_svd",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "3000x2000 svd full_matrices=False",
        "smoke_size": "1000x800 svd full_matrices=False",
        "desc": "SVD densa np.linalg.svd full_matrices=False",
    },
    {
        "name": "np_fft2",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "fft2 4096x4096 float64",
        "smoke_size": "fft2 1024x1024 float64",
        "desc": "FFT 2D np.fft.fft2 (mkl_fft vs pocketfft)",
    },
    {
        "name": "sp_fft2_mt",
        "group": 3,
        "heavy_mt": True,
        "campaign_size": "scipy.fft.fft2 4096x4096 float64 multihilo",
        "smoke_size": "scipy.fft.fft2 1024x1024 float64 multihilo",
        "desc": "FFT 2D scipy.fft.fft2 con workers=nucleos fisicos",
    },
    {
        "name": "sp_spsolve_poisson",
        "group": 3,
        "heavy_mt": False,
        "campaign_size": "Poisson 400x400 = 160000 incognitas, CSC spsolve",
        "smoke_size": "Poisson 100x100 = 10000 incognitas, CSC spsolve",
        "desc": "Laplaciano 5 puntos 2D CSC con scipy.sparse.linalg.spsolve",
    },
    {
        "name": "sp_rosenbrock_lbfgsb",
        "group": 3,
        "heavy_mt": False,
        "campaign_size": "Rosenbrock n=300, L-BFGS-B",
        "smoke_size": "Rosenbrock n=100, L-BFGS-B",
        "desc": "Optimizacion Rosenbrock L-BFGS-B (scipy.optimize.minimize)",
    },
]

BENCH_BY_NAME = {b["name"]: b for b in BENCH_SPECS}
BENCH_ORDER = [b["name"] for b in BENCH_SPECS]


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------- telemetria / stats --
def read_cpu_temp():
    """Lee temperatura del paquete CPU en °C desde sysfs hwmon coretemp.

    Busca dinamicamente el hwmon con name == 'coretemp' y temp1_label == 'Package id 0'
    (con respaldo en cualquier temp*_label == 'Package id 0' dentro de coretemp).
    Devuelve (temp_c_float | None, error_str | None).
    """
    hwmon_dirs = sorted(glob.glob("/sys/class/hwmon/hwmon*"))
    if not hwmon_dirs:
        return None, "no /sys/class/hwmon/hwmon* entries found"
    coretemp_dirs = []
    for hdir in hwmon_dirs:
        name_path = os.path.join(hdir, "name")
        try:
            with open(name_path, "r", encoding="utf-8") as fh:
                if fh.read().strip() == "coretemp":
                    coretemp_dirs.append(hdir)
        except OSError:
            continue
    if not coretemp_dirs:
        return None, "coretemp hwmon not found"

    for hdir in coretemp_dirs:
        # Prioridad a temp1_label / temp1_input (Package id 0 verificado en Magi y HAL)
        candidates = [(os.path.join(hdir, "temp1_label"), os.path.join(hdir, "temp1_input"))]
        for lbl_path in sorted(glob.glob(os.path.join(hdir, "temp*_label"))):
            inp_path = lbl_path[:-6] + "_input"
            if (lbl_path, inp_path) not in candidates:
                candidates.append((lbl_path, inp_path))
        for lbl_path, inp_path in candidates:
            try:
                with open(lbl_path, "r", encoding="utf-8") as fh:
                    label = fh.read().strip()
                if label == "Package id 0":
                    with open(inp_path, "r", encoding="utf-8") as fh:
                        mdeg = int(fh.read().strip())
                    return round(mdeg / 1000.0, 2), None
            except (OSError, ValueError):
                continue
    return None, "coretemp found, but Package id 0 temp*_input unreadable"


def read_cpu_freq_mhz():
    """Lee frecuencia actual de todos los CPUs desde scaling_cur_freq (kHz -> MHz).

    Devuelve ({'mean': float, 'max': float} | None, error_str | None).
    """
    paths = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))
    if not paths:
        return None, "no cpufreq scaling_cur_freq files found"
    vals_mhz = []
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as fh:
                khz = int(fh.read().strip())
            vals_mhz.append(khz / 1000.0)
        except (OSError, ValueError):
            continue
    if not vals_mhz:
        return None, "could not read any scaling_cur_freq values"
    return {
        "mean": round(sum(vals_mhz) / len(vals_mhz), 1),
        "max": round(max(vals_mhz), 1),
    }, None


def read_governors():
    paths = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_governor"))
    govs = set()
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as fh:
                govs.add(fh.read().strip())
        except OSError:
            continue
    return sorted(govs) if govs else None


def read_turbo_boost():
    p_intel = "/sys/devices/system/cpu/intel_pstate/no_turbo"
    if os.path.exists(p_intel):
        try:
            val = open(p_intel, "r", encoding="utf-8").read().strip()
            return "off" if val == "1" else "on"
        except OSError:
            pass
    p_boost = "/sys/devices/system/cpu/cpufreq/boost"
    if os.path.exists(p_boost):
        try:
            val = open(p_boost, "r", encoding="utf-8").read().strip()
            return "on" if val == "1" else "off"
        except OSError:
            pass
    return "unknown"


def detect_physical_cores():
    """Detecta nucleos fisicos (sin hiperhilo) usando lscpu o /proc/cpuinfo."""
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        cores_per_socket = None
        sockets = 1
        for line in out.splitlines():
            if line.startswith("Core(s) per socket:"):
                cores_per_socket = int(line.split(":", 1)[1].strip())
            elif line.startswith("Socket(s):"):
                sockets = int(line.split(":", 1)[1].strip())
        if cores_per_socket:
            return cores_per_socket * sockets
    except Exception:
        pass
    try:
        pairs = set()
        phys_id = None
        core_id = None
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys_id = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[1].strip()
                elif not line.strip():
                    if phys_id is not None and core_id is not None:
                        pairs.add((phys_id, core_id))
                    phys_id = core_id = None
        if pairs:
            return len(pairs)
    except OSError:
        pass
    return os.cpu_count() or 1


def read_lscpu_summary():
    keys = {
        "Architecture",
        "Model name",
        "CPU(s)",
        "Thread(s) per core",
        "Core(s) per socket",
        "Socket(s)",
        "CPU max MHz",
        "CPU min MHz",
        "L1d cache",
        "L1i cache",
        "L2 cache",
        "L3 cache",
    }
    summary = {}
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip()
            if k in keys:
                summary[k] = v
            elif k == "Flags":
                flags = set(v.split())
                interesting = [
                    f for f in ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512dq", "avx512vl")
                    if f in flags
                ]
                summary["simd_flags"] = interesting
    except Exception as exc:
        summary["error"] = str(exc)
    return summary


def read_cpu_model():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            txt = fh.read()
        if "model name" in txt:
            return txt.split("model name", 1)[1].split(":", 1)[1].split("\n", 1)[0].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def read_loaded_libs():
    patterns = ("tbb", "iomp", "gomp", "svml", "mkl", "openblas", "libblas")
    libs = set()
    try:
        with open("/proc/self/maps", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 6:
                    continue
                path = parts[-1]
                if ".so" in path:
                    low = path.lower()
                    if any(p in low for p in patterns):
                        libs.add(path)
    except OSError:
        pass
    return sorted(libs)


def percentile_linear(sorted_vals, p):
    """Percentil con interpolacion lineal (Type 7, igual a numpy.percentile)."""
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return sorted_vals[0]
    idx = (n - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def summarize_times(times):
    if not times:
        return {
            "reps": [],
            "median": None,
            "mean": None,
            "stdev": None,
            "min": None,
            "max": None,
            "q1": None,
            "q3": None,
            "iqr": None,
            "cv": None,
            "unit": "s",
        }
    st = sorted(times)
    med = statistics.median(st)
    mean_v = statistics.mean(st)
    sd = statistics.stdev(st) if len(st) > 1 else 0.0
    q1 = percentile_linear(st, 25.0)
    q3 = percentile_linear(st, 75.0)
    iqr = q3 - q1
    cv = (sd / mean_v) if (mean_v > 0.0 and len(st) > 1) else 0.0
    return {
        "reps": [round(t, 6) for t in times],
        "median": round(med, 6),
        "mean": round(mean_v, 6),
        "stdev": round(sd, 6),
        "min": round(st[0], 6),
        "max": round(st[-1], 6),
        "q1": round(q1, 6),
        "q3": round(q3, 6),
        "iqr": round(iqr, 6),
        "cv": round(cv, 6),
        "unit": "s",
    }


def capture_show_config(mod):
    if mod is None or not hasattr(mod, "show_config"):
        return "missing"
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mod.show_config()
        out = buf.getvalue()
        if out.strip():
            return out.strip()
        # Algunos builds devuelven str con mode="dicts" o return value
        res = mod.show_config(mode="dicts")
        return json.dumps(res, indent=2, default=str)
    except Exception as exc:
        return f"error: {type(exc).__name__}: {exc}"


def find_libsvml_in_env():
    lib_dir = os.path.join(sys.prefix, "lib")
    paths = sorted(glob.glob(os.path.join(lib_dir, "libsvml.so*")))
    return bool(paths), paths


def collect_meta(args, workers, svml_audit=None):
    """Recopila todos los metadatos obligatorios del proceso (llamar al final)."""
    # Importar librerias de forma segura para reportar versiones y show_config
    np_mod = None
    sp_mod = None
    nb_mod = None
    llvmlite_ver = "missing"
    try:
        import numpy as np_mod  # noqa: F401
    except ImportError:
        np_mod = None
    try:
        import scipy as sp_mod  # noqa: F401
    except ImportError:
        sp_mod = None
    try:
        import numba as nb_mod  # noqa: F401
    except ImportError:
        nb_mod = None
    try:
        import llvmlite
        llvmlite_ver = getattr(llvmlite, "__version__", "unknown")
    except ImportError:
        llvmlite_ver = "missing"

    # Estado JIT CPython 3.14
    if hasattr(sys, "_jit"):
        try:
            jit_avail = bool(sys._jit.is_available())
            jit_enab = bool(sys._jit.is_enabled())
        except Exception as exc:
            jit_avail = f"error: {exc}"
            jit_enab = f"error: {exc}"
    else:
        jit_avail = "n/a"
        jit_enab = "n/a"

    # Estado GIL
    if hasattr(sys, "_is_gil_enabled"):
        try:
            gil_enabled = bool(sys._is_gil_enabled())
        except Exception:
            gil_enabled = True
    else:
        gil_enabled = True

    # Estado Numba
    libsvml_present, libsvml_paths = find_libsvml_in_env()
    if nb_mod is not None:
        try:
            active_layer = nb_mod.threading_layer()
        except Exception:
            active_layer = None
        try:
            nb_threads = int(nb_mod.get_num_threads())
        except Exception:
            nb_threads = None
        numba_info = {
            "available": True,
            "threading_layer_config": getattr(nb_mod.config, "THREADING_LAYER", None),
            "threading_layer_active": active_layer,
            "num_threads": nb_threads,
            "disable_intel_svml": getattr(nb_mod.config, "DISABLE_INTEL_SVML", None),
            "libsvml_in_env": libsvml_present,
            "libsvml_paths": libsvml_paths,
        }
    else:
        numba_info = {
            "available": False,
            "threading_layer_config": None,
            "threading_layer_active": None,
            "num_threads": None,
            "disable_intel_svml": None,
            "libsvml_in_env": libsvml_present,
            "libsvml_paths": libsvml_paths,
        }

    # Variables de entorno relevantes
    env_keys = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "NUMBA_THREADING_LAYER",
        "MKL_DYNAMIC",
        "OMP_PROC_BIND",
        "PYTHON_JIT",
        "NUMBA_CACHE",
    )
    env_vars = {k: os.environ.get(k) for k in env_keys}

    # uname -a
    try:
        uname_str = subprocess.check_output(["uname", "-a"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        uname_str = " ".join(platform.uname())

    try:
        loadavg = [round(x, 3) for x in os.getloadavg()]
    except OSError:
        loadavg = None

    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError):
        ram_gb = None

    jit_mode = args.jit_mode
    if not jit_mode:
        if jit_enab is True or os.environ.get("PYTHON_JIT") == "1":
            jit_mode = "on"
        else:
            jit_mode = "off"

    meta = {
        "schema_version": SCHEMA_VERSION,
        "machine": args.machine or platform.node(),
        "hostname": platform.node(),
        "env_label": args.env_label,
        "env_name": args.env_name or os.environ.get("CONDA_DEFAULT_ENV", "?"),
        "jit": jit_mode,
        "threads_mode": args.threads_mode,
        "threads_physical": workers,
        "round": args.round,
        "position": args.position,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": SEED,
        "smoke": bool(args.smoke),
        "reps": 1 if args.smoke else args.reps,
        "cpu": read_cpu_model(),
        "nproc": os.cpu_count(),
        "ram_gb": ram_gb,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "sys_version": sys.version,
        "sys_executable": sys.executable,
        "sysconfig": {
            "CC": sysconfig.get_config_var("CC"),
            "CFLAGS": sysconfig.get_config_var("CFLAGS"),
            "Py_GIL_DISABLED": sysconfig.get_config_var("Py_GIL_DISABLED"),
            "gil_enabled": gil_enabled,
        },
        "numpy": getattr(np_mod, "__version__", "missing") if np_mod is not None else "missing",
        "scipy": getattr(sp_mod, "__version__", "missing") if sp_mod is not None else "missing",
        "numba": getattr(nb_mod, "__version__", "missing") if nb_mod is not None else "missing",
        "llvmlite": llvmlite_ver,
        "numpy_show_config": capture_show_config(np_mod),
        "scipy_show_config": capture_show_config(sp_mod),
        "numba_info": numba_info,
        "env_vars": env_vars,
        "python_jit": {
            "available": jit_avail,
            "enabled": jit_enab,
        },
        "hardware": {
            "uname": uname_str,
            "lscpu": read_lscpu_summary(),
            "governors": read_governors(),
            "turbo_boost": read_turbo_boost(),
            "loadavg": loadavg,
        },
        "libs_cargadas": read_loaded_libs(),
    }
    if svml_audit is not None:
        meta["svml_audit"] = svml_audit
    return meta


# ==============================================================================
# GRUPO 1 — PYTHON PURO (solo stdlib: math, random)
# ==============================================================================

def _make_nbody_state(seed):
    rng = random.Random(seed)
    masses = [1.0]
    xs, ys, zs = [0.0], [0.0], [0.0]
    vxs, vys, vzs = [0.0], [0.0], [0.0]
    for k in range(1, 5):
        r = 0.8 + 0.9 * k + rng.uniform(-0.1, 0.1)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        inc = rng.uniform(-0.08, 0.08)
        m = rng.uniform(2e-4, 1.5e-3)
        v_circ = math.sqrt(1.0 / r)
        masses.append(m)
        xs.append(r * math.cos(ang))
        ys.append(r * math.sin(ang))
        zs.append(r * inc)
        vxs.append(-v_circ * math.sin(ang) * (1.0 + rng.uniform(-0.02, 0.02)))
        vys.append(v_circ * math.cos(ang) * (1.0 + rng.uniform(-0.02, 0.02)))
        vzs.append(v_circ * rng.uniform(-0.02, 0.02))
    # Momento total nulo ajustando el cuerpo central
    px = sum(masses[i] * vxs[i] for i in range(1, 5))
    py = sum(masses[i] * vys[i] for i in range(1, 5))
    pz = sum(masses[i] * vzs[i] for i in range(1, 5))
    vxs[0] = -px / masses[0]
    vys[0] = -py / masses[0]
    vzs[0] = -pz / masses[0]
    return masses, xs, ys, zs, vxs, vys, vzs


def _nbody_kernel(masses, xs, ys, zs, vxs, vys, vzs, steps, dt=0.01, eps2=1e-6):
    n = len(masses)
    sqrt = math.sqrt
    for _ in range(steps):
        for i in range(n - 1):
            xi = xs[i]
            yi = ys[i]
            zi = zs[i]
            mi = masses[i]
            vxi = vxs[i]
            vyi = vys[i]
            vzi = vzs[i]
            for j in range(i + 1, n):
                dx = xi - xs[j]
                dy = yi - ys[j]
                dz = zi - zs[j]
                d2 = dx * dx + dy * dy + dz * dz + eps2
                mag = dt / (d2 * sqrt(d2))
                mj_mag = masses[j] * mag
                mi_mag = mi * mag
                vxi -= dx * mj_mag
                vyi -= dy * mj_mag
                vzi -= dz * mj_mag
                vxs[j] += dx * mi_mag
                vys[j] += dy * mi_mag
                vzs[j] += dz * mi_mag
            vxs[i] = vxi
            vys[i] = vyi
            vzs[i] = vzi
        for i in range(n):
            xs[i] += dt * vxs[i]
            ys[i] += dt * vys[i]
            zs[i] += dt * vzs[i]
    # Energia mecanica total como checksum fisico
    energy = 0.0
    for i in range(n):
        energy += 0.5 * masses[i] * (vxs[i] * vxs[i] + vys[i] * vys[i] + vzs[i] * vzs[i])
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            dz = zs[i] - zs[j]
            energy -= (masses[i] * masses[j]) / sqrt(dx * dx + dy * dy + dz * dz + eps2)
    return energy


def run_py_nbody(reps, smoke, workers):
    steps = 20_000 if smoke else 1_000_000
    warmup_steps = 5_000
    base_state = _make_nbody_state(SEED)

    # Warmup breve (PEP 659 / JIT 3.14)
    st_w = tuple(list(arr) for arr in base_state)
    t_w0 = time.perf_counter()
    _nbody_kernel(*st_w, warmup_steps)
    warmup_s = time.perf_counter() - t_w0

    times = []
    checksum = None
    for _ in range(reps):
        gc.collect()
        st = tuple(list(arr) for arr in base_state)
        t0 = time.perf_counter()
        checksum = _nbody_kernel(*st, steps)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"5 cuerpos, {steps} pasos Euler-Cromer",
        "checksum": float(checksum),
        "checksum_kind": "total_energy",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"bodies": 5, "steps": steps},
    }


def _py_mandelbrot_kernel(width, height, maxiter):
    total = 0
    for py in range(height):
        cy = -1.5 + 3.0 * py / height
        for px in range(width):
            cx = -2.0 + 3.0 * px / width
            zx = 0.0
            zy = 0.0
            it = 0
            while zx * zx + zy * zy < 4.0 and it < maxiter:
                zx, zy = zx * zx - zy * zy + cx, 2.0 * zx * zy + cy
                it += 1
            total += it
    return total


def run_py_mandelbrot(reps, smoke, workers):
    width, height, maxiter = (150, 112, 50) if smoke else (600, 450, 200)

    t_w0 = time.perf_counter()
    _py_mandelbrot_kernel(60, 45, 50)
    warmup_s = time.perf_counter() - t_w0

    times = []
    checksum = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        checksum = _py_mandelbrot_kernel(width, height, maxiter)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{width}x{height}, maxiter {maxiter}",
        "checksum": int(checksum),
        "checksum_kind": "int_sum_iters",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"pixels": width * height, "maxiter": maxiter},
    }


def _spectral_eval_a(i, j):
    ij = i + j
    return 1.0 / ((ij * (ij + 1) >> 1) + i + 1)


def _spectral_a_times_u(u):
    n = len(u)
    out = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _spectral_eval_a(i, j) * u[j]
        out[i] = s
    return out


def _spectral_at_times_u(u):
    n = len(u)
    out = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += _spectral_eval_a(j, i) * u[j]
        out[i] = s
    return out


def _spectral_ata_times_u(u):
    return _spectral_at_times_u(_spectral_a_times_u(u))


def _py_spectral_norm_kernel(n, iters):
    u = [1.0] * n
    v = [0.0] * n
    for _ in range(iters):
        v = _spectral_ata_times_u(u)
        u = _spectral_ata_times_u(v)
    vbv = 0.0
    vv = 0.0
    for i in range(n):
        ui = u[i]
        vi = v[i]
        vbv += ui * vi
        vv += vi * vi
    return math.sqrt(vbv / vv)


def run_py_spectral_norm(reps, smoke, workers):
    n, iters = (150, 3) if smoke else (600, 10)

    t_w0 = time.perf_counter()
    _py_spectral_norm_kernel(60, 2)
    warmup_s = time.perf_counter() - t_w0

    times = []
    checksum = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        checksum = _py_spectral_norm_kernel(n, iters)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"N={n}, {iters} iteraciones metodo de potencias",
        "checksum": float(checksum),
        "checksum_kind": "spectral_norm",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n, "iters": iters},
    }


# Clases SIN __slots__ (intencionalmente miden __dict__, instanciacion y GC)
class _Vec3:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def add(self, other):
        return _Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def sub(self, other):
        return _Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def scale(self, s):
        return _Vec3(self.x * s, self.y * s, self.z * s)

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

    def normalize(self):
        mag = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if mag == 0.0:
            return _Vec3(0.0, 0.0, 0.0)
        inv = 1.0 / mag
        return _Vec3(self.x * inv, self.y * inv, self.z * inv)


class _Ray:
    def __init__(self, origin, direction):
        self.origin = origin
        self.direction = direction

    def at(self, t):
        return self.origin.add(self.direction.scale(t))


class _Material:
    def __init__(self, color, reflectivity):
        self.color = color
        self.reflectivity = reflectivity


class _HitRecord:
    def __init__(self, t, point, normal, material):
        self.t = t
        self.point = point
        self.normal = normal
        self.material = material


class _Sphere:
    def __init__(self, center, radius, material):
        self.center = center
        self.radius = radius
        self.radius2 = radius * radius
        self.material = material

    def intersect(self, ray, t_min, t_max):
        oc = ray.origin.sub(self.center)
        b = oc.dot(ray.direction)
        c = oc.dot(oc) - self.radius2
        disc = b * b - c
        if disc < 0.0:
            return None
        sq = math.sqrt(disc)
        t = -b - sq
        if t < t_min or t > t_max:
            t = -b + sq
            if t < t_min or t > t_max:
                return None
        pt = ray.at(t)
        normal = pt.sub(self.center).scale(1.0 / self.radius)
        return _HitRecord(t, pt, normal, self.material)


class _Scene:
    def __init__(self, spheres, light_dir):
        self.spheres = spheres
        self.light_dir = light_dir.normalize()

    def trace(self, ray, depth):
        closest = None
        t_max = 1e9
        for sph in self.spheres:
            hit = sph.intersect(ray, 1e-4, t_max)
            if hit is not None:
                t_max = hit.t
                closest = hit
        if closest is None:
            # Cielo degradado
            t = 0.5 * (ray.direction.y + 1.0)
            return _Vec3(1.0 - 0.4 * t, 1.0 - 0.25 * t, 1.0)
        ndotl = closest.normal.dot(self.light_dir)
        diff = ndotl if ndotl > 0.0 else 0.0
        local = closest.material.color.scale(0.15 + 0.85 * diff)
        refl = closest.material.reflectivity
        if depth <= 1 or refl <= 0.0:
            return local
        d_dot_n = ray.direction.dot(closest.normal)
        r_dir = ray.direction.sub(closest.normal.scale(2.0 * d_dot_n)).normalize()
        r_ray = _Ray(closest.point.add(closest.normal.scale(1e-4)), r_dir)
        refl_col = self.trace(r_ray, depth - 1)
        return local.scale(1.0 - refl).add(refl_col.scale(refl))


def _make_raytrace_scene(seed, n_spheres=16):
    rng = random.Random(seed)
    spheres = []
    # 16 esferas distribuidas en una grilla 4x4 con perturbacion aleatoria
    for idx in range(n_spheres):
        gx = (idx % 4) - 1.5
        gy = (idx // 4) - 1.5
        cx = gx * 1.4 + rng.uniform(-0.35, 0.35)
        cy = gy * 1.1 + rng.uniform(-0.25, 0.25)
        cz = 3.5 + rng.uniform(0.0, 3.5)
        rad = rng.uniform(0.45, 0.78)
        col = _Vec3(rng.uniform(0.2, 0.95), rng.uniform(0.2, 0.95), rng.uniform(0.2, 0.95))
        mat = _Material(col, rng.uniform(0.2, 0.55))
        spheres.append(_Sphere(_Vec3(cx, cy, cz), rad, mat))
    return _Scene(spheres, _Vec3(0.6, 0.9, -0.5))


def _py_raytrace_kernel(scene, width, height, max_depth):
    cam = _Vec3(0.0, 0.0, -4.5)
    aspect = width / height
    total_color = 0.0
    for py in range(height):
        v = 1.0 - 2.0 * (py + 0.5) / height
        for px in range(width):
            u = (2.0 * (px + 0.5) / width - 1.0) * aspect
            ray = _Ray(cam, _Vec3(u, v, 1.5).normalize())
            col = scene.trace(ray, max_depth)
            total_color += col.x + col.y + col.z
    return total_color


def run_py_raytrace_oo(reps, smoke, workers):
    width, height, depth = (100, 75, 2) if smoke else (200, 150, 3)
    scene = _make_raytrace_scene(SEED, n_spheres=16)

    t_w0 = time.perf_counter()
    _py_raytrace_kernel(scene, 40, 30, 2)
    warmup_s = time.perf_counter() - t_w0

    times = []
    checksum = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        checksum = _py_raytrace_kernel(scene, width, height, depth)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"16 esferas, {width}x{height}, 1 rayo/px, prof. {depth}, sin __slots__",
        "checksum": float(checksum),
        "checksum_kind": "sum_rgb",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"spheres": 16, "pixels": width * height, "depth": depth},
    }


# ==============================================================================
# GRUPO 2 — NUMBA @njit (kernels reutilizados de v1, carga diferida)
# ==============================================================================

_NUMBA_KERNELS = None
RAY_ANGLES = None
RAY_COS = None
RAY_SIN = None


def _try_import_numba():
    try:
        import numba
        return numba
    except ImportError:
        return None


def _track_segments(np, nseg=64):
    """Pista cerrada (rectangulo redondeado) como segmentos (nseg, 2, 2) — identica a v1."""
    t = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    x = 50 * np.sign(np.cos(t)) * np.minimum(1.0, np.abs(np.cos(t)) * 1.4)
    y = 30 * np.sign(np.sin(t)) * np.minimum(1.0, np.abs(np.sin(t)) * 1.4)
    pts = np.stack([x, y], axis=1)
    seg = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)
    return seg


def _make_poses(np, rng, nposes):
    """Poses aleatorias (x, y, theta) dentro del area de la pista — identica a v1."""
    x = rng.uniform(-45, 45, nposes)
    y = rng.uniform(-25, 25, nposes)
    th = rng.uniform(-np.pi, np.pi, nposes)
    return np.stack([x, y, th], axis=1)


def _raycast_reference(np, poses, seg, rmax):
    """Referencia vectorizada en numpy (solo verificacion, pocas poses) — identica a v1."""
    n = poses.shape[0]
    out = np.full((n, 7), rmax)
    for r in range(7):
        th = poses[:, 2]
        dx = np.cos(th) * RAY_COS[r] - np.sin(th) * RAY_SIN[r]
        dy = np.sin(th) * RAY_COS[r] + np.cos(th) * RAY_SIN[r]
        for s in range(seg.shape[0]):
            ax, ay = seg[s, 0]
            bx, by = seg[s, 1]
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            ok = den != 0
            t = np.where(ok, ((ax - poses[:, 0]) * ey - (ay - poses[:, 1]) * ex) / np.where(ok, den, 1), np.inf)
            u = np.where(ok, ((ax - poses[:, 0]) * dy - (ay - poses[:, 1]) * dx) / np.where(ok, den, 1), -1)
            hit = ok & (t > 0) & (u >= 0) & (u <= 1)
            out[:, r] = np.where(hit, np.minimum(out[:, r], np.where(hit, t, rmax)), out[:, r])
    return out


def _get_numba_kernels():
    """Construye los kernels Numba v1 tal cual, bajo demanda."""
    global _NUMBA_KERNELS, RAY_ANGLES, RAY_COS, RAY_SIN
    if _NUMBA_KERNELS is not None:
        return _NUMBA_KERNELS

    import numpy as np
    from numba import njit, prange

    RAY_ANGLES = np.deg2rad(np.array([-85, -50, -22, 0, 22, 50, 85], dtype=np.float64))
    RAY_COS = np.cos(RAY_ANGLES)
    RAY_SIN = np.sin(RAY_ANGLES)

    @njit(parallel=True, fastmath=True)
    def raycast_kernel(poses, seg, rmax, out):
        n = poses.shape[0]
        nseg = seg.shape[0]
        for i in prange(n):
            px, py, th = poses[i, 0], poses[i, 1], poses[i, 2]
            ct, st = np.cos(th), np.sin(th)
            for r in range(7):
                dx = ct * RAY_COS[r] - st * RAY_SIN[r]
                dy = st * RAY_COS[r] + ct * RAY_SIN[r]
                best = rmax
                for s in range(nseg):
                    ax, ay = seg[s, 0, 0], seg[s, 0, 1]
                    bx, by = seg[s, 1, 0], seg[s, 1, 1]
                    ex, ey = bx - ax, by - ay
                    den = dx * ey - dy * ex
                    if den == 0.0:
                        continue
                    t = ((ax - px) * ey - (ay - py) * ex) / den
                    u = ((ax - px) * dy - (ay - py) * dx) / den
                    if t > 0.0 and 0.0 <= u <= 1.0 and t < best:
                        best = t
                out[i, r] = best

    @njit(parallel=False, fastmath=False)
    def trans_nofast(x, y):
        for i in range(x.shape[0]):
            v = x[i]
            y[i] = np.sin(v) + np.cos(v) + np.exp(v * 0.001) + np.sqrt(np.abs(v))

    @njit(parallel=False, fastmath=True)
    def trans_fast(x, y):
        for i in range(x.shape[0]):
            v = x[i]
            y[i] = np.sin(v) + np.cos(v) + np.exp(v * 0.001) + np.sqrt(np.abs(v))

    @njit(parallel=True, fastmath=True)
    def stencil(a, b, iters):
        n, m = a.shape
        for _ in range(iters):
            for i in prange(1, n - 1):
                for j in range(1, m - 1):
                    b[i, j] = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])
            for i in prange(1, n - 1):
                for j in range(1, m - 1):
                    a[i, j] = b[i, j]

    @njit(parallel=False, fastmath=True)
    def mandelbrot(width, height, maxiter, out):
        for py in range(height):
            for px in range(width):
                cx = -2.0 + 3.0 * px / width
                cy = -1.5 + 3.0 * py / height
                zx, zy = 0.0, 0.0
                it = 0
                while zx * zx + zy * zy < 4.0 and it < maxiter:
                    zx, zy = zx * zx - zy * zy + cx, 2.0 * zx * zy + cy
                    it += 1
                out[py, px] = it

    _NUMBA_KERNELS = {
        "raycast_kernel": raycast_kernel,
        "trans_nofast": trans_nofast,
        "trans_fast": trans_fast,
        "stencil": stencil,
        "mandelbrot": mandelbrot,
    }
    return _NUMBA_KERNELS


def _audit_svml(fn):
    """Audita simbolos __svml_* en el ensamblado/IR LLVM de la funcion compilada."""
    libsvml_present, libsvml_paths = find_libsvml_in_env()
    audit = {
        "svml_symbols_found": None,
        "svml_symbol_count": None,
        "svml_unique_symbols": [],
        "svml_llvm_count": None,
        "svml_audit_error": None,
        "libsvml_in_env": libsvml_present,
        "libsvml_paths": libsvml_paths,
    }
    try:
        asm_dict = fn.inspect_asm()
        asm_text = "\n".join(str(v) for v in asm_dict.values())
        matches = re.findall(r"__svml_[A-Za-z0-9_]+", asm_text)
        audit["svml_symbol_count"] = len(matches)
        audit["svml_symbols_found"] = len(matches) > 0
        audit["svml_unique_symbols"] = sorted(set(matches))
    except Exception as exc:
        audit["svml_audit_error"] = f"inspect_asm failed: {type(exc).__name__}: {exc}"

    try:
        llvm_dict = fn.inspect_llvm()
        llvm_text = "\n".join(str(v) for v in llvm_dict.values())
        audit["svml_llvm_count"] = len(re.findall(r"__svml_[A-Za-z0-9_]+", llvm_text))
    except Exception:
        pass
    return audit


def run_nb_raycast(reps, smoke, workers):
    import numpy as np
    kernels = _get_numba_kernels()
    raycast_kernel = kernels["raycast_kernel"]

    gen = 3 if smoke else 30
    poses_per_gen = 12_000 if smoke else 120_000
    nseg = 64

    rng = np.random.default_rng(SEED)
    seg = _track_segments(np, nseg)
    poses = _make_poses(np, rng, gen * poses_per_gen)
    out = np.empty((poses.shape[0], 7), dtype=np.float64)

    # 1) Compilacion JIT aislada sobre slice contiguo minimo (misma firma C-contiguous)
    t_j0 = time.perf_counter()
    raycast_kernel(poses[:64], seg, 200.0, out[:64])
    jit_compile_s = time.perf_counter() - t_j0

    # Verificacion contra referencia numpy (solo registro, no aborta)
    ref = _raycast_reference(np, poses[:50], seg, 200.0)
    max_ref_err = float(np.abs(out[:50] - ref).max())

    # 2) 1 warmup completo fuera del reloj
    t_w0 = time.perf_counter()
    raycast_kernel(poses, seg, 200.0, out)
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        raycast_kernel(poses, seg, 200.0, out)
        times.append(time.perf_counter() - t0)

    nrays = int(poses.shape[0] * 7)
    checksum = float(np.sum(out))
    return {
        "times": times,
        "size": f"{gen} gen x {poses_per_gen} poses x 7 rayos = {nrays} rayos, {nseg} segmentos",
        "checksum": checksum,
        "checksum_kind": "sum_float64",
        "jit_compile_s": round(jit_compile_s, 6),
        "warmup_s": round(warmup_s, 6),
        "extra": {"rays": nrays, "nseg": nseg, "max_ref_err": max_ref_err},
    }


def run_nb_trascendentes_strict(reps, smoke, workers):
    import numpy as np
    kernels = _get_numba_kernels()
    trans_nofast = kernels["trans_nofast"]

    ntrans = 3_000_000 if smoke else 30_000_000
    rng = np.random.default_rng(SEED)
    x = rng.random(ntrans)
    y = np.empty_like(x)

    t_j0 = time.perf_counter()
    trans_nofast(x[:64], y[:64])
    jit_compile_s = time.perf_counter() - t_j0

    t_w0 = time.perf_counter()
    trans_nofast(x, y)
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        trans_nofast(x, y)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{ntrans} elementos, sin+cos+exp+sqrt, fastmath=False",
        "checksum": float(np.sum(y)),
        "checksum_kind": "sum_float64",
        "jit_compile_s": round(jit_compile_s, 6),
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": ntrans, "fastmath": False},
    }


def run_nb_trascendentes_fast(reps, smoke, workers):
    import numpy as np
    kernels = _get_numba_kernels()
    trans_fast = kernels["trans_fast"]

    ntrans = 3_000_000 if smoke else 30_000_000
    rng = np.random.default_rng(SEED)
    x = rng.random(ntrans)
    y = np.empty_like(x)

    t_j0 = time.perf_counter()
    trans_fast(x[:64], y[:64])
    jit_compile_s = time.perf_counter() - t_j0

    t_w0 = time.perf_counter()
    trans_fast(x, y)
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        trans_fast(x, y)
        times.append(time.perf_counter() - t0)

    svml_audit = _audit_svml(trans_fast)
    return {
        "times": times,
        "size": f"{ntrans} elementos, sin+cos+exp+sqrt, fastmath=True",
        "checksum": float(np.sum(y)),
        "checksum_kind": "sum_float64",
        "jit_compile_s": round(jit_compile_s, 6),
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": ntrans, "fastmath": True, **svml_audit},
        "_svml_audit": svml_audit,
    }


def run_nb_stencil2d(reps, smoke, workers):
    import numpy as np
    kernels = _get_numba_kernels()
    stencil = kernels["stencil"]

    n, iters = (1000, 5) if smoke else (4000, 50)
    rng = np.random.default_rng(SEED)
    a0 = rng.random((n, n))
    a = np.empty_like(a0)
    b = np.empty_like(a0)

    # Compilacion sobre bloque pequeno C-contiguous (misma firma que a, b)
    a_tiny = a0[:16, :16].copy()
    b_tiny = np.empty_like(a_tiny)
    t_j0 = time.perf_counter()
    stencil(a_tiny, b_tiny, 1)
    jit_compile_s = time.perf_counter() - t_j0

    # Warmup completo
    np.copyto(a, a0)
    t_w0 = time.perf_counter()
    stencil(a, b, iters)
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(reps):
        np.copyto(a, a0)
        gc.collect()
        t0 = time.perf_counter()
        stencil(a, b, iters)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"malla {n}x{n} float64, {iters} iteraciones",
        "checksum": float(np.sum(a)),
        "checksum_kind": "sum_float64",
        "jit_compile_s": round(jit_compile_s, 6),
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n, "iters": iters},
    }


def run_nb_mandelbrot(reps, smoke, workers):
    import numpy as np
    kernels = _get_numba_kernels()
    mandelbrot = kernels["mandelbrot"]

    w, h, maxiter = (1000, 750, 50) if smoke else (4000, 3000, 200)
    mb = np.empty((h, w), dtype=np.int64)

    mb_tiny = np.empty((16, 16), dtype=np.int64)
    t_j0 = time.perf_counter()
    mandelbrot(16, 16, 10, mb_tiny)
    jit_compile_s = time.perf_counter() - t_j0

    t_w0 = time.perf_counter()
    mandelbrot(w, h, maxiter, mb)
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        mandelbrot(w, h, maxiter, mb)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{w}x{h}, maxiter {maxiter}",
        "checksum": int(np.sum(mb)),
        "checksum_kind": "int_sum_iters",
        "jit_compile_s": round(jit_compile_s, 6),
        "warmup_s": round(warmup_s, 6),
        "extra": {"pixels": w * h, "maxiter": maxiter},
    }


# ==============================================================================
# GRUPO 3 — NUMPY / SCIPY (np.random.default_rng(12345))
# ==============================================================================

def run_np_ufuncs_trascendentes(reps, smoke, workers):
    import numpy as np
    ntrans = 3_000_000 if smoke else 30_000_000
    rng = np.random.default_rng(SEED)
    x = rng.random(ntrans)

    def kernel():
        return np.sin(x) + np.cos(x) + np.exp(x * 0.001) + np.sqrt(np.abs(x))

    t_w0 = time.perf_counter()
    _ = kernel()
    warmup_s = time.perf_counter() - t_w0

    times = []
    y = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        y = kernel()
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{ntrans} float64, ufuncs sin+cos+exp+sqrt",
        "checksum": float(np.sum(y)),
        "checksum_kind": "sum_float64",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": ntrans},
    }


def run_np_matmul(reps, smoke, workers):
    import numpy as np
    mm = 2000 if smoke else 6000
    rng = np.random.default_rng(SEED)
    a = rng.random((mm, mm))
    b = rng.random((mm, mm))

    t_w0 = time.perf_counter()
    _ = a @ b
    warmup_s = time.perf_counter() - t_w0

    times = []
    c = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        c = a @ b
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{mm}x{mm} float64",
        "checksum": float(np.sum(c)),
        "checksum_kind": "sum_float64",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": mm, "flops": 2 * (mm ** 3)},
    }


def run_np_solve(reps, smoke, workers):
    import numpy as np
    n = 2000 if smoke else 5000
    rng = np.random.default_rng(SEED)
    a = rng.random((n, n)) + n * np.eye(n, dtype=np.float64)
    b = rng.random(n)

    t_w0 = time.perf_counter()
    _ = np.linalg.solve(a, b)
    warmup_s = time.perf_counter() - t_w0

    times = []
    x = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        x = np.linalg.solve(a, b)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{n}x{n} float64 bien condicionada",
        "checksum": float(np.linalg.norm(x)),
        "checksum_kind": "l2_norm",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n},
    }


def run_np_eigh(reps, smoke, workers):
    import numpy as np
    n = 1000 if smoke else 3000
    rng = np.random.default_rng(SEED)
    x = rng.random((n, n))
    a = 0.5 * (x + x.T)
    del x

    t_w0 = time.perf_counter()
    _ = np.linalg.eigh(a)
    warmup_s = time.perf_counter() - t_w0

    times = []
    w = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        w, _ = np.linalg.eigh(a)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{n}x{n} simetrica real eigh",
        "checksum": float(np.linalg.norm(w)),
        "checksum_kind": "l2_norm_eigvals",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n, "eigval_min": float(w[0]), "eigval_max": float(w[-1])},
    }


def run_np_svd(reps, smoke, workers):
    import numpy as np
    m, n = (1000, 800) if smoke else (3000, 2000)
    rng = np.random.default_rng(SEED)
    a = rng.random((m, n))

    t_w0 = time.perf_counter()
    _ = np.linalg.svd(a, full_matrices=False)
    warmup_s = time.perf_counter() - t_w0

    times = []
    s = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        _, s, _ = np.linalg.svd(a, full_matrices=False)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"{m}x{n} svd full_matrices=False",
        "checksum": float(np.linalg.norm(s)),
        "checksum_kind": "l2_norm_svals",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"m": m, "n": n},
    }


def run_np_fft2(reps, smoke, workers):
    import numpy as np
    n = 1024 if smoke else 4096
    rng = np.random.default_rng(SEED)
    f = rng.random((n, n))

    t_w0 = time.perf_counter()
    _ = np.fft.fft2(f)
    warmup_s = time.perf_counter() - t_w0

    times = []
    out = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        out = np.fft.fft2(f)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"fft2 {n}x{n} float64",
        "checksum": float(np.sum(np.abs(out))),
        "checksum_kind": "sum_abs_complex",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n},
    }


def run_sp_fft2_mt(reps, smoke, workers):
    import numpy as np
    from scipy import fft as sp_fft
    n = 1024 if smoke else 4096
    rng = np.random.default_rng(SEED)
    f = rng.random((n, n))

    t_w0 = time.perf_counter()
    _ = sp_fft.fft2(f, workers=workers)
    warmup_s = time.perf_counter() - t_w0

    times = []
    out = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        out = sp_fft.fft2(f, workers=workers)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"scipy.fft.fft2 {n}x{n} float64, workers={workers}",
        "checksum": float(np.sum(np.abs(out))),
        "checksum_kind": "sum_abs_complex",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"n": n, "workers": workers},
    }


def run_sp_spsolve_poisson(reps, smoke, workers):
    import numpy as np
    from scipy.sparse import diags
    from scipy.sparse import linalg as spla

    n = 100 if smoke else 400
    rng = np.random.default_rng(SEED)
    main = 4.0 * np.ones(n * n)
    off = -np.ones(n * n - 1)
    off[n - 1::n] = 0.0
    lap = diags(
        [main, off, off, -np.ones(n * n - n), -np.ones(n * n - n)],
        [0, 1, -1, n, -n],
        format="csc",
    )
    rhs = rng.random(n * n)

    t_w0 = time.perf_counter()
    _ = spla.spsolve(lap, rhs)
    warmup_s = time.perf_counter() - t_w0

    times = []
    sol = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        sol = spla.spsolve(lap, rhs)
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"Poisson {n}x{n} = {n * n} incognitas, CSC spsolve",
        "checksum": float(np.linalg.norm(sol)),
        "checksum_kind": "l2_norm",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {"grid_n": n, "unknowns": n * n},
    }


def run_sp_rosenbrock_lbfgsb(reps, smoke, workers):
    import numpy as np
    from scipy.optimize import minimize

    n = 100 if smoke else 300

    def rosen(x):
        return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)

    x0 = np.full(n, 0.5, dtype=np.float64)

    t_w0 = time.perf_counter()
    _ = minimize(rosen, x0, method="L-BFGS-B")
    warmup_s = time.perf_counter() - t_w0

    times = []
    res = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        res = minimize(rosen, x0, method="L-BFGS-B")
        times.append(time.perf_counter() - t0)

    return {
        "times": times,
        "size": f"Rosenbrock n={n}, L-BFGS-B",
        "checksum": float(res.fun),
        "checksum_kind": "opt_fun",
        "jit_compile_s": None,
        "warmup_s": round(warmup_s, 6),
        "extra": {
            "n": n,
            "opt_fun": float(res.fun),
            "opt_nit": int(getattr(res, "nit", -1)),
            "opt_nfev": int(getattr(res, "nfev", -1)),
            "opt_success": bool(getattr(res, "success", False)),
            "opt_x_norm": float(np.linalg.norm(res.x)),
        },
    }


RUNNERS = {
    "py_nbody": run_py_nbody,
    "py_mandelbrot": run_py_mandelbrot,
    "py_spectral_norm": run_py_spectral_norm,
    "py_raytrace_oo": run_py_raytrace_oo,
    "nb_raycast": run_nb_raycast,
    "nb_trascendentes_strict": run_nb_trascendentes_strict,
    "nb_trascendentes_fast": run_nb_trascendentes_fast,
    "nb_stencil2d": run_nb_stencil2d,
    "nb_mandelbrot": run_nb_mandelbrot,
    "np_ufuncs_trascendentes": run_np_ufuncs_trascendentes,
    "np_matmul": run_np_matmul,
    "np_solve": run_np_solve,
    "np_eigh": run_np_eigh,
    "np_svd": run_np_svd,
    "np_fft2": run_np_fft2,
    "sp_fft2_mt": run_sp_fft2_mt,
    "sp_spsolve_poisson": run_sp_spsolve_poisson,
    "sp_rosenbrock_lbfgsb": run_sp_rosenbrock_lbfgsb,
}


# ------------------------------------------------------------ ejecucion -----
def execute_benchmark(name, reps, smoke, workers):
    spec = BENCH_BY_NAME[name]
    base_entry = {
        "group": spec["group"],
        "heavy_mt": spec["heavy_mt"],
        "status": "ok",
        "reason": None,
        "error": None,
        **summarize_times([]),
        "size": spec["smoke_size"] if smoke else spec["campaign_size"],
        "checksum": None,
        "checksum_kind": None,
        "temp_c_before": None,
        "temp_c_after": None,
        "freq_mhz_before": None,
        "freq_mhz_after": None,
        "jit_compile_s": None,
        "warmup_s": None,
        "extra": {},
    }

    # Grupo 2 sin numba -> skip con gracia, sin traceback
    if spec["group"] == 2 and _try_import_numba() is None:
        base_entry["status"] = "skipped"
        base_entry["reason"] = "no numba in this env"
        return base_entry, None

    temp_before, temp_err_b = read_cpu_temp()
    freq_before, freq_err_b = read_cpu_freq_mhz()
    base_entry["temp_c_before"] = temp_before
    base_entry["freq_mhz_before"] = freq_before
    if temp_err_b:
        base_entry["extra"]["temp_before_error"] = temp_err_b
    if freq_err_b:
        base_entry["extra"]["freq_before_error"] = freq_err_b

    svml_audit = None
    try:
        out = RUNNERS[name](reps, smoke, workers)
        svml_audit = out.pop("_svml_audit", None)
        stats = summarize_times(out["times"])
        base_entry.update(stats)
        base_entry["size"] = out["size"]
        base_entry["checksum"] = out["checksum"]
        base_entry["checksum_kind"] = out["checksum_kind"]
        base_entry["jit_compile_s"] = out["jit_compile_s"]
        base_entry["warmup_s"] = out["warmup_s"]
        base_entry["extra"].update(out.get("extra", {}))
    except Exception as exc:
        base_entry["status"] = "failed"
        base_entry["error"] = f"{type(exc).__name__}: {exc}"
        base_entry["extra"]["traceback"] = traceback.format_exc()

    temp_after, temp_err_a = read_cpu_temp()
    freq_after, freq_err_a = read_cpu_freq_mhz()
    base_entry["temp_c_after"] = temp_after
    base_entry["freq_mhz_after"] = freq_after
    if temp_err_a:
        base_entry["extra"]["temp_after_error"] = temp_err_a
    if freq_err_a:
        base_entry["extra"]["freq_after_error"] = freq_err_a

    return base_entry, svml_audit


def print_bench_list():
    print(f"Benchmarks v2 registrados ({len(BENCH_SPECS)}):")
    for idx, b in enumerate(BENCH_SPECS, 1):
        mt = "MT-pesado" if b["heavy_mt"] else "ligero/1T"
        print(
            f"  {idx:2d}. [G{b['group']}] {b['name']:<26s} ({mt:<9s}) | "
            f"campana: {b['campaign_size']} | smoke: {b['smoke_size']}"
        )


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Suite de benchmarks v2 (aislado por carga o completo)."
    )
    ap.add_argument("--list-benches", action="store_true", help="Lista los 18 benchmarks registrados y sale.")
    ap.add_argument(
        "--bench",
        default=None,
        help="Nombre de un benchmark (o 'all' para correr los 18 en serie).",
    )
    ap.add_argument("--reps", type=int, default=7, help="Repeticiones medidas (default 7; --smoke fuerza 1).")
    ap.add_argument("--smoke", action="store_true", help="Tamanos reducidos y 1 repeticion.")
    ap.add_argument("--out", default=None, help="Ruta del JSON de salida.")
    ap.add_argument("--workers", type=int, default=None, help="Nucleos fisicos (para sp_fft2_mt y meta).")
    ap.add_argument("--machine", default=None, help="Identificador de maquina (magi/hal).")
    ap.add_argument("--env-label", default=None, help="Etiqueta de ambiente (A/B/C/D).")
    ap.add_argument("--env-name", default=None, help="Nombre del ambiente conda.")
    ap.add_argument("--jit-mode", default=None, choices=["off", "on"], help="Estado esperado de PYTHON_JIT.")
    ap.add_argument("--threads-mode", default="custom", help="Politica de hilos (physical/ootb/custom).")
    ap.add_argument("--round", type=int, default=None, help="Numero de ronda (1..7).")
    ap.add_argument("--position", type=int, default=None, help="Posicion del ambiente dentro de la ronda.")
    ap.add_argument("--quiet", action="store_true", help="Reduce salida en stdout.")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list_benches:
        print_bench_list()
        return 0

    if not args.bench:
        print("Error: especifica --bench <nombre|all> o --list-benches.", file=sys.stderr)
        return 2

    if args.bench == "all":
        selected = list(BENCH_ORDER)
    else:
        if args.bench not in BENCH_BY_NAME:
            print(f"Error: benchmark desconocido '{args.bench}'. Usa --list-benches.", file=sys.stderr)
            return 2
        selected = [args.bench]

    reps = 1 if args.smoke else max(1, args.reps)
    workers = args.workers or detect_physical_cores()

    results = {}
    svml_audit_global = None
    ok_or_skipped = 0

    for name in selected:
        entry, svml_audit = execute_benchmark(name, reps, args.smoke, workers)
        results[name] = entry
        if svml_audit is not None:
            svml_audit_global = svml_audit
        if entry["status"] in ("ok", "skipped"):
            ok_or_skipped += 1
        if not args.quiet:
            if entry["status"] == "ok":
                log(
                    f"[{name}] ok | med={entry['median']:.4f}s | chk={entry['checksum']} "
                    f"| T={entry['temp_c_before']}->{entry['temp_c_after']}C"
                )
            elif entry["status"] == "skipped":
                log(f"[{name}] skipped | {entry['reason']}")
            else:
                log(f"[{name}] FAILED | {entry['error']}")

    meta = collect_meta(args, workers, svml_audit=svml_audit_global)
    payload = {"meta": meta, "results": results}

    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        if not args.quiet:
            log(f"JSON guardado en {args.out}")

    return 0 if ok_or_skipped > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
