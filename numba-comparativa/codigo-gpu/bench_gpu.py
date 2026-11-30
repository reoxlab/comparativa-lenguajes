#!/usr/bin/env python3
"""Runner GPU: JAX y CuPy (env jax-gpu). Fase GPU, plan 04-benchmarks-gpu-plan.md.

Una variante y un dtype por proceso (aisla XLA, pools de CuPy y
jax_enable_x64). Tiempos por repeticion, cada fase sincronizada:
t_h2d, t_compute_puro, t_d2h; t_e2e = suma. 2 warmups fuera del reloj.
Checksums en host en float64, fuera del reloj.

Precision TF32 (verificado 2026-11-29: JAX por defecto usa TF32 en
HAL, error relativo 1.6e-05; con precision float32, 4.3e-07):
  - JAX: jax.config.update('jax_default_matmul_precision', 'float32')
  - CuPy: setMathMode(CUBLAS_DEFAULT_MATH) sobre el handle del device
Float64: requiere JAX_ENABLE_X64=1 en el entorno ANTES de importar
jax (el driver run_gpu.py lo pone). Sin el, este script aborta.

Uso:
  conda run -n jax-gpu python bench_gpu.py --bench matmul --variant jax \\
      --dtype float32 --reps 7 [--smoke] --data-dir datos --out out.json
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time

import numpy as np

SEED = 12345
BENCHES = ("matmul", "solve", "eigh", "svd")
DTYPES = {"float32": np.float32, "float64": np.float64}
# cargas FP64: solo matmul y solve (plan D1/D8)
F64_BENCHES = ("matmul", "solve")


def load_data(data_dir, bench, tag, dtype):
    """Lee los .bin row-major del manifest y devuelve dict numpy."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    out = {}
    for fname, meta in manifest["files"].items():
        if meta["bench"] != bench or meta["tag"] != tag:
            continue
        if meta["dtype"] != ("f32" if dtype == np.float32 else "f64"):
            continue
        arr = np.fromfile(os.path.join(data_dir, fname),
                          dtype=dtype).reshape(meta["shape"])
        out[meta["key"]] = arr
    return out


def gpu_telemetry():
    """Temperatura y relojes GPU via nvidia-smi (best effort)."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,clocks.sm,"
             "clocks.mem,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def checksums(bench, host_data, host_out):
    """Checksums en float64 sobre resultados ya en host (fuera del reloj)."""
    if bench == "matmul":
        c = np.asarray(host_out, dtype=np.float64)
        return {"sum": float(np.sum(c)), "fro_norm": float(np.linalg.norm(c))}
    if bench == "solve":
        x = np.asarray(host_out, dtype=np.float64)
        a = np.asarray(host_data["A"], dtype=np.float64)
        b = np.asarray(host_data["b"], dtype=np.float64)
        resid = float(np.linalg.norm(a @ x - b)
                      / (np.linalg.norm(a) * np.linalg.norm(x)))
        return {"x_l2": float(np.linalg.norm(x)), "residual_rel": resid}
    if bench == "eigh":
        w, v = host_out
        w = np.asarray(w, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        n = v.shape[0]
        orth = float(np.linalg.norm(v.T @ v - np.eye(n)) / np.sqrt(n))
        return {"eig_l2": float(np.linalg.norm(w)),
                "eig_min": float(w[0]), "eig_max": float(w[-1]),
                "orthogonality": orth}
    if bench == "svd":
        s = np.asarray(host_out[1], dtype=np.float64)
        return {"svals_l2": float(np.linalg.norm(s)),
                "svals_sum": float(np.sum(s))}
    raise ValueError(bench)


# ---------------------------------------------------------------- JAX ---
def run_jax(bench, data, reps, dtype):
    import jax
    import jax.numpy as jnp

    fns = {
        "matmul": lambda d: jnp.matmul(d["A"], d["B"]),
        "solve": lambda d: jnp.linalg.solve(d["A"], d["b"]),
        "eigh": lambda d: jnp.linalg.eigh(d["A"]),
        "svd": lambda d: jnp.linalg.svd(d["A"], full_matrices=False),
    }
    fn = fns[bench]

    def block(out):
        if isinstance(out, (tuple, list)):
            for o in out:
                o.block_until_ready()
        else:
            out.block_until_ready()

    def to_host(out):
        if isinstance(out, (tuple, list)):
            return tuple(np.asarray(o) for o in out)
        return np.asarray(out)

    t_w0 = time.perf_counter()
    d = {k: jax.device_put(v) for k, v in data.items()}
    block(fn(d))  # warmup 1: compila XLA
    block(fn(d))  # warmup 2: saca la GPU de P8
    warmup_s = time.perf_counter() - t_w0

    t_h2d, t_comp, t_d2h, t_e2e = [], [], [], []
    host_out = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        d = {k: jax.device_put(v) for k, v in data.items()}
        block(d["A"])
        t1 = time.perf_counter()
        out = fn(d)
        block(out)
        t2 = time.perf_counter()
        host_out = to_host(out)
        t3 = time.perf_counter()
        t_h2d.append(t1 - t0)
        t_comp.append(t2 - t1)
        t_d2h.append(t3 - t2)
        t_e2e.append((t1 - t0) + (t2 - t1) + (t3 - t2))
    return t_h2d, t_comp, t_d2h, t_e2e, warmup_s, host_out


# --------------------------------------------------------------- CuPy ---
def run_cupy(bench, data, reps, dtype):
    import cupy as cp

    # TF32 OFF: CUBLAS_DEFAULT_MATH (modo 0) en el handle del device.
    dev = cp.cuda.Device()
    handle = dev.cublas_handle
    cp.cuda.cublas.setMathMode(handle, cp.cuda.cublas.CUBLAS_DEFAULT_MATH)
    math_mode = int(cp.cuda.cublas.getMathMode(handle))

    fns = {
        "matmul": lambda d: cp.matmul(d["A"], d["B"]),
        "solve": lambda d: cp.linalg.solve(d["A"], d["b"]),
        "eigh": lambda d: cp.linalg.eigh(d["A"]),
        "svd": lambda d: cp.linalg.svd(d["A"], full_matrices=False),
    }
    fn = fns[bench]
    sync = cp.cuda.Stream.null.synchronize

    def to_host(out):
        if isinstance(out, (tuple, list)):
            return tuple(np.asarray(o.get()) for o in out)
        return np.asarray(out.get())

    t_w0 = time.perf_counter()
    d = {k: cp.asarray(v) for k, v in data.items()}
    sync()
    fn(d)
    sync()  # warmup 1
    fn(d)
    sync()  # warmup 2
    warmup_s = time.perf_counter() - t_w0

    t_h2d, t_comp, t_d2h, t_e2e = [], [], [], []
    host_out = None
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        d = {k: cp.asarray(v) for k, v in data.items()}
        sync()
        t1 = time.perf_counter()
        ev0 = cp.cuda.Event()
        ev1 = cp.cuda.Event()
        ev0.record()
        out = fn(d)
        ev1.record()
        ev1.synchronize()
        t2 = time.perf_counter()
        host_out = to_host(out)
        t3 = time.perf_counter()
        t_h2d.append(t1 - t0)
        t_comp.append(cp.cuda.get_elapsed_time(ev0, ev1) / 1000.0)
        t_d2h.append(t3 - t2)
        t_e2e.append((t1 - t0) + (t2 - t1) + (t3 - t2))
        del d, out
        cp.get_default_memory_pool().free_all_blocks()
    return t_h2d, t_comp, t_d2h, t_e2e, warmup_s, host_out, math_mode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=BENCHES, required=True)
    ap.add_argument("--variant", choices=("jax", "cupy"), required=True)
    ap.add_argument("--dtype", choices=("float32", "float64"),
                    default="float32")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = DTYPES[args.dtype]
    if args.dtype == "float64" and args.bench not in F64_BENCHES:
        print(f"ERROR: {args.bench} no va en float64 (plan D1/D8)",
              file=sys.stderr)
        return 2
    if args.dtype == "float64" and args.variant == "jax":
        if os.environ.get("JAX_ENABLE_X64") != "1":
            print("ERROR: float64 en JAX requiere JAX_ENABLE_X64=1 "
                  "antes de importar jax", file=sys.stderr)
            return 2

    tag = "smoke" if args.smoke else "camp"
    data = load_data(args.data_dir, args.bench, tag, dtype)
    if not data:
        print(f"ERROR: sin datos para {args.bench}/{tag}/{args.dtype} "
              f"en {args.data_dir}", file=sys.stderr)
        return 2

    telem_pre = gpu_telemetry()
    if args.variant == "jax":
        import jax
        # TF32 OFF en matmul (obligatorio en Ampere; verificado en HAL).
        # Se fija aqui, ANTES de construir versions, para que el JSON
        # registre la precision realmente usada.
        jax.config.update("jax_default_matmul_precision", "float32")
        versions = {"jax": jax.__version__,
                    "devices": [str(d) for d in jax.devices()],
                    "x64_enabled": bool(jax.config.jax_enable_x64),
                    "matmul_precision":
                        str(jax.config.jax_default_matmul_precision)}
        t_h2d, t_comp, t_d2h, t_e2e, warmup_s, host_out = run_jax(
            args.bench, data, args.reps, dtype)
        extra = {}
    else:
        import cupy as cp
        _devname = cp.cuda.runtime.getDeviceProperties(0)["name"]
        if isinstance(_devname, bytes):
            _devname = _devname.decode()
        versions = {"cupy": cp.__version__,
                    "device": _devname,
                    "device_count": int(cp.cuda.runtime.getDeviceCount())}
        t_h2d, t_comp, t_d2h, t_e2e, warmup_s, host_out, math_mode = run_cupy(
            args.bench, data, args.reps, dtype)
        extra = {"cublas_math_mode": math_mode}
    telem_post = gpu_telemetry()

    import platform
    gov = None
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            gov = f.read().strip()
    except Exception:
        pass
    result = {
        "machine": platform.node(),
        "bench": args.bench,
        "variant": args.variant,
        "dtype": args.dtype,
        "size": {k: list(v.shape) for k, v in data.items()},
        "reps": args.reps,
        "smoke": args.smoke,
        "seed": SEED,
        "times_s": {"t_h2d": t_h2d, "t_compute": t_comp, "t_d2h": t_d2h,
                    "t_e2e": t_e2e},
        "medians_s": {k: float(np.median(v))
                      for k, v in (("t_h2d", t_h2d), ("t_compute", t_comp),
                                   ("t_d2h", t_d2h), ("t_e2e", t_e2e))},
        "warmup_s": warmup_s,
        "checksums": checksums(args.bench, data, host_out),
        "versions": versions,
        "extra": extra,
        "telemetry": {"pre": telem_pre, "post": telem_post},
        "governor": gov,
        "tf32": "off",
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{args.variant} {args.bench} {args.dtype} "
          f"mediana compute={result['medians_s']['t_compute'] * 1000:.2f} ms "
          f"e2e={result['medians_s']['t_e2e'] * 1000:.2f} ms "
          f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
