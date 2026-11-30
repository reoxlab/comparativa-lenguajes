#!/usr/bin/env python3
"""Pata CPU de la fase GPU (plan 04-benchmarks-gpu-plan.md).

NumPy/SciPy en el ambiente A (intel-python, MKL) o B (stock-311,
OpenBLAS), con los MISMOS datos y tamanos que la pata GPU:
matmul 6000, solve 5000, eigh 3000, svd 3000x2000 (smoke: 2000, 2000,
1000, 1000x800). FP32 como campana principal; FP64 como referencia
para checksums (mismos tamanos y datos que la v2).

Sin transferencias: se reporta t_compute y t_e2e = t_compute.
Hilos fijados a nucleos fisicos por el driver (como la v2).
1 warmup fuera del reloj; gc.collect() entre repeticiones.

Uso:
  conda run -n intel-python python bench_cpu_leg.py --bench matmul \\
      --variant cpu-A --dtype float32 --reps 7 [--smoke] \\
      --data-dir datos --out out.json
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


def load_data(data_dir, bench, tag, dtype):
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    out = {}
    for fname, meta in manifest["files"].items():
        if meta["bench"] != bench or meta["tag"] != tag:
            continue
        if meta["dtype"] != ("f32" if dtype == np.float32 else "f64"):
            continue
        out[meta["key"]] = np.fromfile(
            os.path.join(data_dir, fname),
            dtype=dtype).reshape(meta["shape"])
    return out


def checksums(bench, data, out):
    if bench == "matmul":
        c = np.asarray(out, dtype=np.float64)
        return {"sum": float(np.sum(c)), "fro_norm": float(np.linalg.norm(c))}
    if bench == "solve":
        x = np.asarray(out, dtype=np.float64)
        a = np.asarray(data["A"], dtype=np.float64)
        b = np.asarray(data["b"], dtype=np.float64)
        resid = float(np.linalg.norm(a @ x - b)
                      / (np.linalg.norm(a) * np.linalg.norm(x)))
        return {"x_l2": float(np.linalg.norm(x)), "residual_rel": resid}
    if bench == "eigh":
        w, v = out
        w = np.asarray(w, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        n = v.shape[0]
        orth = float(np.linalg.norm(v.T @ v - np.eye(n)) / np.sqrt(n))
        return {"eig_l2": float(np.linalg.norm(w)),
                "eig_min": float(w[0]), "eig_max": float(w[-1]),
                "orthogonality": orth}
    if bench == "svd":
        s = np.asarray(out[1], dtype=np.float64)
        return {"svals_l2": float(np.linalg.norm(s)),
                "svals_sum": float(np.sum(s))}
    raise ValueError(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=BENCHES, required=True)
    ap.add_argument("--variant", choices=("cpu-A", "cpu-B"), required=True)
    ap.add_argument("--dtype", choices=("float32", "float64"),
                    default="float32")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import scipy  # noqa: F401  (registra versiones; scipy presente en A y B)
    dtype = DTYPES[args.dtype]
    tag = "smoke" if args.smoke else "camp"
    data = load_data(args.data_dir, args.bench, tag, dtype)
    if not data:
        print(f"ERROR: sin datos para {args.bench}/{tag}/{args.dtype}",
              file=sys.stderr)
        return 2

    fns = {
        "matmul": lambda d: d["A"] @ d["B"],
        "solve": lambda d: np.linalg.solve(d["A"], d["b"]),
        "eigh": lambda d: np.linalg.eigh(d["A"]),
        "svd": lambda d: np.linalg.svd(d["A"], full_matrices=False),
    }
    fn = fns[args.bench]
    t_w0 = time.perf_counter()
    out = fn(data)  # warmup: arranca pools de hilos, calienta paginas
    warmup_s = time.perf_counter() - t_w0

    times = []
    for _ in range(args.reps):
        gc.collect()
        t0 = time.perf_counter()
        out = fn(data)
        times.append(time.perf_counter() - t0)

    import platform
    gov = None
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            gov = f.read().strip()
    except Exception:
        pass
    threads = {k: os.environ.get(k) for k in
               ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}
    try:
        show_config = np.show_config(mode="dicts")
        blas = show_config.get("Build Dependencies", {}).get("blas", {})
    except Exception:
        blas = {}
    result = {
        "machine": platform.node(),
        "bench": args.bench,
        "variant": args.variant,
        "dtype": args.dtype,
        "size": {k: list(v.shape) for k, v in data.items()},
        "reps": args.reps,
        "smoke": args.smoke,
        "seed": SEED,
        "times_s": {"t_h2d": None, "t_compute": times, "t_d2h": None,
                    "t_e2e": list(times)},
        "medians_s": {"t_h2d": None, "t_compute": float(np.median(times)),
                      "t_d2h": None, "t_e2e": float(np.median(times))},
        "warmup_s": warmup_s,
        "checksums": checksums(args.bench, data, out),
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "blas": blas},
        "extra": {"threads_env": threads},
        "telemetry": {"pre": None, "post": None},
        "governor": gov,
        "tf32": "n/a",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{args.variant} {args.bench} {args.dtype} "
          f"mediana compute={result['medians_s']['t_compute'] * 1000:.2f} ms "
          f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
