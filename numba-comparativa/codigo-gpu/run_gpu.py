#!/usr/bin/env python3
"""Driver de la fase GPU (plan 04-benchmarks-gpu-plan.md).

- Genera los datos si faltan (gen_datos.py, semilla 12345).
- Compila bench_cublas.cu con -ccbin gcc-14 y el -arch de la GPU
  (sm_61 Magi / sm_86 HAL, detectado por nvidia-smi).
- Corre cada variante en un proceso separado, con el orden de
  variantes rotado por carga (rondas balanceadas estilo v2).
- Cooldown termico entre cargas pesadas (15 s Magi / 45 s o GPU < 55 C
  en HAL en campana; reducido en smoke).
- Verifica checksums contra la referencia CPU float64 (pata CPU) con
  las tolerancias del plan e imprime la tabla resumen.

Smoke (por defecto): 2 reps, tamanos smoke, todas las variantes en
float32 + matmul/solve en float64. Campana (--campaign): 7 reps,
tamanos de campana.

Uso:
  python run_gpu.py [--smoke|--campaign] [--out-dir DIR]
                    [--only jax|cupy|cpp|cpu-A|cpu-B] [--skip-cpu]
                    [--skip-f64] [--no-cooldown]
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

CONDA = "/opt/conda/bin/conda"
HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
BENCHES = ["matmul", "solve", "eigh", "svd"]
# float64 solo en matmul y solve (plan D1/D8)
F64_BENCHES = ["matmul", "solve"]
TOL_F32 = 1e-4
TOL_F64 = 1e-11
# checksum escalar comparable entre variantes, por carga
CHECK_KEY = {"matmul": "fro_norm", "solve": "x_l2",
             "eigh": "eig_l2", "svd": "svals_l2"}


def log(msg):
    print(msg, flush=True)


def run(cmd, env_extra=None, timeout=3600):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if env_extra:
        env.update(env_extra)
    log(f"$ {' '.join(cmd)}")
    r = subprocess.run(cmd, env=env, capture_output=True, text=True,
                       timeout=timeout)
    if r.stdout:
        print(r.stdout, end="")
    if r.stderr:
        print(r.stderr, end="", file=sys.stderr)
    return r.returncode


def gpu_info():
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap,"
                        "temperature.gpu", "--format=csv,noheader"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, None, None
    parts = [p.strip() for p in r.stdout.strip().split(",")]
    name, cc = parts[0], parts[1]
    temp = float(parts[2]) if len(parts) > 2 else None
    arch = "sm_" + cc.replace(".", "")
    return name, arch, temp


def physical_cores():
    try:
        with open("/proc/cpuinfo") as f:
            cores = {l.split(":")[1].strip() for l in f
                     if l.startswith("core id")}
        return len(cores)
    except Exception:
        return os.cpu_count() or 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", default=True)
    ap.add_argument("--campaign", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--only", choices=("jax", "cupy", "cpp", "cpu-A", "cpu-B"))
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--skip-f64", action="store_true")
    ap.add_argument("--no-cooldown", action="store_true")
    args = ap.parse_args()
    campaign = args.campaign
    reps = 7 if campaign else 2
    machine = platform.node()
    out_dir = args.out_dir or os.path.join(
        PROJ, "resultados", "gpu", "campaign" if campaign else "smoke")
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(HERE, "datos")
    manifest = os.path.join(data_dir, "manifest.json")
    if not os.path.exists(manifest):
        log("== Generando datos (semilla 12345) ==")
        rc = run([sys.executable, os.path.join(HERE, "gen_datos.py")],
                 timeout=1200)
        if rc != 0:
            return rc
    name, arch, _ = gpu_info()
    if arch is None:
        log("ERROR: nvidia-smi no ve la GPU")
        return 2
    log(f"== Maquina: {machine} | GPU: {name} | arch: {arch} | "
        f"reps: {reps} | modo: {'campaign' if campaign else 'smoke'} ==")
    is_hal = "hal" in machine.lower()
    cooldown_s = 0 if args.no_cooldown else (45 if is_hal and campaign
                                             else 15 if campaign else 5)
    phys = physical_cores()
    log(f"nucleos fisicos CPU: {phys} | cooldown: {cooldown_s}s")

    # ---- compilar C++ ----
    cpp_bin = os.path.join(HERE, "bench_cublas")
    log("== Compilando bench_cublas.cu ==")
    # g++-14 (no gcc-14): el .cu usa std::string y el enlazado con
    # gcc-14 no resuelve libstdc++ (verificado 2026-11-29).
    rc = run(["/usr/local/cuda-12.9/bin/nvcc", "-ccbin", "g++-14",
              f"-arch={arch}", "-O2", "-lcublas", "-lcusolver",
              "-o", cpp_bin, os.path.join(HERE, "bench_cublas.cu")],
             timeout=600)
    if rc != 0:
        log("ERROR: no compilo bench_cublas.cu")
        return rc

    threads_env = {"OMP_NUM_THREADS": str(phys),
                   "MKL_NUM_THREADS": str(phys),
                   "OPENBLAS_NUM_THREADS": str(phys),
                   "NUMBA_NUM_THREADS": str(phys)}
    gpu_env_base = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    results = {}

    def out_json(variant, bench, dtype):
        return os.path.join(out_dir, f"{machine}-{variant}-{bench}-"
                            f"{dtype}{'-smoke' if not campaign else ''}.json")

    def want(variant):
        return args.only is None or args.only == variant

    def run_one(variant, bench, dtype):
        out = out_json(variant, bench, dtype)
        if os.path.exists(out):
            try:
                with open(out) as f:
                    cached = json.load(f)
                log(f"(existe, se reutiliza) {out}")
                return cached
            except Exception:
                # JSON parcial de una corrida fallida: borrar y re-correr.
                log(f"(JSON corrupto, se re-corre) {out}")
                os.remove(out)
        smoke_flag = [] if campaign else ["--smoke"]
        if variant in ("jax", "cupy"):
            env = dict(gpu_env_base)
            if dtype == "float64":
                env["JAX_ENABLE_X64"] = "1"
            rc = run([CONDA, "run", "-n", "jax-gpu", "python",
                      os.path.join(HERE, "bench_gpu.py"),
                      "--bench", bench, "--variant", variant,
                      "--dtype", dtype, "--reps", str(reps),
                      *smoke_flag, "--data-dir", data_dir,
                      "--out", out], env_extra=env, timeout=3600)
        elif variant == "cpp":
            rc = run([cpp_bin, "--bench", bench, "--dtype", dtype,
                      "--reps", str(reps), *smoke_flag,
                      "--data-dir", data_dir, "--out", out], timeout=3600)
        else:
            env = dict(threads_env)
            conda_env = ("intel-python" if variant == "cpu-A"
                         else "stock-311")
            rc = run([CONDA, "run", "-n", conda_env, "python",
                      os.path.join(HERE, "bench_cpu_leg.py"),
                      "--bench", bench, "--variant", variant,
                      "--dtype", dtype, "--reps", str(reps),
                      *smoke_flag, "--data-dir", data_dir,
                      "--out", out], env_extra=env, timeout=3600)
        if rc != 0:
            log(f"FALLO: {variant} {bench} {dtype} (rc={rc})")
            return None
        with open(out) as f:
            return json.load(f)

    # Orden de variantes rotado por carga (rondas balanceadas estilo v2).
    base_order = ["jax", "cupy", "cpp", "cpu-A", "cpu-B"]
    for bi, bench in enumerate(BENCHES):
        order = base_order[bi:] + base_order[:bi]
        for variant in order:
            if args.skip_cpu and variant.startswith("cpu-"):
                continue
            if not want(variant):
                continue
            # FP32 siempre; FP64 solo matmul/solve (plan D1).
            results[(variant, bench, "float32")] = run_one(
                variant, bench, "float32")
            if bench in F64_BENCHES and not args.skip_f64:
                results[(variant, bench, "float64")] = run_one(
                    variant, bench, "float64")
        # eigh/svd no van en float64 en campana (plan D1), pero la
        # referencia CPU-A float64 hace falta para verificar checksums.
        if (bench in ("eigh", "svd") and not args.skip_cpu
                and not args.skip_f64
                and ("cpu-A", bench, "float64") not in results):
            results[("cpu-A", bench, "float64")] = run_one(
                "cpu-A", bench, "float64")
        if cooldown_s and bi < len(BENCHES) - 1:
            log(f"Cooldown {cooldown_s}s ...")
            time.sleep(cooldown_s)

    # ---- verificacion de checksums vs referencia CPU float64 ----
    log("\n== Verificacion de checksums (vs CPU-A float64, misma carga) ==")
    fails = 0
    for bench in BENCHES:
        key = CHECK_KEY[bench]
        ref = results.get(("cpu-A", bench, "float64"))
        if ref is None:
            log(f"{bench}: SIN referencia CPU-A float64 (omitido)")
            continue
        ref_val = ref["checksums"][key]
        print(f"\n{bench} (ref cpu-A f64 {key}={ref_val:.6g}):")
        print(f"  {'variante':10s} {'dtype':8s} {'compute_ms':>11s} "
              f"{'e2e_ms':>9s} {'rel_err':>10s}  veredicto")
        for (variant, b, dtype), res in sorted(results.items()):
            if b != bench or res is None:
                continue
            val = res["checksums"].get(key)
            if val is None:
                continue
            rel = abs(val - ref_val) / abs(ref_val)
            tol = TOL_F64 if dtype == "float64" else TOL_F32
            ok = rel <= tol
            if not ok:
                fails += 1
            med_c = res["medians_s"]["t_compute"]
            med_e = res["medians_s"]["t_e2e"]
            print(f"  {variant:10s} {dtype:8s} "
                  f"{med_c * 1000:11.2f} {med_e * 1000:9.2f} "
                  f"{rel:10.2e}  {'OK' if ok else 'FALLO'}")
    log(f"\n== Fin run_gpu.py | fallos de checksum: {fails} ==")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
