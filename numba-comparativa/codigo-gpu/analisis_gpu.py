#!/usr/bin/env python3
"""Analisis completo de la campana GPU (plan 04-benchmarks-gpu-plan.md).

Lee los JSON de resultados/gpu/campaign/ (magi-* y hal-9000-*),
verifica checksums contra la referencia CPU-A float64 y escribe
resultados/gpu/analisis_gpu.json + resultados/gpu/resumen_gpu.md.

Estadistica (igual que v2, codigo/analisis_v2.py):
- por carga/variante/maquina/metrica (t_compute, t_e2e, t_h2d, t_d2h):
  mediana, Q1, Q3, IQR, minimo, maximo, media, stdev (ddof=1), CV.
- speedup = cociente de medianas con IC 95% por bootstrap
  (10 000 remuestreos, semilla 12345). Empate tecnico si la
  diferencia es < 3% o el IC 95% incluye 1.0.
- comparaciones: GPU vs CPU-A y vs CPU-B (computo puro y E2E),
  CPU-B vs CPU-A, JAX vs CuPy vs C++ entre si, FP64 vs FP32.

Uso: python3 analisis_gpu.py [--dir DIR]
Corre con IA-Lab (/opt/conda/envs/IA-Lab/bin/python) o cualquier
python con numpy. NO tocar intel-python.
"""
import argparse
import json
import os

import numpy as np

CHECK_KEY = {"matmul": "fro_norm", "solve": "x_l2",
             "eigh": "eig_l2", "svd": "svals_l2"}
TOL = {"float32": 1e-4, "float64": 1e-11}
BENCH_ORDER = ["matmul", "solve", "eigh", "svd"]
SIZES = {"matmul": "6000x6000", "solve": "5000x5000",
         "eigh": "3000x3000", "svd": "3000x2000"}
VARIANT_LABEL = {"jax": "JAX", "cupy": "CuPy", "cpp": "C++ cuBLAS/cuSOLVER",
                 "cpu-A": "CPU-A (MKL)", "cpu-B": "CPU-B (OpenBLAS)"}
GPU_VARIANTS = ("jax", "cupy", "cpp")
NBOOT = 10000
SEED = 12345
RNG = np.random.default_rng(SEED)


def stats_ms(xs):
    """Estadistica descriptiva completa (entrada en segundos, salida en ms)."""
    a = np.asarray(xs, float) * 1000.0
    q1, q3 = np.percentile(a, [25, 75])
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return {"n": len(a), "median": float(np.median(a)),
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "min": float(a.min()), "max": float(a.max()),
            "mean": mean, "stdev": sd,
            "cv": float(sd / mean) if mean else 0.0,
            "max_over_med": float(a.max() / np.median(a))}


def boot_ci(ref, var, nboot=NBOOT):
    """IC 95% del cociente de medianas med(ref)/med(var) por bootstrap."""
    ref = np.asarray(ref, float)
    var = np.asarray(var, float)
    med = float(np.median(ref) / np.median(var))
    bx = RNG.choice(ref, size=(nboot, len(ref)), replace=True)
    by = RNG.choice(var, size=(nboot, len(var)), replace=True)
    ratios = np.median(bx, axis=1) / np.median(by, axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return med, float(lo), float(hi)


def classify(ratio, lo, hi):
    """Empate tecnico si |ratio-1| < 3% o el IC 95% incluye 1.0."""
    if abs(ratio - 1.0) < 0.03 or (lo <= 1.0 <= hi):
        return "empate"
    return "gana" if ratio > 1 else "pierde"


def classify_slowdown(ratio, lo, hi):
    """Para FP64 vs FP32 (ratio = med(fp64)/med(fp32), >1 = FP64 mas lento)."""
    if abs(ratio - 1.0) < 0.03 or (lo <= 1.0 <= hi):
        return "empate"
    return "mas_lento" if ratio > 1 else "mas_rapido"


def gpu_temp(telemetry):
    """Temperatura GPU (2.o campo del string nvidia-smi) o None."""
    if not telemetry:
        return None
    try:
        return float(str(telemetry).split(",")[1].strip())
    except (IndexError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    proj = os.path.dirname(here)
    camp_dir = args.dir or os.path.join(proj, "resultados", "gpu", "campaign")
    out_dir = os.path.join(proj, "resultados", "gpu")

    recs = {}
    for fn in sorted(os.listdir(camp_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(camp_dir, fn)) as f:
            r = json.load(f)
        recs[(r["machine"], r["bench"], r["dtype"], r["variant"])] = r
    machines = sorted({k[0] for k in recs})
    print(f"registros: {len(recs)} | maquinas: {machines}")

    # ---- verificacion de checksums vs CPU-A float64 ----
    fails = []
    check_rows = []
    for (machine, bench, dtype, variant), r in sorted(recs.items()):
        ref = recs.get((machine, bench, "float64", "cpu-A"))
        if ref is None:
            continue
        key = CHECK_KEY[bench]
        val = r["checksums"].get(key)
        ref_val = ref["checksums"][key]
        if val is None or ref_val in (0, None):
            continue
        rel = abs(val - ref_val) / abs(ref_val)
        tol = TOL[dtype]
        ok = rel <= tol
        if not ok:
            fails.append((machine, bench, dtype, variant, rel, tol))
        check_rows.append({"machine": machine, "bench": bench, "dtype": dtype,
                           "variant": variant, "rel_err": rel,
                           "tol": tol, "ok": ok})
    print(f"checksums fuera de tolerancia: {len(fails)}")
    for f in fails:
        print("  FALLO:", f)

    # ---- estadistica descriptiva completa ----
    stats = {}
    for key, r in sorted(recs.items()):
        machine, bench, dtype, variant = key
        entry = {}
        for metric in ("t_compute", "t_e2e", "t_h2d", "t_d2h"):
            vals = r["times_s"].get(metric)
            if vals:
                entry[metric] = stats_ms(vals)
        stats["|".join(key)] = entry

    # ---- tablas por (maquina, carga, dtype) ----
    tables = {}
    for machine in machines:
        for bench in BENCH_ORDER:
            for dtype in ("float32", "float64"):
                rows = []
                refA = recs.get((machine, bench, dtype, "cpu-A"))
                refB = recs.get((machine, bench, dtype, "cpu-B"))
                for variant in ("jax", "cupy", "cpp", "cpu-A", "cpu-B"):
                    r = recs.get((machine, bench, dtype, variant))
                    if r is None:
                        continue
                    sc = stats[f"{machine}|{bench}|{dtype}|{variant}"]["t_compute"]
                    se = stats[f"{machine}|{bench}|{dtype}|{variant}"]["t_e2e"]
                    row = {"variant": variant,
                           "compute_ms": sc["median"],
                           "compute_iqr_ms": sc["iqr"],
                           "compute_min_ms": sc["min"],
                           "compute_max_ms": sc["max"],
                           "compute_mean_ms": sc["mean"],
                           "compute_stdev_ms": sc["stdev"],
                           "compute_cv": sc["cv"],
                           "e2e_ms": se["median"],
                           "e2e_iqr_ms": se["iqr"],
                           "e2e_min_ms": se["min"],
                           "e2e_max_ms": se["max"],
                           "e2e_mean_ms": se["mean"],
                           "e2e_stdev_ms": se["stdev"],
                           "e2e_cv": se["cv"]}
                    h2d = r["medians_s"].get("t_h2d")
                    d2h = r["medians_s"].get("t_d2h")
                    if h2d is not None and d2h is not None:
                        row["h2d_ms"] = h2d * 1000
                        row["d2h_ms"] = d2h * 1000
                        row["transfer_share"] = (h2d + d2h) / (se["median"] / 1000.0)
                        row["e2e_over_compute"] = se["median"] / sc["median"]
                    else:
                        row["h2d_ms"] = None
                        row["d2h_ms"] = None
                        row["transfer_share"] = 0.0
                        row["e2e_over_compute"] = 1.0
                    for ref, tag in ((refA, "cpuA"), (refB, "cpuB")):
                        if ref is not None and variant not in ("cpu-A", "cpu-B"):
                            for metric, mkey in (("t_compute", "compute"),
                                                 ("t_e2e", "e2e")):
                                med_r, lo, hi = boot_ci(ref["times_s"][metric],
                                                        r["times_s"][metric])
                                row[f"speedup_{mkey}_vs_{tag}"] = med_r
                                row[f"speedup_{mkey}_ci95_vs_{tag}"] = [lo, hi]
                                row[f"speedup_{mkey}_class_vs_{tag}"] = classify(med_r, lo, hi)
                    if refA is not None and variant == "cpu-B":
                        for metric, mkey in (("t_compute", "compute"),
                                             ("t_e2e", "e2e")):
                            med_r, lo, hi = boot_ci(refA["times_s"][metric],
                                                    r["times_s"][metric])
                            row[f"speedup_{mkey}_vs_cpuA"] = med_r
                            row[f"speedup_{mkey}_ci95_vs_cpuA"] = [lo, hi]
                            row[f"speedup_{mkey}_class_vs_cpuA"] = classify(med_r, lo, hi)
                    rows.append(row)
                if rows:
                    tables[f"{machine}|{bench}|{dtype}"] = rows

    # ---- speedups entre envoltorios GPU (JAX vs CuPy vs C++) ----
    # ratio = med(segundo)/med(primero); >1 = el primero mas rapido.
    speedups = {}
    for machine in machines:
        for bench in BENCH_ORDER:
            for dtype in ("float32", "float64"):
                key = f"{machine}|{bench}|{dtype}"
                rows = {}
                for variant in GPU_VARIANTS:
                    r = recs.get((machine, bench, dtype, variant))
                    if r is not None:
                        rows[variant] = r
                if len(rows) < 2:
                    continue
                entries = []
                for a, b in (("jax", "cupy"), ("jax", "cpp"), ("cupy", "cpp")):
                    if a not in rows or b not in rows:
                        continue
                    for metric, mkey in (("t_compute", "compute"),
                                         ("t_e2e", "e2e")):
                        med_r, lo, hi = boot_ci(rows[b]["times_s"][metric],
                                                rows[a]["times_s"][metric])
                        entries.append({"comparison": f"{a}_vs_{b}",
                                        "metric": mkey,
                                        "ratio": med_r, "ci95": [lo, hi],
                                        "class": classify(med_r, lo, hi)})
                # D2H: JAX frente a CuPy y C++ (mediana D2H; >1 = JAX mas lento)
                for other in ("cupy", "cpp"):
                    if "jax" in rows and other in rows:
                        med_r, lo, hi = boot_ci(rows["jax"]["times_s"]["t_d2h"],
                                                rows[other]["times_s"]["t_d2h"])
                        entries.append({"comparison": f"d2h_jax_vs_{other}",
                                        "metric": "d2h",
                                        "ratio": med_r, "ci95": [lo, hi],
                                        "class": ("empate" if abs(med_r - 1.0) < 0.03
                                                  or lo <= 1.0 <= hi
                                                  else ("mas_lento" if med_r > 1
                                                        else "mas_rapido"))})
                speedups[key] = entries

    # ---- FP64 vs FP32 por variante (ratio med(fp64)/med(fp32)) ----
    fp64_vs_fp32 = {}
    for machine in machines:
        for bench in ("matmul", "solve"):
            for variant in ("jax", "cupy", "cpp", "cpu-A", "cpu-B"):
                r64 = recs.get((machine, bench, "float64", variant))
                r32 = recs.get((machine, bench, "float32", variant))
                if r64 is None or r32 is None:
                    continue
                entries = []
                for metric, mkey in (("t_compute", "compute"),
                                     ("t_e2e", "e2e")):
                    med_r, lo, hi = boot_ci(r64["times_s"][metric],
                                            r32["times_s"][metric])
                    entries.append({"metric": mkey, "ratio": med_r,
                                    "ci95": [lo, hi],
                                    "class": classify_slowdown(med_r, lo, hi)})
                fp64_vs_fp32[f"{machine}|{bench}|{variant}"] = entries

    # ---- termico GPU (telemetria nvidia-smi pre/post) ----
    thermal = {}
    for (machine, bench, dtype, variant), r in sorted(recs.items()):
        tel = r.get("telemetry") or {}
        t_pre = gpu_temp(tel.get("pre"))
        t_post = gpu_temp(tel.get("post"))
        if t_pre is None and t_post is None:
            continue
        thermal[f"{machine}|{bench}|{dtype}|{variant}"] = {
            "temp_pre_c": t_pre, "temp_post_c": t_post}

    analysis = {"machines": machines,
                "meta": {"n_records": len(recs), "reps": 7, "seed": SEED,
                         "nboot": NBOOT,
                         "method": "mediana de 7 reps; speedup = cociente de "
                                   "medianas con IC 95% por bootstrap "
                                   f"({NBOOT} remuestreos, semilla {SEED}); "
                                   "empate tecnico si |ratio-1| < 3% o el IC "
                                   "incluye 1.0"},
                "checksum_checks": check_rows,
                "checksum_fails": len(fails),
                "stats": stats,
                "tables": tables,
                "speedups": speedups,
                "fp64_vs_fp32": fp64_vs_fp32,
                "thermal": thermal}
    with open(os.path.join(out_dir, "analisis_gpu.json"), "w") as f:
        json.dump(analysis, f, indent=2)

    # ---- resumen markdown ----
    lines = []
    lines.append("# Resumen — fase GPU: JAX vs CuPy vs C++ cuBLAS/cuSOLVER (y CPU vs GPU)")
    lines.append("")
    lines.append("Campana completa (7 reps, semilla 12345, mediana primaria,")
    lines.append(f"IC 95% por bootstrap con {NBOOT} remuestreos, semilla {SEED}). Precision FP32")
    lines.append("con TF32 desactivado en JAX/CuPy/C++; subcampana FP64 en")
    lines.append("matmul y solve. Tiempos en ms. Speedup = cociente de medianas;")
    lines.append("empate tecnico si la diferencia es < 3% o el IC 95% incluye 1.0.")
    lines.append("")
    lines.append("> ADVERTENCIA: esta comparativa evalua plataformas")
    lines.append("> heterogeneas completas (CPU de 4/6 nucleos frente a GPU")
    lines.append("> discreta Pascal/Ampere con distinto ancho de banda,")
    lines.append("> jerarquia de memoria y bus PCIe) bajo precision")
    lines.append("> equivalente; no constituye una comparacion aislada de")
    lines.append("> librerias ni deben compararse cifras absolutas entre")
    lines.append("> Magi y HAL. Magi: i7-7700 4C/8T, 30 GB RAM, GTX 1070")
    lines.append("> 8 GB. HAL: i5-11260H 6C/12T, 18 GB RAM, RTX 3050 Laptop")
    lines.append("> 4 GB. La comparacion Magi vs HAL es a nivel de sistema,")
    lines.append("> no un duelo puro GPU contra GPU.")
    lines.append("")
    lines.append("## HAL: GPU excluida por VRAM defectuosa")
    lines.append("")
    lines.append("La RTX 3050 Laptop de HAL tiene la VRAM defectuosa")
    lines.append("(errores de bits deterministas en round-trip H2D->D2H,")
    lines.append("verificado en CuPy/JAX y en C++ CUDA puro; ver")
    lines.append("04-benchmarks-gpu-plan.md). Ningun numero GPU de HAL es")
    lines.append("fiable: HAL aporta solo su pata CPU (MKL/OpenBLAS). La")
    lines.append("comparacion GTX 1070 vs RTX 3050 queda BLOQUEADA hasta")
    lines.append("diagnostico/reparacion de la VRAM de HAL.")
    lines.append("")
    lines.append(f"## Checksums: {len(fails)} fuera de tolerancia")
    lines.append("")
    lines.append("Maximo error relativo en campana: "
                 f"{max((c['rel_err'] for c in check_rows), default=0.0):.2e} "
                 "(tolerancia FP32 1e-4, FP64 1e-11). El aviso del smoke de "
                 "Magi (JAX svd FP32 al limite, 8.89e-05) NO se reprodujo en "
                 "campana: JAX svd FP32 a 3000x2000 dio 2.77e-07, igual que "
                 "CuPy y C++.")
    lines.append("")
    for machine in machines:
        for bench in BENCH_ORDER:
            for dtype in ("float32", "float64"):
                key = f"{machine}|{bench}|{dtype}"
                rows = tables.get(key)
                if not rows:
                    continue
                lines.append(f"### {machine} — {bench} {SIZES[bench]} {dtype}")
                lines.append("")
                lines.append("| variante | compute ms | e2e ms | transf. % e2e | "
                             "speedup compute vs CPU-A | speedup e2e vs CPU-A | "
                             "speedup compute vs CPU-B | speedup e2e vs CPU-B |")
                lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
                for row in sorted(rows, key=lambda r: r["e2e_ms"]):
                    lab = VARIANT_LABEL[row["variant"]]
                    tsh = (f"{100 * row['transfer_share']:.1f}%"
                           if row["h2d_ms"] is not None else "—")

                    def fmt(mkey, tag):
                        if f"speedup_{mkey}_vs_{tag}" in row:
                            v = row[f"speedup_{mkey}_vs_{tag}"]
                            lo, hi = row[f"speedup_{mkey}_ci95_vs_{tag}"]
                            return f"{v:.2f}x [{lo:.2f}, {hi:.2f}]"
                        return "ref"
                    cm = row["compute_ms"]
                    em = row["e2e_ms"]
                    lines.append(f"| {lab} | {cm:.2f} | {em:.2f} | {tsh} | "
                                 f"{fmt('compute', 'cpuA')} | {fmt('e2e', 'cpuA')} | "
                                 f"{fmt('compute', 'cpuB')} | {fmt('e2e', 'cpuB')} |")
                lines.append("")
                if key == "magi|svd|float32":
                    lines.append("> ADVERTENCIA (SVD bimodal): la referencia CPU-A de SVD en Magi es bimodal y la mediana 2784.81 ms cae en el cluster lento (reps 1-3 ~2430 ms, reps 4-7 ~2790-2940 ms; HAL no muestra ese salto). Con el cluster rapido (~2430 ms) el speedup de computo puro seria ~2.36x, el limite inferior del IC [2.35, 2.78]: el IC ancho refleja la bimodalidad de la referencia, no dispersion de la GPU.")
                    lines.append("")
    lines.append("## JAX vs CuPy vs C++ (ratio med(segundo)/med(primero); >1 = el primero mas rapido; excepcion: las filas `d2h_*` usan la convencion inversa, med(JAX)/med(otro), >1 = JAX mas lento)")
    lines.append("")
    for key, entries in sorted(speedups.items()):
        lines.append(f"### {key}")
        lines.append("")
        lines.append("| comparacion | metrica | ratio | IC 95% | clase |")
        lines.append("|---|---|---:|---|---|")
        for e in entries:
            lo, hi = e["ci95"]
            lines.append(f"| {e['comparison']} | {e['metric']} | {e['ratio']:.2f}x | "
                         f"[{lo:.2f}, {hi:.2f}] | {e['class']} |")
        lines.append("")
    lines.append("## FP64 vs FP32 (ratio med(fp64)/med(fp32); >1 = FP64 mas lento)")
    lines.append("")
    for key, entries in sorted(fp64_vs_fp32.items()):
        cells = []
        for e in entries:
            lo, hi = e["ci95"]
            cells.append(f"{e['metric']}: {e['ratio']:.2f}x [{lo:.2f}, {hi:.2f}] ({e['class']})")
        lines.append(f"- {key}: " + "; ".join(cells))
    lines.append("")
    lines.append("Nota: el ratio FP64/FP32 en SVD CPU-A seria 0.87x (2421.67 ms / 2784.81 ms), artefacto del mismo salto bimodal de la referencia FP32; no se publica porque el analisis solo calcula ratios FP64 para matmul y solve.")
    lines.append("")
    lines.append("## Termico GPU (Magi, GTX 1070)")
    lines.append("")
    for key, t in sorted(thermal.items()):
        if key.startswith("magi"):
            lines.append(f"- {key}: {t['temp_pre_c']} °C pre -> {t['temp_post_c']} °C post")
    lines.append("")
    with open(os.path.join(out_dir, "resumen_gpu.md"), "w") as f:
        f.write("\n".join(lines))
    print("escritos: analisis_gpu.json, resumen_gpu.md en", out_dir)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
