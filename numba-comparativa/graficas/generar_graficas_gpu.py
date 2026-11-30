#!/usr/bin/env python3
"""Fase GPU: tabla_resultados_gpu.md + graficas gpu-*.png.

Lee resultados/gpu/analisis_gpu.json (mediana de 7 reps, speedups con
IC 95% bootstrap, 10 000 remuestreos, semilla 12345) y produce la tabla
y 6 PNGs en graficas/, mismo estilo que generar_graficas_v2.py
(matplotlib 3.8.2, colores Magi #4C72B0 / HAL #DD8452).
Corre con IA-Lab (/opt/conda/envs/IA-Lab/bin/python).
Speedup(x vs ref) = med(ref)/med(x); >1 = x mas rapido.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/reox/reoxlab/ReoxLab/Notas/Proyectos/numba-comparativa")
RES = BASE / "resultados" / "gpu"
OUT = BASE / "graficas"
A = json.loads((RES / "analisis_gpu.json").read_text())

BENCHES = ["matmul", "solve", "eigh", "svd"]
SIZES = {"matmul": "matmul 6000x6000", "solve": "solve 5000x5000",
         "eigh": "eigh 3000x3000", "svd": "svd 3000x2000"}
VARIANTS = ["jax", "cupy", "cpp"]
VLAB = {"jax": "JAX", "cupy": "CuPy", "cpp": "C++"}
C_MAGI, C_HAL = "#4C72B0", "#DD8452"


def row(machine, bench, dtype, variant):
    for r in A["tables"].get(f"{machine}|{bench}|{dtype}", []):
        if r["variant"] == variant:
            return r
    return None


def fmt_sp(r, mkey, tag):
    v = r.get(f"speedup_{mkey}_vs_{tag}")
    if v is None:
        return "ref" if r["variant"] in ("cpu-A", "cpu-B") else "—"
    lo, hi = r[f"speedup_{mkey}_ci95_vs_{tag}"]
    cls = r[f"speedup_{mkey}_class_vs_{tag}"]
    mark = "" if cls == "empate" else (" *" if cls == "gana" else " †")
    return f"{v:.2f}x [{lo:.2f}, {hi:.2f}]{mark}"


# ---------------------------------------------------------------- tabla
lines = [
    "# Tabla de resultados GPU — JAX vs CuPy vs C++ cuBLAS/cuSOLVER (y CPU vs GPU)",
    "",
    "Mediana de **7 repeticiones** (ms), semilla 12345. Speedup = cociente de medianas con **IC 95% por bootstrap** "
    "(10 000 remuestreos, semilla 12345). FP32 con TF32 desactivado en JAX/CuPy/C++; subcampana FP64 en matmul y solve. "
    "En CPU no hay transferencias: compute = E2E.",
    "",
    "Definiciones: **GPU vs CPU-A** = med(CPU-A)/med(GPU), >1 = GPU mas rapida. **GPU vs CPU-B** = med(CPU-B)/med(GPU). "
    "**JAX vs CuPy** = med(CuPy)/med(JAX), >1 = JAX mas rapido; analogo JAX vs C++ y CuPy vs C++. "
    "**FP64 vs FP32** = med(FP64)/med(FP32), >1 = FP64 mas lento.",
    "",
    "Empate tecnico: diferencia < 3% o IC 95% que incluye 1.0. En las columnas de speedup, `*` = diferencia "
    "significativa a favor de la GPU (o del primer termino de la pareja), `†` = significativa a favor de la CPU "
    "(o del segundo termino); sin marca = empate tecnico.",
    "",
    "Maquinas: **Magi** = i7-7700 4C/8T, 30 GB RAM, GTX 1070 8 GB (Pascal, CC 6.1), driver 580.178.04, CUDA 12.9.2. "
    "**HAL** = i5-11260H 6C/12T, 18 GB RAM, RTX 3050 Laptop 4 GB — **GPU excluida por VRAM defectuosa** "
    "(ver 04-benchmarks-gpu-plan.md); HAL aporta solo su pata CPU. No se comparan cifras absolutas entre Magi y HAL.",
    "",
    "Ambientes: **JAX/CuPy** = conda `jax-gpu` (Python 3.12.16, JAX 0.12.1, CuPy 14.2.0); **C++** = cuBLAS/cuSOLVER "
    "(nvcc 12.9.86, `-arch=sm_61`, `CUBLAS_DEFAULT_MATH`); **CPU-A** = `intel-python` (Python 3.11.11, MKL 2025.3.1); "
    "**CPU-B** = `stock-311` (Python 3.11.11, OpenBLAS). Hilos CPU fijados a nucleos fisicos (4 Magi, 6 HAL).",
    "",
]

for machine, mlabel in (("magi", "Magi (GTX 1070)"), ("hal-9000", "HAL (solo pata CPU)")):
    for dtype in ("float32", "float64"):
        lines += [f"## {mlabel} — {dtype}", "",
                  "### Medianas (ms)",
                  "",
                  "| Carga | Variante | compute | e2e | H2D | D2H | transf. % e2e |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for bench in BENCHES:
            for variant in (VARIANTS + ["cpu-A", "cpu-B"] if machine == "magi"
                            else ["cpu-A", "cpu-B"]):
                r = row(machine, bench, dtype, variant)
                if r is None:
                    continue
                h2d = f"{r['h2d_ms']:.2f}" if r["h2d_ms"] is not None else "—"
                d2h = f"{r['d2h_ms']:.2f}" if r["d2h_ms"] is not None else "—"
                tsh = (f"{100 * r['transfer_share']:.1f}%"
                       if r["h2d_ms"] is not None else "—")
                lines.append(f"| {SIZES[bench]} | {VLAB.get(variant, variant)} | "
                             f"{r['compute_ms']:.2f} | {r['e2e_ms']:.2f} | {h2d} | {d2h} | {tsh} |")
        if machine == "hal-9000":
            lines += ["",
                      "### Speedups CPU-B vs CPU-A con IC 95% (computo puro = E2E en CPU)",
                      "",
                      "| Carga | CPU-B vs CPU-A |",
                      "|---|---|",
                      ]
            for bench in BENCHES:
                r = row(machine, bench, dtype, "cpu-B")
                if r is None:
                    continue
                lines.append(f"| {SIZES[bench]} | {fmt_sp(r, 'compute', 'cpuA')} |")
            lines += [""]
            continue
        lines += ["",
                  "### Speedups con IC 95% (computo puro)",
                  "",
                  "| Carga | Variante | vs CPU-A | vs CPU-B |",
                  "|---|---|---|---|"]
        for bench in BENCHES:
            for variant in VARIANTS:
                r = row(machine, bench, dtype, variant)
                if r is None:
                    continue
                lines.append(f"| {SIZES[bench]} | {VLAB[variant]} | "
                             f"{fmt_sp(r, 'compute', 'cpuA')} | {fmt_sp(r, 'compute', 'cpuB')} |")
        lines += ["",
                  "### Speedups con IC 95% (extremo a extremo, con transferencias)",
                  "",
                  "| Carga | Variante | vs CPU-A | vs CPU-B |",
                  "|---|---|---|---|"]
        for bench in BENCHES:
            for variant in VARIANTS:
                r = row(machine, bench, dtype, variant)
                if r is None:
                    continue
                lines.append(f"| {SIZES[bench]} | {VLAB[variant]} | "
                             f"{fmt_sp(r, 'e2e', 'cpuA')} | {fmt_sp(r, 'e2e', 'cpuB')} |")
        lines += [""]

lines += [
    "## JAX vs CuPy vs C++ (ratio med(segundo)/med(primero); >1 = el primero mas rapido)",
    "",
    "| Carga (FP32, Magi) | Comparacion | Computo | E2E |",
    "|---|---|---|---|",
]
for bench in BENCHES:
    # agrupar compute/e2e por comparacion
    comp = {}
    for e in A["speedups"].get(f"magi|{bench}|float32", []):
        if e["metric"] in ("compute", "e2e"):
            comp.setdefault(e["comparison"], {})[e["metric"]] = e

    def cell(e):
        if e is None:
            return "—"
        lo, hi = e["ci95"]
        mark = "" if e["class"] == "empate" else (" *" if e["class"] == "gana" else " †")
        return f"{e['ratio']:.2f}x [{lo:.2f}, {hi:.2f}]{mark}"
    for c in ("jax_vs_cupy", "jax_vs_cpp", "cupy_vs_cpp"):
        if c in comp:
            lines.append(f"| {SIZES[bench]} | {c} | {cell(comp[c].get('compute'))} | "
                         f"{cell(comp[c].get('e2e'))} |")
lines += ["",
          "Caveat SVD en C++: cuSOLVER `gesvd` (QR) frente a `gesdd` (divide y venceras) en JAX/CuPy/NumPy — "
          "los valores singulares coinciden dentro de tolerancia, pero los tiempos de SVD entre C++ y el resto "
          "no comparan el mismo algoritmo. Ademas el D2H de C++ en svd solo transfiere los valores singulares S "
          "(2000 flotantes, 0.02 ms) mientras JAX/CuPy transfieren U+S+Vt (~40 MB: U 24 MB + Vt 16 MB + S 8 KB): el E2E de svd en C++ no es "
          "comparable en transferencias; el contraste E2E valido en svd es JAX vs CuPy.",
          "",
          "## FP64 vs FP32 (ratio med(FP64)/med(FP32); >1 = FP64 mas lento)",
          "",
          "| Maquina | Carga | Variante | Computo | E2E |",
          "|---|---|---|---|---|",
          ]
for key in sorted(A["fp64_vs_fp32"]):
    machine, bench, variant = key.split("|")
    cells = {}
    for e in A["fp64_vs_fp32"][key]:
        lo, hi = e["ci95"]
        cells[e["metric"]] = f"{e['ratio']:.2f}x [{lo:.2f}, {hi:.2f}] ({e['class']})"
    lines.append(f"| {machine} | {SIZES[bench]} | {VLAB.get(variant, variant)} | "
                 f"{cells.get('compute', '—')} | {cells.get('e2e', '—')} |")
lines += ["",
          "## Verificacion numerica (checksums)",
          "",
          f"**{A['checksum_fails']} fallos de checksum en 46 registros de campana** (tolerancia FP32 1e-4, FP64 1e-11, "
          "referencia CPU-A FP64). Maximo error relativo en campana: "
          f"{max(c['rel_err'] for c in A['checksum_checks']):.2e}. El aviso del smoke de Magi (JAX svd FP32 con "
          "error relativo 8.89e-05, al limite de la tolerancia) **no se reprodujo** en campana: JAX svd FP32 a "
          "3000x2000 dio 2.77e-07, igual que CuPy y C++ (2.77e-07).",
          "",
          "## Termico y outliers",
          "",
          "- **Magi (GTX 1070)**: temperatura pre/post por carga en `resultados/gpu/analisis_gpu.json` (`thermal`); "
          "en svd 40 °C pre -> 53 °C post, sin throttling (relojes SM 1847 MHz post).",
          "- **t_compute sin outliers (solo variantes GPU)**: CV maxima 0.047 en campana GPU de Magi (solve CuPy/JAX, repeticion 1 a 1.09-1.11x "
          "de la mediana); max/med <= 1.11 en t_compute. La dispersion esta solo en las transferencias y es "
          "siempre la primera repeticion: C++ matmul D2H rep 1 a 2.70x de la mediana (CV 0.52), C++ eigh D2H "
          "rep 1 a 2.71x (CV 0.51), JAX/CuPy solve D2H rep 1 a 1.31-1.56x. Ninguna mueve medianas ni IQR. En CPU la dispersion es mayor (SVD CPU-A CV 0.087, eigh CPU-B CV 0.068, solve CPU-B FP64 max/med 1.17), por lo que esta frase vale solo para variantes GPU.",
          "",
          "## Cobertura",
          "",
          "- Magi: 32/32 JSONs GPU+CPU (4 cargas FP32 x 5 variantes + matmul/solve FP64 x 5 variantes). "
          "HAL: 14/14 JSONs de pata CPU (mismos tamanos; eigh/svd FP64 solo CPU-A, sin CPU-B). Total **46/46**, "
          "7 repeticiones por configuracion, semilla 12345.",
          "- HAL GPU excluida: 0 JSONs GPU de HAL en campana. Los JSON de smoke GPU de HAL "
          "(`/home/rixuko/gpu-benchmarks/resultados/gpu/smoke/hal-9000-*`) quedan como registro del fallo de "
          "VRAM y **no se publican**. Nota (2026-11-29): esa ruta vive en HAL, no en Magi, por lo que no es verificable desde Magi; verificada directamente en HAL ese dia: 25 JSON `hal-9000-*` en `smoke/` (6 C++, 8 CPU-A, 6 CPU-B, 5 CuPy).",
          "",
          "Generado por `codigo-gpu/analisis_gpu.py` (resultados/gpu/analisis_gpu.json) + "
          "`graficas/generar_graficas_gpu.py`. Tabla v2: `tabla_resultados_v2.md` (no modificada).",
          ]
(OUT / "tabla_resultados_gpu.md").write_text("\n".join(lines) + "\n")
print("guardada", OUT / "tabla_resultados_gpu.md")

# ---------------------------------------------------------------- graficas
plt.rcParams.update({"font.size": 10})


def grouped_bars(ax, labels, series, ylabel, title, ylim=None):
    """series: lista de (etiqueta, color, [(valor, lo, hi) o None])."""
    x = np.arange(len(labels))
    n = len(series)
    w = 0.8 / n
    for j, (lab, col, vals) in enumerate(series):
        v = np.array([p[0] if p else np.nan for p in vals], float)
        lo = np.array([p[1] if p else np.nan for p in vals], float)
        hi = np.array([p[2] if p else np.nan for p in vals], float)
        err = [np.where(np.isnan(v), 0, v - lo), np.where(np.isnan(v), 0, hi - v)]
        ax.bar(x + (j - (n - 1) / 2) * w, v, w, yerr=err, capsize=3,
               label=lab, color=col)
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    if ylim:
        ax.set_ylim(*ylim)


def sp_triplet(r, mkey, tag):
    v = r.get(f"speedup_{mkey}_vs_{tag}")
    if v is None:
        return None
    lo, hi = r[f"speedup_{mkey}_ci95_vs_{tag}"]
    return (v, lo, hi)


LBL = [SIZES[b] for b in BENCHES]
COLS = {"jax": "#4C72B0", "cupy": "#DD8452", "cpp": "#55A868"}

# 1. Speedup GPU vs CPU-A, computo puro (FP32, Magi)
fig, ax = plt.subplots(figsize=(15, 6))
series = []
for v in VARIANTS:
    vals = [sp_triplet(row("magi", b, "float32", v), "compute", "cpuA") for b in BENCHES]
    series.append((VLAB[v], COLS[v], vals))
grouped_bars(ax, LBL, series, "Speedup vs CPU-A (>1 = GPU mas rapida)",
             "GPU vs CPU (MKL): speedup en computo puro, FP32, Magi GTX 1070 — mediana de 7 reps, IC 95%",
             ylim=(0, 12))
fig.tight_layout(); fig.savefig(OUT / "gpu-speedup-compute.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-speedup-compute.png")

# 2. Speedup GPU vs CPU-A, extremo a extremo (FP32, Magi)
fig, ax = plt.subplots(figsize=(15, 6))
series = []
for v in VARIANTS:
    vals = [sp_triplet(row("magi", b, "float32", v), "e2e", "cpuA") for b in BENCHES]
    series.append((VLAB[v], COLS[v], vals))
grouped_bars(ax, LBL, series, "Speedup vs CPU-A (>1 = GPU mas rapida)",
             "GPU vs CPU (MKL): speedup extremo a extremo (con transferencias), FP32, Magi GTX 1070 — mediana de 7 reps, IC 95%",
             ylim=(0, 10))
fig.tight_layout(); fig.savefig(OUT / "gpu-speedup-e2e.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-speedup-e2e.png")

# 3. E2E vs computo puro: cuanto se pierde por transferencias
fig, ax = plt.subplots(figsize=(15, 6))
series = []
for v in VARIANTS:
    vals = []
    for b in BENCHES:
        r = row("magi", b, "float32", v)
        vals.append((r["e2e_over_compute"], r["e2e_over_compute"], r["e2e_over_compute"]))
    series.append((VLAB[v] + " (E2E/compute)", COLS[v], vals))
grouped_bars(ax, LBL, series, "E2E / computo puro (1.0 = sin costo de transferencia)",
             "Costo de transferencia: E2E dividido por computo puro, FP32, Magi GTX 1070 (mediana de 7 reps)",
             ylim=(0, 2.3))
fig.tight_layout(); fig.savefig(OUT / "gpu-e2e-vs-compute.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-e2e-vs-compute.png")

# 4. JAX vs CuPy vs C++: medianas de computo normalizadas a C++ = 1
fig, ax = plt.subplots(figsize=(15, 6))
series = []
for v in VARIANTS:
    vals = []
    for b in BENCHES:
        r = row("magi", b, "float32", v)
        rc = row("magi", b, "float32", "cpp")
        vals.append((rc["compute_ms"] / r["compute_ms"],
                     rc["compute_ms"] / r["compute_ms"],
                     rc["compute_ms"] / r["compute_ms"]))
    series.append((VLAB[v] + " (C++ = 1)", COLS[v], vals))
grouped_bars(ax, LBL, series, "Tiempo C++ / tiempo variante (>1 = variante mas rapida que C++)",
             "Envoltorios GPU: computo puro relativo a C++ cuBLAS/cuSOLVER, FP32, Magi GTX 1070",
             ylim=(0, 1.3))
fig.tight_layout(); fig.savefig(OUT / "gpu-envoltorios.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-envoltorios.png")

# 5. FP64 vs FP32: cuanto mas lenta es FP64 (ratio de medianas compute)
fig, ax = plt.subplots(figsize=(15, 6))
labels5 = ["matmul", "solve"]
series = []
for v in VARIANTS + ["cpu-A", "cpu-B"]:
    vals = []
    for b in labels5:
        ent = [e for e in A["fp64_vs_fp32"].get(f"magi|{b}|{v}", [])
               if e["metric"] == "compute"]
        if ent:
            e = ent[0]
            vals.append((e["ratio"], e["ci95"][0], e["ci95"][1]))
        else:
            vals.append(None)
    series.append((VLAB.get(v, v),
                   COLS.get(v, "#C44E52" if v == "cpu-A" else "#8172B3"), vals))
grouped_bars(ax, [SIZES[b] for b in labels5], series,
             "med(FP64) / med(FP32) en computo puro (>1 = FP64 mas lenta)",
             "Costo de FP64 frente a FP32 en computo puro, Magi (GTX 1070 Pascal 1/32) — mediana de 7 reps, IC 95%",
             ylim=(0, 26))
fig.tight_layout(); fig.savefig(OUT / "gpu-fp64-vs-fp32.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-fp64-vs-fp32.png")

# 6. Transferencias apiladas H2D + compute + D2H (ms, FP32, Magi)
fig, ax = plt.subplots(figsize=(15, 6))
labels6 = []
for b in BENCHES:
    for v in VARIANTS:
        labels6.append(f"{SIZES[b]}\n{VLAB[v]}")
x = np.arange(len(labels6))
h2d = np.array([row("magi", b, "float32", v)["h2d_ms"] for b in BENCHES for v in VARIANTS])
comp = np.array([row("magi", b, "float32", v)["compute_ms"] for b in BENCHES for v in VARIANTS])
d2h = np.array([row("magi", b, "float32", v)["d2h_ms"] for b in BENCHES for v in VARIANTS])
ax.bar(x, h2d, 0.6, label="H2D", color="#DD8452")
ax.bar(x, comp, 0.6, bottom=h2d, label="computo puro", color="#4C72B0")
ax.bar(x, d2h, 0.6, bottom=h2d + comp, label="D2H", color="#55A868")
ax.set_ylabel("Tiempo (ms, mediana de 7 reps)")
ax.set_title("Desglose E2E: H2D + computo puro + D2H, FP32, Magi GTX 1070 (JAX devuelve lento: D2H matmul 73.97 ms)")
ax.set_xticks(x)
ax.set_xticklabels(labels6, rotation=28, ha="right", fontsize=9)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "gpu-transferencias.png", dpi=150); plt.close(fig)
print("guardada", OUT / "gpu-transferencias.png")
print("OK")
