#!/usr/bin/env python3
"""Carbon — graficas GPU complementarias (no duplicar las 6 de Neon).

Neon ya genero en graficas/ (generar_graficas_gpu.py, 2026-11-29 20:21):
gpu-speedup-compute, gpu-speedup-e2e, gpu-e2e-vs-compute,
gpu-envoltorios, gpu-fp64-vs-fp32, gpu-transferencias + tabla_resultados_gpu.md.
Este script anade solo lo que falta para el encargo:
  1. gpu-ranking-fp32.png — tiempos absolutos (ms) computo vs e2e por carga.
  2. gpu-comparacion-bloqueada.png — duelo GTX 1070 vs RTX 3050 BLOQUEADO.
  3. gpu-cpu-mkl-vs-openblas.png — pata CPU: MKL vs OpenBLAS por carga/maquina.
Lee resultados/gpu/analisis_gpu.json (mediana de 7 reps, IC 95%
bootstrap 10000 remuestreos, semilla 12345; ver meta del JSON).
Mismo estilo que generar_graficas_v2.py: Agg, font.size 10, dpi 150.
Corre con IA-Lab (/opt/conda/envs/IA-Lab/bin/python).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

BASE = Path("/home/reox/reoxlab/ReoxLab/Notas/Proyectos/numba-comparativa")
RES = BASE / "resultados" / "gpu"
OUT = BASE / "graficas"
A = json.loads((RES / "analisis_gpu.json").read_text())

plt.rcParams.update({"font.size": 10})
C_CPP, C_CUPY, C_JAX = "#4C72B0", "#DD8452", "#55A868"
C_MKL, C_OBLAS = "#8172B3", "#C44E52"
FW = {"cpp": ("C++ cuBLAS/cuSOLVER", C_CPP), "cupy": ("CuPy", C_CUPY),
      "jax": ("JAX", C_JAX), "cpu-A": ("CPU-A (MKL)", C_MKL),
      "cpu-B": ("CPU-B (OpenBLAS)", C_OBLAS)}
LOADS = [("matmul", "matmul 6000\u00b2"), ("solve", "solve 5000\u00b2"),
         ("eigh", "eigh 3000\u00b2"), ("svd", "svd 3000\u00d72000")]
GPU = ["cpp", "cupy", "jax"]


def row(machine, bench, dtype, variant):
    for r in A["tables"][f"{machine}|{bench}|{dtype}"]:
        if r["variant"] == variant:
            return r
    return None


def sp_ci(r, kind="compute"):
    v = r.get(f"speedup_{kind}_vs_cpuA")
    ci = r.get(f"speedup_{kind}_ci95_vs_cpuA")
    if v is None or ci is None:
        return None
    return v, ci[0], ci[1]


# ---------------------------------------------------------- 1. ranking
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
for ax, (bench, blbl) in zip(axes.flat, LOADS):
    variants = ["cpp", "cupy", "jax", "cpu-A", "cpu-B"]
    x = np.arange(len(variants))
    w = 0.38
    for j, (key, lbl) in enumerate([("compute_ms", "computo"), ("e2e_ms", "extremo a extremo")]):
        vals = [row("magi", bench, "float32", v)[key] for v in variants]
        hatch = None if j == 0 else "//"
        ax.bar(x + (j - 0.5) * w, vals, w, label=lbl,
               color=[FW[v][1] for v in variants],
               edgecolor="white" if j == 0 else "black",
               hatch=hatch, linewidth=0.5)
        for xi, val in zip(x + (j - 0.5) * w, vals):
            ax.text(xi, val * 1.12, f"{val:.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(min(vals) * 0.7, max(vals) * 1.45)
    ax.set_title(f"{blbl} FP32 — Magi (GTX 1070)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([FW[v][0] for v in variants], rotation=18, ha="right")
    ax.set_ylabel("ms")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
fig.suptitle("Ranking por carga en Magi FP32: computo puro vs extremo a extremo\n(mediana de 7 reps, ms, escala log)",
             fontsize=12)
fig.text(0.5, 0.01,
         "Caveat SVD: C++ usa gesvd y JAX/CuPy gesdd (algoritmo distinto); el contraste valido en SVD es JAX vs CuPy. "
         "Ademas el D2H de C++ en SVD solo copia S (8 KB).",
         ha="center", fontsize=9, style="italic")
fig.tight_layout(rect=[0, 0.03, 1, 0.96])
fig.savefig(OUT / "gpu-ranking-fp32.png", dpi=150)
plt.close(fig)
print("guardada", OUT / "gpu-ranking-fp32.png")

# --------------------------------------- 2. comparacion entre GPUs: BLOQUEADA
fig, ax = plt.subplots(figsize=(15, 6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")
ax.set_title("Comparacion entre GPUs: BLOQUEADA — VRAM de la RTX 3050 Laptop de HAL fallada",
             fontsize=13, color="#C44E52", pad=16)
ax.add_patch(plt.Rectangle((0.3, 4.2), 4.4, 4.6, facecolor="#E6F2E6",
                           edgecolor="#55A868", linewidth=2))
ax.text(2.5, 8.3, "Magi — GTX 1070 8 GB", ha="center", fontsize=12, weight="bold")
ax.text(2.5, 7.6, "VALIDA", ha="center", fontsize=12, weight="bold", color="#2E7D32")
ax.text(2.5, 6.9, "18 ejecuciones GPU (7 reps x 3 frameworks;\nmatmul/solve FP32+FP64, eigh/svd FP32)\n0 fallos de checksum en 46 registros\nRound-trip H2D->D2H: 0 errores\n(0.25 GiB y 1.0 GiB, CuPy int64)",
        ha="center", va="top", fontsize=10)
ax.add_patch(plt.Rectangle((5.3, 4.2), 4.4, 4.6, facecolor="#FBE9E7",
                           edgecolor="#C44E52", linewidth=2))
ax.text(7.5, 8.3, "HAL — RTX 3050 Laptop 4 GB", ha="center", fontsize=12, weight="bold")
ax.text(7.5, 7.6, "BLOQUEADA", ha="center", fontsize=12, weight="bold", color="#C44E52")
ax.text(7.5, 6.9, "VRAM defectuosa: errores de bits\ndeterministas en round-trip H2D->D2H\n14,784 errores en 0.25 GiB\n54,553 errores en 1.0 GiB\n(mismos indices que el plan;\nre-verificado post-campana:\norig. 14,632 / 51,140)",
        ha="center", va="top", fontsize=10)
ax.text(5.0, 3.4, "No hay numeros GPU fiables de HAL: ningun dato GPU de HAL se grafica en esta serie.\n"
                  "El duelo GTX 1070 vs RTX 3050 queda bloqueado hasta diagnosticar/reparar la VRAM de HAL.\n"
                  "HAL aporta solo su pata CPU (MKL/OpenBLAS), valida.",
        ha="center", va="top", fontsize=11)
ax.text(5.0, 0.6, "Fuente: resumen_gpu.md / analisis_gpu.json — campana 2026-11-29 20:03-20:14 CST, semilla 12345.",
        ha="center", va="bottom", fontsize=9, color="gray")
fig.tight_layout()
fig.savefig(OUT / "gpu-comparacion-bloqueada.png", dpi=150)
plt.close(fig)
print("guardada", OUT / "gpu-comparacion-bloqueada.png")

# --------------------------------------- 3. pata CPU: MKL vs OpenBLAS
fig, ax = plt.subplots(figsize=(15, 6))
labels, vals, los, his, cols = [], [], [], [], []
for bench, blbl in LOADS:
    for machine, mlabel, col in [("magi", "Magi", C_CPP), ("hal-9000", "HAL", C_CUPY)]:
        r = row(machine, bench, "float32", "cpu-B")
        s = sp_ci(r, "compute")
        labels.append(f"{blbl}\n{mlabel}")
        vals.append(s[0])
        los.append(s[1])
        his.append(s[2])
        cols.append(col)
x = np.arange(len(labels))
err = [[v - lo for v, lo in zip(vals, los)], [hi - v for v, hi in zip(vals, his)]]
ax.bar(x, vals, 0.55, yerr=err, capsize=3, color=cols)
ax.axhline(1.0, color="black", linewidth=1)
ax.set_ylabel("Speedup de CPU-B (OpenBLAS) vs CPU-A (MKL) (>1 = OpenBLAS mas rapido)")
ax.set_title("Pata CPU FP32: MKL vs OpenBLAS por carga y maquina — mediana de 7 reps, IC 95%")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 1.15)
ax.grid(axis="y", alpha=0.3)
for xi, val in zip(x, vals):
    ax.text(xi, val + 0.03, f"{val:.2f}x", ha="center", va="bottom", fontsize=9)
ax.legend(handles=[Patch(color=C_CPP, label="Magi (i7-7700, 4C)"),
                   Patch(color=C_CUPY, label="HAL (i5-11260H, 6C)")])
fig.tight_layout()
fig.savefig(OUT / "gpu-cpu-mkl-vs-openblas.png", dpi=150)
plt.close(fig)
print("guardada", OUT / "gpu-cpu-mkl-vs-openblas.png")
print("OK")
