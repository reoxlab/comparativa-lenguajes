#!/usr/bin/env python3
"""Genera graficas y tabla resumen del benchmark numba-comparativa.

Lee resultados/*.json (magi_<env>.json, hal_<env>.json) y produce:
  - <maquina>_tiempos.png: barras agrupadas (mediana, escala log) con barras de
    error (desviacion estandar), 4 envs x 13 cargas.
  - <maquina>_speedup.png: speedup vs numba-normal por carga (1.0 = empate).
  - tabla_resultados.md: medianas +- stdev y speedups por carga y maquina.
Uso: python generar_graficas.py  (corre en el env numba-normal, que tiene matplotlib)
"""
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
RES = BASE / "resultados"
OUT = BASE / "graficas"

ENVS = ["numba-normal", "numba-intel", "intel-python", "numba-normal-059"]
ENV_LABEL = {
    "numba-normal": "Numba normal 0.68.1",
    "numba-intel": "Numba Intel 0.59.1",
    "intel-python": "Intel Python",
    "numba-normal-059": "Normal 0.59.1 (control)",
}
ENV_COLOR = {
    "numba-normal": "#4C72B0",
    "numba-intel": "#80001E",
    "intel-python": "#CCA757",
    "numba-normal-059": "#8C8C8C",
}
LOADS = [
    ("a_raycast", "Raycast neuro-autos"),
    ("b_trans_fastmath", "Trascendentes fastmath"),
    ("b_trans_nofastmath", "Trascendentes sin fastmath"),
    ("c_stencil", "Stencil (prange)"),
    ("d_mandelbrot", "Mandelbrot"),
    ("e_matmul", "Matmul 6000x6000"),
    ("f_solve", "Solve 5000x5000"),
    ("f_eig", "Eigvals 2500x2500"),
    ("f_svd", "SVD 3000x2000"),
    ("g_fft2", "FFT2 4096x4096"),
    ("h_sparse_matvec", "Sparse matvec"),
    ("h_sparse_spsolve", "Sparse spsolve"),
    ("i_rosenbrock", "Rosenbrock L-BFGS-B"),
]
MACHINES = [("magi", "Magi (i7-7700, 4C/8T)"), ("hal", "HAL (i5-11260H, 6C/12T)")]


def load(machine):
    data = {}
    for env in ENVS:
        p = RES / f"{machine}_{env}.json"
        if not p.exists():
            print(f"FALTA: {p}")
            continue
        data[env] = json.loads(p.read_text())
    return data


def plot_times(machine, label, data):
    keys = [k for k, _ in LOADS if all(k in data[e]["results"] for e in data)]
    x = np.arange(len(keys))
    w = 0.19
    fig, ax = plt.subplots(figsize=(15, 6.5))
    for i, env in enumerate(ENVS):
        if env not in data:
            continue
        med = [data[env]["results"][k]["median"] for k in keys]
        sd = [data[env]["results"][k].get("stdev", 0.0) or 0.0 for k in keys]
        ax.bar(x + (i - 1.5) * w, med, w, yerr=sd, capsize=2,
               label=ENV_LABEL[env], color=ENV_COLOR[env])
    ax.set_yscale("log")
    ax.set_ylabel("Tiempo (s, mediana, escala log)")
    ax.set_title(f"Tiempos por carga — {label} (3 repeticiones, mediana ± desv. estándar)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in LOADS if _ in keys], rotation=28, ha="right")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, which="both")
    fig.tight_layout()
    p = OUT / f"{machine}_tiempos.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"guardada {p}")


def plot_speedup(machine, label, data):
    base = "numba-normal"
    if base not in data:
        print(f"sin baseline en {machine}, no hay speedup")
        return
    keys = [k for k, _ in LOADS if all(k in data[e]["results"] for e in data)]
    x = np.arange(len(keys))
    w = 0.22
    fig, ax = plt.subplots(figsize=(15, 6))
    others = [e for e in ENVS if e != base and e in data]
    for i, env in enumerate(others):
        sp = [data[base]["results"][k]["median"] / data[env]["results"][k]["median"] for k in keys]
        ax.bar(x + (i - 1) * w, sp, w, label=f"{ENV_LABEL[env]} vs normal", color=ENV_COLOR[env])
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set_ylabel("Speedup vs Numba normal (>1 = más rápido)")
    ax.set_title(f"Speedup vs Numba normal — {label}")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in LOADS if _ in keys], rotation=28, ha="right")
    ax.set_ylim(0, max(2.0, ax.get_ylim()[1]))
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = OUT / f"{machine}_speedup.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"guardada {p}")


def table_md(all_data):
    lines = ["# Tabla de resultados — numba-comparativa",
             "",
             "Mediana de 3 repeticiones (segundos). Speedup = tiempo(numba-normal) / tiempo(env); >1 = más rápido que Numba normal.",
             ""]
    for machine, label in MACHINES:
        data = all_data.get(machine, {})
        if not data:
            lines.append(f"## {label}: sin datos")
            continue
        lines.append(f"## {label}")
        lines.append("")
        hdr = "| Carga | " + " | ".join(f"{ENV_LABEL[e]}" for e in ENVS if e in data) + " | Speedup Intel | Speedup IntelPy |"
        lines.append(hdr)
        lines.append("|---|" + "---|" * (len([e for e in ENVS if e in data]) + 2))
        for k, lbl in LOADS:
            if not all(k in data[e]["results"] for e in data):
                lines.append(f"| {lbl} | " + " | ".join("—" for _ in data) + " | — | — |")
                continue
            cells = []
            for e in ENVS:
                if e not in data:
                    continue
                r = data[e]["results"][k]
                med = r["median"]
                sd = r.get("stdev", 0.0) or 0.0
                cells.append(f"{med:.3f} ± {sd:.3f}")
            b = data["numba-normal"]["results"][k]["median"]
            si = b / data["numba-intel"]["results"][k]["median"] if "numba-intel" in data else float("nan")
            sp = b / data["intel-python"]["results"][k]["median"] if "intel-python" in data else float("nan")
            lines.append(f"| {lbl} | " + " | ".join(cells) + f" | {si:.2f}x | {sp:.2f}x |")
        lines.append("")
    p = OUT / "tabla_resultados.md"
    p.write_text("\n".join(lines))
    print(f"guardada {p}")


def main():
    all_data = {}
    for machine, label in MACHINES:
        data = load(machine)
        all_data[machine] = data
        if data:
            plot_times(machine, label, data)
            plot_speedup(machine, label, data)
    table_md(all_data)


if __name__ == "__main__":
    main()
