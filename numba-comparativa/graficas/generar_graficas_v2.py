#!/usr/bin/env python3
"""Fase 4 v2: tabla_resultados_v2.md + graficas v2-*.png.

Lee resultados/analisis_v2.json (mediana de 7 reps, speedups con IC 95%
bootstrap) y produce la tabla y 6 PNGs en graficas/.
Corre con IA-Lab (/opt/conda/envs/IA-Lab/bin/python): tiene matplotlib.
Speedup(x vs ref) = med(ref)/med(x); >1 = x mas rapido. IC invertido
desde analisis (que guarda ratio med(ref)/med(x) con su IC).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path("/home/reox/reoxlab/ReoxLab/Notas/Proyectos/numba-comparativa")
RES = BASE / "resultados"
OUT = BASE / "graficas"
A = json.loads((RES / "analisis_v2.json").read_text())

LOADS = [
    ("py_nbody", "py_nbody"), ("py_mandelbrot", "py_mandelbrot"),
    ("py_spectral_norm", "py_spectral_norm"), ("py_raytrace_oo", "py_raytrace_oo"),
    ("nb_raycast", "nb_raycast"), ("nb_trascendentes_strict", "nb_trans strict"),
    ("nb_trascendentes_fast", "nb_trans fast"), ("nb_stencil2d", "nb_stencil2d"),
    ("nb_mandelbrot", "nb_mandelbrot"),
    ("np_ufuncs_trascendentes", "np_ufuncs"), ("np_matmul", "np_matmul"),
    ("np_solve", "np_solve"), ("np_eigh", "np_eigh"), ("np_svd", "np_svd"),
    ("np_fft2", "np_fft2"), ("sp_fft2_mt", "sp_fft2_mt"),
    ("sp_spsolve_poisson", "sp_spsolve"), ("sp_rosenbrock_lbfgsb", "sp_rosenbrock"),
]
G1 = ["py_nbody", "py_mandelbrot", "py_spectral_norm", "py_raytrace_oo"]
G13 = G1 + ["np_ufuncs_trascendentes", "np_matmul", "np_solve", "np_eigh",
            "np_svd", "np_fft2", "sp_fft2_mt", "sp_spsolve_poisson",
            "sp_rosenbrock_lbfgsb"]
LBL = dict(LOADS)
MACH = [("magi", "Magi (i7-7700, 4C/8T)"), ("hal", "HAL (i5-11260H, 6C/12T)")]

def med(machine, env, load, threads="physical", jit="off"):
    tag = f"{machine}-{env}-{threads}-jit{jit}"
    s = A["stats"].get(tag, {}).get(load)
    if not s or s.get("status") != "ok":
        return None
    return s["median"]

def sp(machine, comp, load):
    """Devuelve (speedup_x_vs_ref, lo, hi, clase) o None.
    En analisis: ratio=med(ref)/med(x); >1 = x mas rapido. Lo uso directo."""
    v = A["speedups"].get(machine, {}).get(comp, {}).get(load)
    if not v:
        return None
    return v["ratio"], v["ci_lo"], v["ci_hi"], v["class"]

def sp_inv(machine, comp, load):
    """Speedup invertido: 1/ratio con IC [1/hi, 1/lo] y clase volteada.
    Se usa para la columna A vs B, donde analisis guarda med(A)/med(B)
    y la tabla define S(A) = med(B)/med(A)."""
    v = sp(machine, comp, load)
    if v is None:
        return None
    r, lo, hi, c = v
    flipped = {"gana": "pierde", "pierde": "gana", "empate": "empate"}[c]
    return 1.0 / r, 1.0 / hi, 1.0 / lo, flipped

def fmt_sp(v):
    if v is None:
        return "—"
    r, lo, hi, c = v
    mark = "" if c == "empate" else (" *" if c == "gana" else " †")
    return f"{r:.2f}x [{lo:.2f}, {hi:.2f}]{mark}"

# ---------------------------------------------------------------- tabla
lines = [
    "# Tabla de resultados v2 — Intel Python vs conda-forge vs ultimo stack",
    "",
    "Mediana de **7 repeticiones** (segundos), semilla 12345, hilos fijados a nucleos fisicos "
    "(4 Magi, 6 HAL) salvo subcorrida ootb. Speedup = cociente de medianas con **IC 95% por bootstrap** "
    "(10 000 remuestreos, semilla 12345).",
    "",
    "Definiciones: **A vs B** = med(B)/med(A), >1 = A (Intel) mas rapido — efecto Intel puro. "
    "**C vs B** = med(B)/med(C), >1 = C mas rapido — efecto de actualizar a Python 3.14 / numpy 2.5.5 / scipy 1.18.1. "
    "**C vs A** = med(A)/med(C), >1 = C mas rapido. **JIT** = med(C base)/med(C `PYTHON_JIT=1`), >1 = JIT mas rapido. "
    "**D vs C** = med(C)/med(D), >1 = D (3.14t sin GIL) mas rapido. **ootb** = med(fisico)/med(ootb), >1 = ootb mas rapido.",
    "",
    "Empate tecnico: diferencia < 3% o IC 95% que incluye 1.0. En las columnas de speedup, `*` = diferencia "
    "significativa a favor del segundo ambiente de la pareja (el de la derecha en el encabezado), `†` = significativa "
    "a favor del primero; sin marca = empate tecnico.",
    "",
    "Ambientes: **A** = `intel-python` (Python 3.11.11 Intel, MKL 2025.3.1, numba 0.68.1); "
    "**B** = `stock-311` (3.11.11 conda-forge, OpenBLAS, numba 0.68.1); "
    "**C** = `latest-314` (3.14.9 cp314, numpy 2.5.5, scipy 1.18.1, numba 0.68.1); "
    "**D** = `nogil-314t` (3.14.10 cp314t sin GIL, numpy/scipy por pip, sin numba).",
    "",
]
for machine, mlabel in MACH:
    lines += [f"## {mlabel}", "",
              "### Medianas (s)",
              "",
              "| Carga | A | B | C | D | C + JIT |",
              "|---|---|---|---|---|---|"]
    for load, lbl in LOADS:
        cells = []
        for env in "ABCD":
            v = med(machine, env, load)
            cells.append(f"{v:.3f}" if v is not None else "—")
        vj = med(machine, "C", load, jit="on")
        cells.append(f"{vj:.3f}" if vj is not None else "—")
        lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
    lines += ["",
              "### Speedups con IC 95%",
              "",
              "| Carga | A vs B | C vs B | C vs A | JIT (C) | D vs C |",
              "|---|---|---|---|---|---|"]
    for load, lbl in LOADS:
        row = [fmt_sp(sp_inv(machine, "A_vs_B", load)),
               fmt_sp(sp(machine, "B_vs_C", load)),
               fmt_sp(sp(machine, "A_vs_C", load)),
               fmt_sp(sp(machine, "Cjit1_vs_Cbase", load)),
               fmt_sp(sp(machine, "D_vs_C", load))]
        lines.append(f"| {lbl} | " + " | ".join(row) + " |")
    lines += ["",
              "### Out-of-the-box vs hilos fisicos (med(fisico)/med(ootb))",
              "",
              "| Carga | A | B | C | D |",
              "|---|---|---|---|---|"]
    for load in ("np_matmul", "nb_raycast"):
        row = []
        for env in "ABCD":
            v = sp(machine, f"ootb_vs_phys_{env}", load)
            row.append(fmt_sp(v))
        lines.append(f"| {load} | " + " | ".join(row) + " |")
    lines.append("")

lines += [
    "## Verificacion numerica (checksums)",
    "",
    "Checksum entero de `nb_mandelbrot` (suma de iteraciones, 4000x3000, maxiter 200): "
    "**A = B = 456390544, C = 456390529 en ambas maquinas** — diferencia de 15 unidades "
    "(3.3e-8 relativa), determinista en las 7 repeticiones de cada ambiente. El kernel usa "
    "`prange` con `fastmath=True`, asi que el resultado depende del codegen LLVM; la diferencia "
    "es efecto de version (build py314), no de Intel: A y B coinciden exactamente pese a llevar "
    "distinto BLAS y distinto threading layer (TBB vs OpenMP). No afecta a los tiempos: el trabajo "
    "es el mismo en los tres ambientes.",
    "",
    "`sp_rosenbrock_lbfgsb` (valor final de la funcion, n=300): Magi **A = 0.50712** frente a "
    "**B = C = D = 0.50845** (2.6e-3 relativa); HAL **A = 0.50737** frente a B = C = 0.50802 y "
    "D = 0.50841. Solo el ambiente Intel/MKL converge a otro optimo (misma semilla, mismo punto "
    "inicial): es diferencia de ruta del optimizador, no un dato de velocidad, y contamina la "
    "comparacion de tiempos de esa carga en A (A hace otro trabajo). Todos los demas checksums "
    "coinciden entre ambientes dentro de tolerancia.",
    "",
    "## Termico y outliers",
    "",
    "- **Magi**: T maxima 69 °C en toda la campana (2 h 07 min, 546/546 ejecuciones OK). Sin throttling.",
    "- **HAL**: T despues maxima 100 °C; 7 repeticiones terminaron a >= 100 °C y 35 a >= 95 °C "
    "(de 546 ejecuciones). De los 349 cooldowns, 15 llegaron al tope de 45 s sin bajar de 55 °C "
    "(mediana de espera 5 s). Cruce con los tiempos: las repeticiones calientes (>= 95 °C) corrieron "
    "a 0.98–1.04x de la mediana de su carga — sin penalizacion visible en el tiempo —, asi que no hay "
    "evidencia de throttling en las medianas; el calor es real pero no se traduce en lentitud medida. "
    "Las lecturas de frecuencia media (~1.1–1.4 GHz en HAL) mezclan nucleos en reposo y no permiten "
    "afirmar ni negar bajada de frecuencia por si solas.",
    "- **Outliers**: max/med hasta 1.68 (Magi C `np_solve`, rep 1). La mayoria son repeticion 1 o 2 "
    "aislada (calentamiento de paginas/pools); hay casos en rep 3–4 (p. ej. HAL B `py_spectral_norm` "
    "rep 4, 1.24x). Ninguno mueve medianas ni IQR: las estadisticas primarias son robustas.",
    "",
    "## Cobertura",
    "",
    "- Magi: 546/546 ejecuciones OK en 2 h 07 min (base 469 + JIT 28 + ootb 49). HAL: 546 ejecuciones, "
    "0 fallos, en 1 h 49 min. Grupo 2 (numba) no existe en D (sin numba en cp314t): 5 cargas `skipped` "
    "por maquina, registradas como tales, no como ceros.",
    "- SVML: auditoria del ensamblado de `nb_trascendentes_fast`: **0 simbolos `__svml_*` en los tres "
    "ambientes** (numba 0.68.1), aunque `libsvml.so` esta presente en A. El mito SVML queda descartado "
    "tambien en la v2: A y B empatan en las cargas de trascendentes de numba en ambas maquinas.",
    "- Threading layer de numba: A = TBB, B = C = OpenMP; `NUMBA_NUM_THREADS` = nucleos fisicos en base.",
    "",
    "Generado por `analisis_v2.py` (resultados/analisis_v2.json) + `generar_graficas_v2.py`. "
    "Tabla v1: `tabla_resultados.md` (no modificada).",
]
(OUT / "tabla_resultados_v2.md").write_text("\n".join(lines) + "\n")
print("guardada", OUT / "tabla_resultados_v2.md")

# ---------------------------------------------------------------- graficas
plt.rcParams.update({"font.size": 10})
C_MAGI, C_HAL = "#4C72B0", "#DD8452"

def bar_speedup(pairs, title, fname, ylim=None):
    """pairs: lista de (etiqueta, magi_sp, hal_sp, magi_lo, magi_hi, hal_lo, hal_hi) o None."""
    labels = [p[0] for p in pairs]
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(15, 6))
    for j, (col, lab, idx) in enumerate([(C_MAGI, "Magi", 1), (C_HAL, "HAL", 4)]):
        vals = [p[idx] if p[idx] is not None else np.nan for p in pairs]
        lo = [p[idx+1] if p[idx] is not None else np.nan for p in pairs]
        hi = [p[idx+2] if p[idx] is not None else np.nan for p in pairs]
        err = [[v - l if v == v else 0 for v, l in zip(vals, lo)],
               [h - v if v == v else 0 for v, h in zip(vals, hi)]]
        ax.bar(x + (j - 0.5) * w, vals, w, yerr=err, capsize=3,
               label=lab, color=col)
    ax.axhline(1.0, color="black", linewidth=1)
    ax.set_ylabel("Speedup (>1 = mas rapido)")
    ax.set_title(title)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    if ylim: ax.set_ylim(*ylim)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=150); plt.close(fig)
    print("guardada", OUT / fname)

def collect(comp, loads):
    out = []
    for load in loads:
        row = [LBL[load]]
        for machine in ("magi", "hal"):
            v = sp(machine, comp, load)
            if v is None: row += [None, None, None]
            else: row += [v[0], v[1], v[2]]
        out.append(tuple(row))
    return out

# 1. Efecto Intel: A vs B (ratio med(A)/med(B) en analisis = speedup de B;
#    speedup de A = 1/ratio, IC [1/hi, 1/lo]).
def collect_inv(comp, loads):
    out = []
    for load in loads:
        row = [LBL[load]]
        for machine in ("magi", "hal"):
            v = sp(machine, comp, load)
            if v is None: row += [None, None, None]
            else: row += [1.0 / v[0], 1.0 / v[2], 1.0 / v[1]]
        out.append(tuple(row))
    return out

bar_speedup(collect_inv("A_vs_B", [l for l, _ in LOADS]),
            "Efecto Intel puro: speedup de A (Intel/MKL) vs B (conda-forge, mismas versiones) — mediana de 7 reps, IC 95%",
            "v2-speedup-intel.png", ylim=(0, 4.6))
bar_speedup(collect("B_vs_C", [l for l, _ in LOADS]),
            "Efecto version: speedup de C (Python 3.14, numpy 2.5.5, scipy 1.18.1) vs B (3.11.11) — mediana de 7 reps, IC 95%",
            "v2-speedup-version.png", ylim=(0, 2.1))
bar_speedup(collect("Cjit1_vs_Cbase", G1),
            "Efecto JIT: speedup de C con PYTHON_JIT=1 vs C base (Grupo 1, Python puro) — mediana de 7 reps, IC 95%",
            "v2-efecto-jit.png", ylim=(0, 1.5))
bar_speedup(collect("D_vs_C", G13),
            "Efecto no-GIL: speedup de D (Python 3.14t sin GIL) vs C (3.14 con GIL) — mediana de 7 reps, IC 95%",
            "v2-efecto-nogil.png", ylim=(0, 1.5))

# 5. ootb
pairs = []
for load in ("np_matmul", "nb_raycast"):
    for env in "ABCD":
        row = [f"{load} [{env}]"]
        for machine in ("magi", "hal"):
            v = sp(machine, f"ootb_vs_phys_{env}", load)
            row += [None, None, None] if v is None else [v[0], v[1], v[2]]
        pairs.append(tuple(row))
bar_speedup(pairs, "Out-of-the-box vs hilos fisicos: speedup ootb (matmul y raycast) — mediana de 7 reps, IC 95%",
            "v2-ootb.png", ylim=(0, 1.5))

# 6. termico HAL: T_after maxima por carga y ambiente
fig, ax = plt.subplots(figsize=(15, 6))
loads_t = [l for l, _ in LOADS]
x = np.arange(len(loads_t)); w = 0.25
for j, env in enumerate("ABC"):
    vals = []
    for load in loads_t:
        s = A["stats"].get(f"hal-{env}-physical-jitoff", {}).get(load)
        vals.append(max(s["temp_after"]) if s and s.get("temp_after") else np.nan)
    ax.bar(x + (j - 1) * w, vals, w, label=f"HAL {env}")
ax.axhline(95, color="orange", linestyle="--", linewidth=1, label="95 °C")
ax.axhline(100, color="red", linestyle="--", linewidth=1, label="100 °C")
ax.set_ylabel("T CPU despues (max, °C)")
ax.set_title("Termico HAL: temperatura maxima despues de cada repeticion, por carga y ambiente (base, 7 reps)")
ax.set_xticks(x); ax.set_xticklabels([LBL[l] for l in loads_t], rotation=28, ha="right")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(OUT / "v2-termico-hal.png", dpi=150); plt.close(fig)
print("guardada", OUT / "v2-termico-hal.png")
print("OK")
