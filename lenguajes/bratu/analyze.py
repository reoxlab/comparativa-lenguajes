#!/usr/bin/env python3
"""Analiza los JSON crudos de la campaña Bratu (HAL) y produce:
- resultados/bratu-hal-<variant>-N200.json y -N2000.json (estadística completa)
- resultados/bratu-hal-checks.json (chequeos lam=1, 3.5, 3.6)
- resultados/tabla_resumen.md
Mediana + IC 95% por bootstrap percentil (10 000 remuestreos, semilla 12345),
igual que los benchmarks v2. LOC = líneas sin blancos ni comentarios.
Uso: analyze.py <dir_results_raw> <dir_fuentes> <dir_salida>
"""
import json
import math
import os
import statistics
import sys

import numpy as np

RNG_SEED = 12345
BOOT = 10000

# variant -> (lenguaje, compilador/entorno, flags/nota, archivo fuente, estilo LOC, complejidad 1-5)
VARIANTS = {
    "c-gcc": ("C", "gcc 15.2.0", "-O3 -march=native", "bratu.c", "c", 3),
    "c-icx": ("C", "icx oneAPI 2026.1", "-O3 -xHost", "bratu.c", "c", 3),
    "cpp-gxx": ("C++", "g++ 15.2.0", "-O3 -march=native", "bratu.cpp", "c", 3),
    "cpp-icpx": ("C++", "icpx oneAPI 2026.1", "-O3 -xHost", "bratu.cpp", "c", 3),
    "f-gfortran": ("Fortran", "gfortran 15.2.0", "-O3 -march=native", "bratu.f90", "fortran", 3),
    "f-ifx": ("Fortran", "ifx oneAPI 2026.1", "-O3 -xHost", "bratu.f90", "fortran", 3),
    "python": ("Python", "intel-python (Python 3.11.11, numpy 2.3.2, scipy 1.16.3)",
               "scipy.sparse diags + spsolve", "bratu.py", "python", 2),
    "octave": ("Octave", "GNU Octave 11.1.0", "spdiags + backslash", "bratu.m", "octave", 1),
    "cython": ("Cython", "Cython 3.3.2 + gcc 15.2.0", "-O3 -march=native",
               "bratu_cy.pyx", "python", 3),
    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "SparseArray + LinearSolve",
                "bratu.wl", "wolfram", 1),
    "numba": ("Numba", "intel-python (Python 3.11.11, numba 0.68.1)",
              "@njit + Thomas", "bratu_numba.py", "python", 3),
}

# Tiempo de desarrollo (agente, horas, escritura + depuración hasta el primer
# resultado correcto). Valores aproximados reconstruidos del WORKLOG
# (sesión 2026-11-29); el tiempo humano será distinto.
DEV_HOURS = {
    "c-gcc": 0.3, "c-icx": 0.1, "cpp-gxx": 0.2, "cpp-icpx": 0.1,
    "f-gfortran": 0.4, "f-ifx": 0.1, "python": 0.2, "octave": 0.5,
    "cython": 0.4, "wolfram": 0.6, "numba": 0.2,
}


def loc_count(path, style):
    n = 0
    block = False   # /* */ o (* *)
    doc = False     # """ """ (python/cython)
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if style in ("python",):
                if doc:
                    if '"""' in line:
                        doc = False
                    continue
                if line.startswith('"""'):
                    if line.count('"""') < 2:
                        doc = True
                    continue
                if line.startswith("#"):
                    continue
            elif style == "c":
                if block:
                    if "*/" in line:
                        block = False
                    continue
                if line.startswith("/*"):
                    if "*/" not in line[2:]:
                        block = True
                    continue
                if line.startswith("//"):
                    continue
            elif style == "fortran":
                if line.startswith("!"):
                    continue
            elif style == "octave":
                if line.startswith("%"):
                    continue
            elif style == "wolfram":
                if block:
                    if "*)" in line:
                        block = False
                    continue
                if line.startswith("(*"):
                    if "*)" not in line[2:]:
                        block = True
                    continue
            n += 1
    return n


def bootstrap_ci_median(times, seed=RNG_SEED, n_boot=BOOT):
    rng = np.random.default_rng(seed)
    x = np.asarray(times, dtype=float)
    med = float(np.median(x))
    boots = np.empty(n_boot)
    for i in range(n_boot):
        boots[i] = np.median(rng.choice(x, size=len(x), replace=True))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return med, float(lo), float(hi)


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    raw_dir, src_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out_dir, exist_ok=True)
    summary = []
    checks = {}
    for variant, (lang, comp, flags, src, style, complexity) in VARIANTS.items():
        src_path = os.path.join(src_dir, src)
        loc = loc_count(src_path, style) if os.path.exists(src_path) else None
        if variant == "cython":
            # el runner también es parte de la implementación
            loc += loc_count(os.path.join(src_dir, "bratu_cy_run.py"), "python")
        if variant == "octave":
            # el solver vive en solve_bratu.m (Octave no ve funciones
            # definidas después de su uso dentro de un script)
            loc += loc_count(os.path.join(src_dir, "solve_bratu.m"), "octave")
        entry = {"variant": variant, "language": lang, "compiler_env": comp,
                 "flags": flags, "loc": loc, "complexity_1_5": complexity,
                 "dev_hours_agent": DEV_HOURS.get(variant)}
        for size in ("N200", "N2000"):
            p = os.path.join(raw_dir, f"{variant}-{size}.json")
            if not os.path.exists(p):
                entry[size] = None
                continue
            d = load_json(p)
            med, lo, hi = bootstrap_ci_median(d["times_s"])
            entry[size] = {
                "lambda": d["lambda"], "N": d["N"], "reps": d["reps"],
                "times_s": d["times_s"], "median_s": med,
                "ci95_s": [lo, hi], "iterations": d["iterations"],
                "residual": d["residual"], "converged": d["converged"],
                "max_abs_err": d.get("max_abs_err"),
                "umax": d.get("umax"), "umax_exact": d.get("umax_exact"),
                "checksum": d.get("checksum"),
            }
        for chk in ("lam1", "lam35", "lam36"):
            p = os.path.join(raw_dir, f"{variant}-{chk}.json")
            if os.path.exists(p):
                checks.setdefault(variant, {})[chk] = load_json(p)
        summary.append(entry)
        with open(os.path.join(out_dir, f"bratu-hal-{variant}.json"), "w") as fh:
            json.dump(entry, fh, indent=2)
    with open(os.path.join(out_dir, "bratu-hal-checks.json"), "w") as fh:
        json.dump(checks, fh, indent=2)

    # --- tabla resumen ---
    # Bratu es VERIFICACIÓN, no velocidad (decisión de Francisco 2026-11-29
    # 17:44). La tabla lidera con verificación; los tiempos van al final
    # como dato secundario, sin conclusiones de velocidad.
    def fmt_res(v):
        return f"{v:.1e}" if isinstance(v, float) else "null"

    lines = []
    lines.append("# Bratu 1D — tabla resumen (HAL, solo HAL)")
    lines.append("")
    lines.append("Bratu es SOLO VERIFICACIÓN (decisión de Francisco 2026-11-29 17:44): "
                 "a N=200 el solve tarda ~0.03 s y dominan el arranque del intérprete "
                 "y el ruido. Lo que se reporta es el error contra la solución exacta "
                 "1D y contra λ_c ≈ 3.513830719, LOC, complejidad y tiempo de desarrollo. "
                 "Los tiempos van al final como dato secundario, sin conclusiones de "
                 "velocidad.")
    lines.append("")
    lines.append("Método: diferencias finitas + Newton, λ=2.0, tol 1e-10, máx 50 it. "
                 "N=200 referencia, N=2000 escalado. 7 repeticiones, mediana + IC 95% "
                 "bootstrap (10 000 remuestreos, semilla 12345). "
                 "Error vs solución exacta 1D (β=1.178775526938701, u_max=0.328952421341114).")
    lines.append("")
    lines.append("## Verificación: error vs solución exacta (λ=2.0)")
    lines.append("")
    lines.append("| Variante | Lenguaje | N=200: err máx | it | residuo | converge | N=2000: err máx | it | residuo | converge | err200/err2000 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for e in summary:
        def vcell(size):
            d = e.get(size)
            if d is None:
                return ("—", "—", "—", "—")
            err = d.get("max_abs_err")
            err_s = f"{err:.2e}" if isinstance(err, float) else "—"
            return (err_s, str(d.get("iterations", "—")), fmt_res(d.get("residual")),
                    "sí" if d.get("converged") else "NO")
        a = vcell("N200")
        b = vcell("N2000")
        d200 = e.get("N200") or {}
        d2000 = e.get("N2000") or {}
        e200 = d200.get("max_abs_err")
        e2000 = d2000.get("max_abs_err")
        ratio = f"{e200 / e2000:.0f}" if (isinstance(e200, float) and isinstance(e2000, float) and e2000) else "—"
        lines.append(f"| {e['variant']} | {e['language']} | {a[0]} | {a[1]} | {a[2]} | {a[3]} | "
                     f"{b[0]} | {b[1]} | {b[2]} | {b[3]} | {ratio} |")
    lines.append("")
    lines.append("El cociente err200/err2000 debe ser ~100 (error O(h²): h se divide "
                 "por 10). A N=2000 el residuo ~4e-10 está por debajo de la tolerancia "
                 "1e-10: es el piso de redondeo en doble precisión (ε·u/h² ≈ 3e-10), "
                 "por eso todos los lenguajes llegan al máximo de 50 iteraciones sin "
                 "que el residuo baje de 1e-10; la solución sigue siendo correcta a "
                 "2.2e-08. «it» es actualizaciones de Newton aplicadas (C/C++/Fortran/"
                 "Wolfram/Numba reportan 50 al llegar al máximo; Python/Octave/Cython 49: "
                 "diferencia de conteo en el reporte, no en la matemática).")
    lines.append("")
    lines.append("## Chequeos de verificación (N=200, 1 rep, no temporizado)")
    lines.append("")
    lines.append("| Variante | λ=1.0: converge / err máx | λ=3.5: converge / err máx | λ=3.6: converge |")
    lines.append("|---|---|---|---|")
    for variant in VARIANTS:
        c = checks.get(variant, {})
        def ccell(k):
            d = c.get(k)
            if d is None:
                return "—"
            err = d.get("max_abs_err")
            err_s = f"{err:.2e}" if isinstance(err, float) else "n/a"
            return f"{'sí' if d.get('converged') else 'NO'} / {err_s} (it={d.get('iterations')}, res={fmt_res(d.get('residual'))})"
        lines.append(f"| {variant} | {ccell('lam1')} | {ccell('lam35')} | {ccell('lam36')} |")
    lines.append("")
    lines.append("λ_c = 3.513830719 (β_c = 2.399357280515467). λ=3.6 no tiene "
                 "solución: lo correcto es NO converger. En λ=3.6 el residuo es null "
                 "en las variantes cuyo Newton divergió hasta NaN/inf (correcto: no "
                 "convergido); las demás reportan el residuo final divergente. "
                 "Corrección 2026-11-29: C/gcc, C++/g++, Fortran/gfortran y Cython "
                 "reportaban falsamente «converged: true» en λ=3.6 porque el máximo "
                 "del residuo ignoraba los NaN (las comparaciones con NaN son falsas) "
                 "y el JSON quedaba inválido (-nan); se corrigió el cálculo del "
                 "residuo (NaN → +inf) y la salida JSON (no finitos → null), y se "
                 "repitieron solo esos 4 chequeos λ=3.6.")
    lines.append("")
    lines.append("## Implementación")
    lines.append("")
    lines.append("| Variante | Lenguaje | LOC | Compl. | Dev (agente, h) |")
    lines.append("|---|---|---|---|---|")
    for e in summary:
        dev = e["dev_hours_agent"]
        dev_s = f"{dev:.1f}" if isinstance(dev, (int, float)) else "—"
        lines.append(f"| {e['variant']} | {e['language']} | {e['loc']} | "
                     f"{e['complexity_1_5']} | {dev_s} |")
    lines.append("")
    lines.append("LOC = líneas sin blancos ni comentarios del archivo de la "
                 "implementación (Cython: .pyx + runner; Octave: bratu.m + solve_bratu.m). "
                 "Complejidad 1–5: 1 = pocas líneas idiomáticas sin build; 5 = memoria "
                 "manual + build + FFI. Dev = horas de agente (escritura + depuración); "
                 "el tiempo humano será distinto.")
    lines.append("")
    lines.append("## Tiempos (dato secundario — Bratu NO es el benchmark de velocidad)")
    lines.append("")
    lines.append("A N=200 el solve es de microsegundos en los compilados y ~1 ms en "
                 "los interpretados; dominan el arranque del intérprete y el ruido. "
                 "No se sacan conclusiones de velocidad de estos números: el problema "
                 "de velocidad es N-cuerpos/Kepler (ver SPEC-nbody.md).")
    lines.append("")
    lines.append("| Variante | Lenguaje | N=200 mediana [IC 95%] | N=2000 mediana [IC 95%] |")
    lines.append("|---|---|---|---|")
    for e in summary:
        def cell(size):
            d = e.get(size)
            if d is None:
                return "—"
            return f"{d['median_s']*1e3:.3f} ms [{d['ci95_s'][0]*1e3:.3f}, {d['ci95_s'][1]*1e3:.3f}]"
        lines.append(f"| {e['variant']} | {e['language']} | {cell('N200')} | {cell('N2000')} |")
    with open(os.path.join(out_dir, "tabla_resumen.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
