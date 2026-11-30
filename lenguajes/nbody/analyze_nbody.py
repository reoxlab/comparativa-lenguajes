#!/usr/bin/env python3
"""Analiza los JSON crudos de la campaña N-cuerpos/Kepler (HAL) y produce:
- resultados/nbody-hal-<variant>.json (estadística completa)
- resultados/nbody-hal-kepler.json (chequeos Kepler r=1 y r=4)
- resultados/tabla_resumen_nbody.md
Mediana + IC 95% por bootstrap percentil (10 000 remuestreos, semilla 12345),
igual que los benchmarks v2. LOC = líneas sin blancos ni comentarios.
Uso: analyze_nbody.py <dir_results_raw> <dir_fuentes> <dir_salida>
"""
import json
import os
import sys

import numpy as np

RNG_SEED = 12345
BOOT = 10000

# variant -> (lenguaje, compilador/entorno, flags/nota, archivo fuente, estilo LOC, complejidad 1-5)
VARIANTS = {
    "c-gcc": ("C", "gcc 15.2.0", "-O3 -march=native", "nbody.c", "c", 3),
    "c-icx": ("C", "icx oneAPI 2026.1", "-O3 -xHost", "nbody.c", "c", 3),
    "cpp-gxx": ("C++", "g++ 15.2.0", "-O3 -march=native", "nbody.cpp", "c", 3),
    "cpp-icpx": ("C++", "icpx oneAPI 2026.1", "-O3 -xHost", "nbody.cpp", "c", 3),
    "f-gfortran": ("Fortran", "gfortran 15.2.0", "-O3 -march=native", "nbody.f90", "fortran", 3),
    "f-ifx": ("Fortran", "ifx oneAPI 2026.1", "-O3 -xHost", "nbody.f90", "fortran", 3),
    "python": ("Python", "intel-python (Python 3.11.11, numpy 2.3.2, scipy 1.16.3)",
               "numpy vectorizado (broadcasting)", "nbody.py", "python", 2),
    "octave": ("Octave", "GNU Octave 11.1.0", "vectorizado por componentes", "nbody.m", "octave", 2),
    "cython": ("Cython", "Cython 3.3.2 + gcc 15.2.0", "-O3 -march=native",
               "nbody_cy.pyx", "python", 3),
    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "Outer/Total vectorizado",
                "nbody.wl", "wolfram", 2),
    "numba": ("Numba", "intel-python (Python 3.11.11, numba 0.68.1)",
              "@njit, bucles compilados", "nbody_numba.py", "python", 3),
}

# Tiempo de desarrollo (agente, horas, escritura + depuración hasta el primer
# resultado correcto). Valores aproximados reconstruidos del WORKLOG
# (sesión 2026-11-29); el tiempo humano será distinto.
DEV_HOURS = {
    "c-gcc": 0.3, "c-icx": 0.1, "cpp-gxx": 0.2, "cpp-icpx": 0.1,
    "f-gfortran": 0.3, "f-ifx": 0.1, "python": 0.3, "octave": 0.3,
    "cython": 0.4, "wolfram": 0.4, "numba": 0.3,
}


def loc_count(path, style):
    n = 0
    block = False
    doc = False
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if style == "python":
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
    kepler = {}
    for variant, (lang, comp, flags, src, style, complexity) in VARIANTS.items():
        src_path = os.path.join(src_dir, src)
        loc = loc_count(src_path, style) if os.path.exists(src_path) else None
        if variant == "cython":
            loc += loc_count(os.path.join(src_dir, "nbody_cy_run.py"), "python")
        if variant == "octave":
            loc += loc_count(os.path.join(src_dir, "nb_accel.m"), "octave")
            loc += loc_count(os.path.join(src_dir, "nb_energy.m"), "octave")
        entry = {"variant": variant, "language": lang, "compiler_env": comp,
                 "flags": flags, "loc": loc, "complexity_1_5": complexity,
                 "dev_hours_agent": DEV_HOURS.get(variant)}
        p = os.path.join(raw_dir, f"nb-{variant}-n1024.json")
        if os.path.exists(p):
            d = load_json(p)
            med, lo, hi = bootstrap_ci_median(d["times_s"])
            entry["n1024"] = {
                "N": d["N"], "steps": d["steps"], "dt": d["dt"], "eps": d["eps"],
                "reps": d["reps"], "times_s": d["times_s"], "median_s": med,
                "ci95_s": [lo, hi], "E_initial": d["E_initial"],
                "E_final": d["E_final"], "rel_drift": d["rel_drift"],
                "checksum": d["checksum"],
            }
        else:
            entry["n1024"] = None
        for k in ("kep1", "kep4"):
            p = os.path.join(raw_dir, f"nb-{variant}-{k}.json")
            if os.path.exists(p):
                kepler.setdefault(variant, {})[k] = load_json(p)
        summary.append(entry)
        with open(os.path.join(out_dir, f"nbody-hal-{variant}.json"), "w") as fh:
            json.dump(entry, fh, indent=2)
    with open(os.path.join(out_dir, "nbody-hal-kepler.json"), "w") as fh:
        json.dump(kepler, fh, indent=2)

    lines = []
    lines.append("# N-cuerpos / Kepler — tabla resumen (HAL, solo HAL)")
    lines.append("")
    lines.append("Problema de VELOCIDAD de la serie. Velocity Verlet (KDK), fuerza "
                 "directa O(N²), G=1, N=1024, 1000 pasos, dt=0.001, eps=0.01, "
                 "CI idénticas para los 7 lenguajes (semilla 12345, virial 2K/|U|=1). "
                 "7 repeticiones, mediana + IC 95% bootstrap (10 000 remuestreos, "
                 "semilla 12345).")
    lines.append("")
    lines.append("| Variante | Lenguaje | Mediana [IC 95%] | Deriva energética rel. | LOC | Compl. | Dev (agente, h) |")
    lines.append("|---|---|---|---|---|---|---|")
    for e in summary:
        d = e.get("n1024") or {}
        if d:
            med_s = f"{d['median_s']:.3f} s [{d['ci95_s'][0]:.3f}, {d['ci95_s'][1]:.3f}]"
            drift_s = f"{d['rel_drift']:.2e}"
        else:
            med_s, drift_s = "—", "—"
        dev = e["dev_hours_agent"]
        dev_s = f"{dev:.1f}" if isinstance(dev, (int, float)) else "—"
        lines.append(f"| {e['variant']} | {e['language']} | {med_s} | {drift_s} | "
                     f"{e['loc']} | {e['complexity_1_5']} | {dev_s} |")
    lines.append("")
    lines.append("## Verificación de Kepler (no temporizada, un período exacto, eps=0)")
    lines.append("")
    lines.append("r=1: T=2π (6283 pasos, dt=2π/6283). r=4: T=16π (50265 pasos, "
                 "dt=16π/50265). Cociente de períodos T4/T1 = 8 = 4^{3/2} "
                 "(Kepler III, por construcción de los dt; lo que se verifica es "
                 "que ambas órbitas cierren tras su período nominal).")
    lines.append("")
    lines.append("| Variante | r=1: cierre \\|x_f − x_0\\| máx | r=1: deriva E | r=4: cierre | r=4: deriva E |")
    lines.append("|---|---|---|---|---|")
    for variant in VARIANTS:
        c = kepler.get(variant, {})
        # split closure/drift into two columns
        def cl_cell(k):
            d = c.get(k)
            if d is None:
                return "—"
            cl = d.get("closure_err")
            return f"{cl:.2e}" if isinstance(cl, float) else "—"
        def dr_cell(k):
            d = c.get(k)
            if d is None:
                return "—"
            return f"{d.get('rel_drift'):.2e}"
        lines.append(f"| {variant} | {cl_cell('kep1')} | {dr_cell('kep1')} | "
                     f"{cl_cell('kep4')} | {dr_cell('kep4')} |")
    lines.append("")
    lines.append("Notas: LOC = líneas sin blancos ni comentarios (Cython: .pyx + runner; "
                 "Octave: nbody.m + nb_accel.m + nb_energy.m). Complejidad 1–5: 1 = pocas "
                 "líneas idiomáticas sin build; 5 = memoria manual + build + FFI. "
                 "Dev = horas de agente (escritura + depuración); el tiempo humano será "
                 "distinto. La deriva energética de la corrida de velocidad (N=1024) "
                 "también valida que todas las implementaciones integran lo mismo.")
    with open(os.path.join(out_dir, "tabla_resumen_nbody.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
