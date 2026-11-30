#!/usr/bin/env python3
"""Fase 4 benchmarks v2: analisis estadistico de los 18 JSONs v2.

Lee resultados/v2-*.json, calcula mediana/IQR/min/media/stdev/CV/max por
carga/ambiente/maquina, speedups como cociente de medianas con IC 95% por
bootstrap (10 000 remuestreos, semilla 12345), verifica checksums y
resumen termico. Escribe analisis_v2.json y analisis_v2_resumen.md junto
a los JSONs (resultados/).
"""
import json, math, statistics
from pathlib import Path
import numpy as np

BASE = Path("/home/reox/reoxlab/ReoxLab/Notas/Proyectos/numba-comparativa")
RES = BASE / "resultados"
RNG = np.random.default_rng(12345)
NBOOT = 10000

GROUPS = {
    1: ["py_nbody", "py_mandelbrot", "py_spectral_norm", "py_raytrace_oo"],
    2: ["nb_raycast", "nb_trascendentes_strict", "nb_trascendentes_fast",
        "nb_stencil2d", "nb_mandelbrot"],
    3: ["np_ufuncs_trascendentes", "np_matmul", "np_solve", "np_eigh",
        "np_svd", "np_fft2", "sp_fft2_mt", "sp_spsolve_poisson",
        "sp_rosenbrock_lbfgsb"],
}
LOAD_LABEL = {
    "py_nbody": "py_nbody (5 cuerpos, 1M pasos)",
    "py_mandelbrot": "py_mandelbrot (600x450)",
    "py_spectral_norm": "py_spectral_norm (N=600)",
    "py_raytrace_oo": "py_raytrace_oo (16 esferas)",
    "nb_raycast": "nb_raycast (25.2M rayos)",
    "nb_trascendentes_strict": "nb_trascendentes strict (30M)",
    "nb_trascendentes_fast": "nb_trascendentes fast (30M)",
    "nb_stencil2d": "nb_stencil2d (4000x4000, 50 it)",
    "nb_mandelbrot": "nb_mandelbrot (4000x3000)",
    "np_ufuncs_trascendentes": "np_ufuncs_trascendentes (30M)",
    "np_matmul": "np_matmul (6000x6000)",
    "np_solve": "np_solve (5000x5000)",
    "np_eigh": "np_eigh (3000x3000)",
    "np_svd": "np_svd (3000x2000)",
    "np_fft2": "np_fft2 (4096x4096)",
    "sp_fft2_mt": "sp_fft2_mt (4096x4096, MT)",
    "sp_spsolve_poisson": "sp_spsolve_poisson (400x400)",
    "sp_rosenbrock_lbfgsb": "sp_rosenbrock_lbfgsb (n=300)",
}


def load_all():
    data = {}  # (machine, variant) -> {load: result-dict, meta}
    for f in sorted(RES.glob("v2-*.json")):
        d = json.loads(f.read_text())
        m = d["meta"]
        key = (m["machine"], m["env_label"], m.get("threads_mode"),
               m.get("jit"))
        data[key] = {"meta": m, "results": d["results"], "file": f.name}
    return data


def stats(reps):
    a = np.array(reps, dtype=float)
    q1, q3 = np.percentile(a, [25, 75])
    return {
        "n": len(a), "median": float(np.median(a)),
        "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
        "min": float(a.min()), "max": float(a.max()),
        "mean": float(a.mean()),
        "stdev": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "cv": float(a.std(ddof=1) / a.mean()) if a.mean() else 0.0,
        "max_over_med": float(a.max() / np.median(a)),
    }


def boot_ci(x, y, nboot=NBOOT):
    """IC 95% del cociente de medianas med(x)/med(y)."""
    x = np.array(x, dtype=float); y = np.array(y, dtype=float)
    med = float(np.median(x) / np.median(y))
    bx = RNG.choice(x, size=(nboot, len(x)), replace=True)
    by = RNG.choice(y, size=(nboot, len(y)), replace=True)
    ratios = np.median(bx, axis=1) / np.median(by, axis=1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return med, float(lo), float(hi)


def classify(ratio, lo, hi):
    """Empate tecnico si |ratio-1| < 3% o el IC 95% incluye 1.0."""
    if abs(ratio - 1.0) < 0.03 or (lo <= 1.0 <= hi):
        return "empate"
    return "gana" if ratio > 1 else "pierde"


def main():
    data = load_all()
    print("Archivos cargados:", len(data))
    for k in sorted(data):
        print(" ", k, "n_cargas=", len(data[k]["results"]),
              "py=", data[k]["meta"].get("python"),
              "np=", data[k]["meta"].get("numpy"),
              "sp=", data[k]["meta"].get("scipy"),
              "nb=", data[k]["meta"].get("numba"))

    out = {"stats": {}, "speedups": {}, "checksums": {}, "thermal": {},
           "meta": {}}
    # ---- estadisticas por carga ----
    for (machine, env, threads, jit), d in sorted(data.items()):
        tag = f"{machine}-{env}-{threads}-jit{jit}"
        out["meta"][tag] = {
            "file": d["file"], "machine": machine, "env": env,
            "threads": threads, "jit": jit,
            "python": d["meta"].get("python"),
            "sys_version": d["meta"].get("sys_version"),
            "numpy": d["meta"].get("numpy"), "scipy": d["meta"].get("scipy"),
            "numba": d["meta"].get("numba"),
            "llvmlite": d["meta"].get("llvmlite"),
            "cpu": d["meta"].get("cpu"),
            "svml_audit": d["meta"].get("svml_audit"),
            "numba_info": d["meta"].get("numba_info"),
            "python_jit": d["meta"].get("python_jit"),
            "env_vars": d["meta"].get("env_vars"),
        }
        for load, r in d["results"].items():
            if r.get("status") != "ok" or not r.get("reps"):
                out["stats"].setdefault(tag, {})[load] = {
                    "status": r.get("status"), "reason": r.get("reason"),
                    "n": 0, "reps": r.get("reps") or []}
                continue
            s = stats(r["reps"])
            s["status"] = r.get("status")
            s["checksum"] = r.get("checksum")
            s["checksum_kind"] = r.get("checksum_kind")
            s["reps"] = r["reps"]
            s["temp_before"] = r.get("temp_c_before")
            s["temp_after"] = r.get("temp_c_after")
            s["freq_before_mean"] = [f.get("mean") for f in (r.get("freq_mhz_before") or [])]
            s["freq_after_mean"] = [f.get("mean") for f in (r.get("freq_mhz_after") or [])]
            s["jit_compile_s"] = r.get("jit_compile_s")
            s["warmup_s"] = r.get("warmup_s")
            out["stats"].setdefault(tag, {})[load] = s

    def get(machine, env, threads="physical", jit="off"):
        return data.get((machine, env, threads, jit))

    # ---- speedups ----
    # speedups definidos como med(ref)/med(x): >1 significa x mas rapido que ref.
    comparisons = [
        ("A_vs_B", "A", "B"),   # A mas rapido que B si >1 (efecto Intel)
        ("B_vs_C", "B", "C"),   # C mas rapido que B si >1 (efecto version)
        ("A_vs_C", "A", "C"),   # C mas rapido que A si >1
        ("D_vs_B", "B", "D"),   # D mas rapido que B si >1 (no-GIL)
        ("D_vs_C", "C", "D"),   # D mas rapido que C si >1
    ]
    for machine in ("magi", "hal"):
        for name, ref, x in comparisons:
            dref, dx = get(machine, ref), get(machine, x)
            if not dref or not dx:
                continue
            for load in sorted(set(dref["results"]) & set(dx["results"])):
                if dref["results"][load].get("status") != "ok" or dx["results"][load].get("status") != "ok":
                    continue
                rx, ry = dref["results"][load]["reps"], dx["results"][load]["reps"]
                med, lo, hi = boot_ci(rx, ry)
                out["speedups"].setdefault(machine, {}).setdefault(name, {})[load] = {
                    "ratio": med, "ci_lo": lo, "ci_hi": hi,
                    "class": classify(med, lo, hi),
                    "med_ref": float(np.median(rx)), "med_x": float(np.median(ry)),
                }
        # JIT: C-jit1 vs C-base (Grupo 1)
        dbase, djit = get(machine, "C"), get(machine, "C", jit="on")
        if dbase and djit:
            for load in sorted(set(dbase["results"]) & set(djit["results"])):
                if dbase["results"][load].get("status") != "ok" or djit["results"][load].get("status") != "ok":
                    continue
                rx, ry = dbase["results"][load]["reps"], djit["results"][load]["reps"]
                med, lo, hi = boot_ci(rx, ry)
                out["speedups"].setdefault(machine, {}).setdefault("Cjit1_vs_Cbase", {})[load] = {
                    "ratio": med, "ci_lo": lo, "ci_hi": hi,
                    "class": classify(med, lo, hi),
                    "med_ref": float(np.median(rx)), "med_x": float(np.median(ry)),
                }
        # ootb vs fisico en matmul y raycast
        for env in ("A", "B", "C", "D"):
            dphys = get(machine, env)
            dootb = get(machine, env, threads="ootb")
            if not dphys or not dootb:
                continue
            for load in ("np_matmul", "nb_raycast"):
                if load not in dphys["results"] or load not in dootb["results"]:
                    continue
                if dphys["results"][load].get("status") != "ok" or dootb["results"][load].get("status") != "ok":
                    continue
                rx, ry = dphys["results"][load]["reps"], dootb["results"][load]["reps"]
                med, lo, hi = boot_ci(rx, ry)
                out["speedups"].setdefault(machine, {}).setdefault(f"ootb_vs_phys_{env}", {})[load] = {
                    "ratio": med, "ci_lo": lo, "ci_hi": hi,
                    "class": classify(med, lo, hi),
                    "med_ref": float(np.median(rx)), "med_x": float(np.median(ry)),
                }

    # ---- checksums entre ambientes (base) ----
    for machine in ("magi", "hal"):
        envs = {e: get(machine, e) for e in ("A", "B", "C", "D")}
        loads = set()
        for d in envs.values():
            if d:
                loads |= set(d["results"])
        for load in sorted(loads):
            row = {}
            for e, d in envs.items():
                if d and load in d["results"]:
                    r = d["results"][load]
                    row[e] = {"checksum": r.get("checksum"),
                              "kind": r.get("checksum_kind"),
                              "checksums": r.get("checksums")}
            # discrepancia maxima relativa entre ambientes (si numerico)
            vals = {e: v["checksum"] for e, v in row.items()
                    if isinstance(v["checksum"], (int, float))}
            disc = None
            if len(vals) >= 2:
                vs = list(vals.values())
                if all(isinstance(v, int) for v in vs):
                    disc = {"max_abs_diff": max(vs) - min(vs),
                            "values": vals}
                else:
                    denom = max(abs(v) for v in vs) or 1.0
                    disc = {"max_rel_diff": (max(vs) - min(vs)) / denom,
                            "values": vals}
            out["checksums"].setdefault(machine, {})[load] = {"envs": row, "disc": disc}

    # ---- termico ----
    for (machine, env, threads, jit), d in sorted(data.items()):
        tag = f"{machine}-{env}-{threads}-jit{jit}"
        tmax_b, tmax_a, n_ge100, n_ge95, waits = [], [], 0, 0, []
        for load, r in d["results"].items():
            tb = r.get("temp_c_before") or []
            ta = r.get("temp_c_after") or []
            tmax_b += tb; tmax_a += ta
            n_ge100 += sum(1 for t in ta if t >= 100)
            n_ge95 += sum(1 for t in ta if t >= 95)
        out["thermal"][tag] = {
            "temp_before_max": max(tmax_b) if tmax_b else None,
            "temp_after_max": max(tmax_a) if tmax_a else None,
            "n_after_ge100": n_ge100, "n_after_ge95": n_ge95,
            "n_reps": len(tmax_a),
        }

    (RES / "analisis_v2.json").write_text(json.dumps(out, indent=1, default=str))
    print("escrito analisis_v2.json")

    # ---- resumen legible ----
    L = ["# Analisis v2 — resumen estadistico (generado por script)",
         "",
         "Mediana de 7 repeticiones; speedup = med(ref)/med(x), IC 95% por bootstrap (10 000 remuestreos, semilla 12345).",
         "Empate tecnico: |ratio-1| < 3% o IC 95% que incluye 1.0.",
         ""]
    for machine in ("magi", "hal"):
        L.append(f"## {machine.upper()}")
        L.append("")
        for name in ("A_vs_B", "B_vs_C", "A_vs_C", "D_vs_B", "D_vs_C", "Cjit1_vs_Cbase"):
            comp = out["speedups"].get(machine, {}).get(name)
            if not comp:
                continue
            L.append(f"### {name} (ratio = med(ref)/med(x); >1 = x mas rapido)")
            L.append("")
            L.append("| Carga | ratio | IC 95% | clase |")
            L.append("|---|---|---|---|")
            for load in sorted(comp):
                v = comp[load]
                L.append(f"| {load} | {v['ratio']:.3f} | [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] | {v['class']} |")
            L.append("")
        for name in sorted(k for k in out["speedups"].get(machine, {}) if k.startswith("ootb")):
            comp = out["speedups"][machine][name]
            L.append(f"### {name}")
            L.append("")
            for load, v in sorted(comp.items()):
                L.append(f"- {load}: {v['ratio']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}] {v['class']}")
            L.append("")
    L.append("## Checksums con discrepancia")
    L.append("")
    for machine in ("magi", "hal"):
        for load, row in sorted(out["checksums"].get(machine, {}).items()):
            disc = row["disc"]
            if not disc:
                continue
            if "max_abs_diff" in disc and disc["max_abs_diff"] != 0:
                L.append(f"- {machine} {load}: diff abs {disc['max_abs_diff']} valores={disc['values']}")
            elif "max_rel_diff" in disc and disc["max_rel_diff"] > 1e-9:
                L.append(f"- {machine} {load}: diff rel max {disc['max_rel_diff']:.3e} valores={disc['values']}")
    L.append("")
    L.append("## Termico (maximos por archivo)")
    L.append("")
    for tag, t in sorted(out["thermal"].items()):
        L.append(f"- {tag}: T_antes_max={t['temp_before_max']} T_despues_max={t['temp_after_max']} reps>=100C={t['n_after_ge100']} reps>=95C={t['n_after_ge95']} n={t['n_reps']}")
    (RES / "analisis_v2_resumen.md").write_text("\n".join(L) + "\n")
    print("escrito analisis_v2_resumen.md")


if __name__ == "__main__":
    main()
