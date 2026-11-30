#!/usr/bin/env python3
"""Orquestador de la suite de benchmarks v2 (rotacion, procesos, enfriamiento, JSON).

Ejecuta benchmark_numba_v2.py en procesos Python separados via:
  /opt/conda/bin/conda run -n <env> python benchmark_numba_v2.py ...

Politica de bloques rotativos (7 rondas por defecto):
  R1: A -> B -> C
  R2: B -> C -> A
  R3: C -> A -> B
  R4: A -> C -> B
  R5: C -> B -> A
  R6: B -> A -> C
  R7: orden sorteado con random.Random(12345)
  Si D (nogil-314t) esta incluido, participa en la rotacion solo en Grupos 1 y 3
  (posicion rotada (r-1)%4 en R1..R6 y sorteada en R7); Grupo 2 se registra como
  skipped ("no numba in this env") sin invocar numba.

Politica de hilos:
  - Corrida principal (variante 'base' y 'jit1'): fija OMP_NUM_THREADS,
    MKL_NUM_THREADS, OPENBLAS_NUM_THREADS y NUMBA_NUM_THREADS a nucleos fisicos
    (Magi=4, HAL=6) y NUMBA_CACHE=0.
  - Subcorrida --ootb (variante 'ootb'): NO fija esas 4 variables de hilos
    (las elimina del entorno del subproceso) y corre SOLO np_matmul y nb_raycast.

Politica de enfriamiento (entre cargas multihilo pesadas; 0s con --smoke o --no-cooldown):
  - Magi: 15 s fijos.
  - HAL: espera hasta que Package id 0 < 55 C o 45 s maximo (lo que ocurra primero),
    sondeando cada 5 s.

Salidas JSON (una por maquina, ambiente y variante; nunca pisa archivos v1):
  v2-<maquina>-<env>-<variante>.json   (variante: base | jit1 | ootb)

Ejemplos:
  python run_v2.py --machine magi --smoke
  python run_v2.py --machine magi --envs A B C D --jit both
  python run_v2.py --machine hal --envs A B C --ootb
"""

import argparse
import datetime
import itertools
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from benchmark_numba_v2 import (  # noqa: E402
    BENCH_BY_NAME,
    BENCH_ORDER,
    BENCH_SPECS,
    SCHEMA_VERSION,
    SEED,
    read_cpu_temp,
    summarize_times,
)

BENCH_SCRIPT = os.path.join(SCRIPT_DIR, "benchmark_numba_v2.py")
DEFAULT_OUT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "resultados"))
DEFAULT_CONDA = "/opt/conda/bin/conda"

MACHINE_CONFIG = {
    "magi": {"physical_cores": 4, "cooldown_policy": "magi_fixed_15s"},
    "hal": {"physical_cores": 6, "cooldown_policy": "hal_below_55c_or_45s"},
}

ENV_MAP = {
    "A": "intel-python",
    "B": "stock-311",
    "C": "latest-314",
    "D": "nogil-314t",
}

OOTB_BENCHES = ["np_matmul", "nb_raycast"]
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)

ABC_PERMS_6 = [
    ["A", "B", "C"],  # R1
    ["B", "C", "A"],  # R2
    ["C", "A", "B"],  # R3
    ["A", "C", "B"],  # R4
    ["C", "B", "A"],  # R5
    ["B", "A", "C"],  # R6
]


def log(msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def get_round_order(active_envs, round_idx):
    """Devuelve el orden de ambientes para la ronda 1-indexada round_idx."""
    envs = list(active_envs)
    if len(envs) <= 1:
        return envs

    # Ronda 7 (y posteriores): orden sorteado determinista con semilla 12345
    if round_idx >= 7:
        rng = random.Random(SEED + (round_idx - 7))
        shuffled = list(envs)
        rng.shuffle(shuffled)
        return shuffled

    # Caso canonico A, B, C
    if set(envs) == {"A", "B", "C"} and len(envs) == 3:
        return list(ABC_PERMS_6[(round_idx - 1) % 6])

    # Caso A, B, C, D: mantiene permutacion exacta de A/B/C y rota posicion de D
    if set(envs) == {"A", "B", "C", "D"} and len(envs) == 4:
        order = list(ABC_PERMS_6[(round_idx - 1) % 6])
        pos_d = (round_idx - 1) % 4
        order.insert(pos_d, "D")
        return order

    # Cualquier otro subconjunto: ciclo determinista sobre permutaciones
    perms = list(itertools.permutations(envs))
    return list(perms[(round_idx - 1) % len(perms)])


def run_cooldown(machine, enabled):
    """Aplica pausa termica segun la maquina (Magi: 15s fijos; HAL: <55C o 45s)."""
    if not enabled:
        t, _ = read_cpu_temp()
        return {"waited_s": 0.0, "temp_c_after_cooldown": t, "policy": "disabled"}

    if machine == "magi":
        log("  cooldown [magi]: esperando 15 s fijos...")
        t0 = time.monotonic()
        time.sleep(15.0)
        waited = round(time.monotonic() - t0, 2)
        t_after, _ = read_cpu_temp()
        log(f"  cooldown [magi]: listo ({waited}s, T={t_after} C)")
        return {
            "waited_s": waited,
            "temp_c_after_cooldown": t_after,
            "policy": "magi_fixed_15s",
        }

    # HAL: sondear cada 5 s hasta < 55 C o 45 s maximo
    target_c = 55.0
    max_wait = 45.0
    poll_s = 5.0
    t0 = time.monotonic()
    t_now, err = read_cpu_temp()
    log(f"  cooldown [hal]: inicio T={t_now} C (meta <{target_c} C o max {int(max_wait)} s)")
    while True:
        elapsed = time.monotonic() - t0
        if t_now is not None and t_now < target_c:
            log(f"  cooldown [hal]: listo ({elapsed:.1f}s, T={t_now} C < {target_c} C)")
            return {
                "waited_s": round(elapsed, 2),
                "temp_c_after_cooldown": t_now,
                "policy": "hal_below_55c_or_45s",
            }
        if elapsed >= max_wait:
            log(f"  cooldown [hal]: tope {max_wait:.0f}s alcanzado (T={t_now} C)")
            return {
                "waited_s": round(elapsed, 2),
                "temp_c_after_cooldown": t_now,
                "policy": "hal_below_55c_or_45s",
            }
        sleep_step = min(poll_s, max_wait - elapsed)
        time.sleep(sleep_step)
        t_now, err = read_cpu_temp()


def build_subprocess_env(threads_mode, physical_cores, jit_mode):
    env = os.environ.copy()
    env["NUMBA_CACHE"] = "0"
    if threads_mode == "physical":
        val = str(physical_cores)
        for k in THREAD_ENV_VARS:
            env[k] = val
    elif threads_mode == "ootb":
        for k in THREAD_ENV_VARS:
            env.pop(k, None)
    env["PYTHON_JIT"] = "1" if jit_mode == "on" else "0"
    return env


def probe_jit_available(conda_bin, env_name):
    """Comprueba si sys._jit.is_available() es True en el ambiente conda dado."""
    cmd = [
        conda_bin,
        "run",
        "-n",
        env_name,
        "python",
        "-c",
        "import sys; print(hasattr(sys, '_jit') and sys._jit.is_available())",
    ]
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        lines = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip()]
        if cp.returncode == 0 and lines and lines[-1] == "True":
            return True, None
        return False, f"probe stdout={cp.stdout.strip()!r} stderr={cp.stderr.strip()!r}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def invoke_single_bench(
    conda_bin,
    env_label,
    bench_name,
    machine,
    physical_cores,
    threads_mode,
    jit_mode,
    smoke,
    round_idx,
    pos_idx,
    tmp_dir,
    timeout_s,
):
    """Lanza un subproceso limpio de conda run para (bench_name, env_label, round_idx)."""
    env_name = ENV_MAP[env_label]
    out_json = os.path.join(
        tmp_dir,
        f"partial_{machine}_{env_label}_{jit_mode}_{threads_mode}_r{round_idx}_{bench_name}.json",
    )
    if os.path.exists(out_json):
        os.remove(out_json)

    cmd = [
        conda_bin,
        "run",
        "-n",
        env_name,
        "python",
        BENCH_SCRIPT,
        "--bench",
        bench_name,
        "--reps",
        "1",
        "--workers",
        str(physical_cores),
        "--machine",
        machine,
        "--env-label",
        env_label,
        "--env-name",
        env_name,
        "--jit-mode",
        jit_mode,
        "--threads-mode",
        threads_mode,
        "--round",
        str(round_idx),
        "--position",
        str(pos_idx),
        "--out",
        out_json,
        "--quiet",
    ]
    if smoke:
        cmd.append("--smoke")

    sub_env = build_subprocess_env(threads_mode, physical_cores, jit_mode)
    try:
        cp = subprocess.run(
            cmd,
            env=sub_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, {
            "status": "failed",
            "error": f"TimeoutExpired after {timeout_s}s",
            "stdout": "",
            "stderr": "",
        }
    except Exception as exc:
        return None, {
            "status": "failed",
            "error": f"Subprocess launch failed: {type(exc).__name__}: {exc}",
            "stdout": "",
            "stderr": "",
        }

    if os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            return payload, None
        except Exception as exc:
            return None, {
                "status": "failed",
                "error": f"Invalid JSON from child: {type(exc).__name__}: {exc}",
                "stdout": cp.stdout[-2000:],
                "stderr": cp.stderr[-2000:],
            }

    err_tail = (cp.stderr or cp.stdout or f"returncode={cp.returncode}").strip()[-2000:]
    return None, {
        "status": "failed",
        "error": f"No output JSON (rc={cp.returncode}): {err_tail}",
        "stdout": cp.stdout[-2000:],
        "stderr": cp.stderr[-2000:],
    }


def make_skipped_entry(bench_name, smoke, reason):
    spec = BENCH_BY_NAME[bench_name]
    return {
        "group": spec["group"],
        "heavy_mt": spec["heavy_mt"],
        "status": "skipped",
        "reason": reason,
        "error": None,
        **summarize_times([]),
        "size": spec["smoke_size"] if smoke else spec["campaign_size"],
        "checksum": None,
        "checksum_kind": None,
        "checksums": [],
        "temp_c_before": [],
        "temp_c_after": [],
        "freq_mhz_before": [],
        "freq_mhz_after": [],
        "jit_compile_s": None,
        "jit_compile_s_reps": None,
        "warmup_s": None,
        "extra": {},
        "rounds_detail": [],
    }


def aggregate_benchmark(bench_name, smoke, round_records):
    """Agrega las N repeticiones (rondas) de un benchmark en el esquema JSON v2."""
    spec = BENCH_BY_NAME[bench_name]
    times = []
    checksums = []
    checksum_kind = None
    size_str = spec["smoke_size"] if smoke else spec["campaign_size"]
    temps_before = []
    temps_after = []
    freqs_before = []
    freqs_after = []
    jit_times = []
    warmup_times = []
    merged_extra = {}
    errors = []
    skipped_reasons = []

    for rec in round_records:
        st = rec["status"]
        if st == "ok":
            if rec.get("time_s") is not None:
                times.append(rec["time_s"])
            if rec.get("checksum") is not None:
                checksums.append(rec["checksum"])
            if rec.get("checksum_kind"):
                checksum_kind = rec["checksum_kind"]
            if rec.get("size"):
                size_str = rec["size"]
            temps_before.append(rec.get("temp_c_before"))
            temps_after.append(rec.get("temp_c_after"))
            freqs_before.append(rec.get("freq_mhz_before"))
            freqs_after.append(rec.get("freq_mhz_after"))
            if rec.get("jit_compile_s") is not None:
                jit_times.append(rec["jit_compile_s"])
            if rec.get("warmup_s") is not None:
                warmup_times.append(rec["warmup_s"])
            if rec.get("extra"):
                merged_extra.update(rec["extra"])
        elif st == "skipped":
            skipped_reasons.append(rec.get("reason") or "skipped")
        else:
            errors.append(f"R{rec['round']}: {rec.get('error')}")
            temps_before.append(rec.get("temp_c_before"))
            temps_after.append(rec.get("temp_c_after"))
            freqs_before.append(rec.get("freq_mhz_before"))
            freqs_after.append(rec.get("freq_mhz_after"))

    if times:
        status = "ok"
        reason = None
        error_str = "; ".join(errors) if errors else None
    elif skipped_reasons and not errors:
        status = "skipped"
        reason = skipped_reasons[0]
        error_str = None
    else:
        status = "failed"
        reason = None
        error_str = "; ".join(errors) if errors else "unknown error"

    stats = summarize_times(times)
    jit_med = round(statistics.median(jit_times), 6) if jit_times else None
    warm_med = round(statistics.median(warmup_times), 6) if warmup_times else None

    return {
        "group": spec["group"],
        "heavy_mt": spec["heavy_mt"],
        "status": status,
        "reason": reason,
        "error": error_str,
        **stats,
        "size": size_str,
        "checksum": checksums[0] if checksums else None,
        "checksum_kind": checksum_kind,
        "checksums": checksums,
        "temp_c_before": temps_before,
        "temp_c_after": temps_after,
        "freq_mhz_before": freqs_before,
        "freq_mhz_after": freqs_after,
        "jit_compile_s": jit_med,
        "jit_compile_s_reps": [round(x, 6) for x in jit_times] if jit_times else None,
        "warmup_s": warm_med,
        "extra": merged_extra,
        "rounds_detail": round_records,
    }


def write_json_atomic(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp_path, path)


def build_and_save_env_json(
    out_dir,
    machine,
    env_label,
    variant,
    threads_mode,
    physical_cores,
    jit_mode,
    reps,
    smoke,
    benches,
    env_state,
    rotation_plan,
):
    out_path = os.path.join(out_dir, f"v2-{machine}-{env_label}-{variant}.json")

    meta = dict(env_state["meta"]) if env_state["meta"] else {
        "schema_version": SCHEMA_VERSION,
        "machine": machine,
        "env_label": env_label,
        "env_name": ENV_MAP[env_label],
        "seed": SEED,
    }
    meta["schema_version"] = SCHEMA_VERSION
    meta["machine"] = machine
    meta["env_label"] = env_label
    meta["env_name"] = ENV_MAP[env_label]
    meta["variant"] = variant
    meta["jit"] = jit_mode
    meta["threads_mode"] = threads_mode
    meta["threads_physical"] = physical_cores
    meta["reps"] = reps
    meta["smoke"] = bool(smoke)
    meta["seed"] = SEED
    meta["round"] = f"1..{reps}" if reps > 1 else 1
    meta["position"] = None
    meta["rotation_plan"] = rotation_plan
    meta["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    meta["libs_cargadas"] = sorted(env_state["libs_union"])
    if env_state["numba_info_best"] is not None:
        meta["numba_info"] = env_state["numba_info_best"]
    if env_state["svml_audit"] is not None:
        meta["svml_audit"] = env_state["svml_audit"]

    results = {}
    for bname in benches:
        if bname in env_state["skipped"]:
            results[bname] = env_state["skipped"][bname]
        elif bname in env_state["records"]:
            results[bname] = aggregate_benchmark(bname, smoke, env_state["records"][bname])

    write_json_atomic(out_path, {"meta": meta, "results": results})
    return out_path


def run_pass(
    *,
    pass_label,
    variant,
    envs,
    benches,
    machine,
    physical_cores,
    threads_mode,
    jit_mode,
    reps,
    smoke,
    cooldown_enabled,
    out_dir,
    conda_bin,
    timeout_s,
):
    """Ejecuta una pasada completa (ej. 'base', 'jit1' o 'ootb') con rotacion."""
    log(
        f"=== Iniciando pasada '{pass_label}' | machine={machine} (fisicos={physical_cores}) "
        f"| envs={envs} | benches={len(benches)} | reps={reps} | variant={variant} "
        f"| threads={threads_mode} | jit={jit_mode} | smoke={smoke} | cooldown={cooldown_enabled} ==="
    )

    states = {
        e: {
            "meta": None,
            "libs_union": set(),
            "numba_info_best": None,
            "svml_audit": None,
            "records": {},
            "skipped": {},
        }
        for e in envs
    }

    # En D (nogil-314t), Grupo 2 se marca skipped explicitamente
    if "D" in envs:
        for bname in benches:
            if BENCH_BY_NAME[bname]["group"] == 2:
                states["D"]["skipped"][bname] = make_skipped_entry(
                    bname, smoke, "no numba in this env"
                )

    # Si es pasada jit1, comprobar disponibilidad de sys._jit antes de correr
    if variant == "jit1":
        for e in envs:
            avail, err = probe_jit_available(conda_bin, ENV_MAP[e])
            if not avail:
                reason = f"CPython JIT not available in {ENV_MAP[e]} ({err})"
                log(f"AVISO: {reason}; se marcan cargas de Grupo 1 como skipped.")
                for bname in benches:
                    states[e]["skipped"][bname] = make_skipped_entry(bname, smoke, reason)
                out_path = build_and_save_env_json(
                    out_dir, machine, e, variant, threads_mode, physical_cores,
                    jit_mode, reps, smoke, benches, states[e], {},
                )
                log(f"Guardado (skipped): {out_path}")
                return 0, 0

    # Construir agenda de ejecuciones para saber cual es la ultima (no hacer cooldown al final)
    rotation_plan = {"g1_g3": {}, "g2": {}}
    schedule = []
    for r in range(1, reps + 1):
        envs_g13 = list(envs)
        envs_g2 = [e for e in envs if e != "D"]
        ord_g13 = get_round_order(envs_g13, r)
        ord_g2 = get_round_order(envs_g2, r)
        rotation_plan["g1_g3"][str(r)] = ord_g13
        rotation_plan["g2"][str(r)] = ord_g2

        for bname in benches:
            grp = BENCH_BY_NAME[bname]["group"]
            order = ord_g2 if grp == 2 else ord_g13
            for pos_idx, e in enumerate(order, 1):
                schedule.append((r, bname, e, pos_idx))

    total_runs = len(schedule)
    ok_count = 0
    fail_count = 0
    prev_round = None

    with tempfile.TemporaryDirectory(prefix="bench_v2_") as tmp_dir:
        for step_idx, (r, bname, e, pos_idx) in enumerate(schedule, 1):
            if r != prev_round:
                log(
                    f"--- Ronda {r}/{reps} | orden G1/G3={rotation_plan['g1_g3'][str(r)]} "
                    f"| orden G2={rotation_plan['g2'][str(r)]} ---"
                )
                prev_round = r

            spec = BENCH_BY_NAME[bname]
            log(
                f"[{step_idx}/{total_runs}] R{r} pos={pos_idx} | {e} ({ENV_MAP[e]}) "
                f"| {bname} (G{spec['group']})"
            )

            payload, launch_err = invoke_single_bench(
                conda_bin=conda_bin,
                env_label=e,
                bench_name=bname,
                machine=machine,
                physical_cores=physical_cores,
                threads_mode=threads_mode,
                jit_mode=jit_mode,
                smoke=smoke,
                round_idx=r,
                pos_idx=pos_idx,
                tmp_dir=tmp_dir,
                timeout_s=timeout_s,
            )

            if payload is not None and bname in payload.get("results", {}):
                child_meta = payload.get("meta", {})
                child_res = payload["results"][bname]

                st = states[e]
                if st["meta"] is None:
                    st["meta"] = child_meta
                st["libs_union"].update(child_meta.get("libs_cargadas") or [])
                nb_info = child_meta.get("numba_info")
                if nb_info and nb_info.get("threading_layer_active"):
                    st["numba_info_best"] = nb_info
                elif nb_info and st["numba_info_best"] is None:
                    st["numba_info_best"] = nb_info
                if child_meta.get("svml_audit") is not None:
                    st["svml_audit"] = child_meta["svml_audit"]

                rep_times = child_res.get("reps") or []
                rec = {
                    "round": r,
                    "position": pos_idx,
                    "status": child_res.get("status", "failed"),
                    "reason": child_res.get("reason"),
                    "error": child_res.get("error"),
                    "time_s": rep_times[0] if rep_times else None,
                    "size": child_res.get("size"),
                    "checksum": child_res.get("checksum"),
                    "checksum_kind": child_res.get("checksum_kind"),
                    "temp_c_before": child_res.get("temp_c_before"),
                    "temp_c_after": child_res.get("temp_c_after"),
                    "freq_mhz_before": child_res.get("freq_mhz_before"),
                    "freq_mhz_after": child_res.get("freq_mhz_after"),
                    "jit_compile_s": child_res.get("jit_compile_s"),
                    "warmup_s": child_res.get("warmup_s"),
                    "extra": child_res.get("extra") or {},
                    "timestamp_utc": child_meta.get("timestamp_utc"),
                    "cooldown": None,
                }
                if rec["status"] == "ok":
                    ok_count += 1
                    log(
                        f"  -> OK {rec['time_s']:.4f}s | chk={rec['checksum']} "
                        f"| T={rec['temp_c_before']}->{rec['temp_c_after']}C"
                    )
                elif rec["status"] == "skipped":
                    ok_count += 1
                    log(f"  -> SKIPPED ({rec['reason']})")
                else:
                    fail_count += 1
                    log(f"  -> FAILED: {rec['error']}")
            else:
                fail_count += 1
                err_msg = (launch_err or {}).get("error", "unknown subprocess failure")
                log(f"  -> FAILED (subproceso): {err_msg}")
                rec = {
                    "round": r,
                    "position": pos_idx,
                    "status": "failed",
                    "reason": None,
                    "error": err_msg,
                    "time_s": None,
                    "size": spec["smoke_size"] if smoke else spec["campaign_size"],
                    "checksum": None,
                    "checksum_kind": None,
                    "temp_c_before": None,
                    "temp_c_after": None,
                    "freq_mhz_before": None,
                    "freq_mhz_after": None,
                    "jit_compile_s": None,
                    "warmup_s": None,
                    "extra": {},
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "cooldown": None,
                }

            # Cooldown tras cargas multihilo pesadas (salvo la ultima ejecucion)
            is_last = step_idx == total_runs
            if spec["heavy_mt"] and not is_last and rec["status"] != "skipped":
                rec["cooldown"] = run_cooldown(machine, cooldown_enabled)

            states[e]["records"].setdefault(bname, []).append(rec)

            # Guardado incremental al terminar cada ronda (y al final)
            next_round = schedule[step_idx][0] if not is_last else None
            if is_last or next_round != r:
                for env_k in envs:
                    out_path = build_and_save_env_json(
                        out_dir, machine, env_k, variant, threads_mode, physical_cores,
                        jit_mode, reps, smoke, benches, states[env_k], rotation_plan,
                    )
                log(f"Checkpoint guardado tras ronda {r}/{reps} en {out_dir}")

    # Guardado final garantizado (incluso si todos los benchmarks de un env fueron skipped)
    for env_k in envs:
        out_path = build_and_save_env_json(
            out_dir, machine, env_k, variant, threads_mode, physical_cores,
            jit_mode, reps, smoke, benches, states[env_k], rotation_plan,
        )
        log(f"Resultado final [{env_k}/{variant}]: {out_path}")

    return ok_count, fail_count


def parse_only_benches(only_arg):
    if not only_arg:
        return list(BENCH_ORDER)
    raw = []
    for item in only_arg:
        raw.extend(part.strip() for part in item.split(",") if part.strip())
    unknown = [b for b in raw if b not in BENCH_BY_NAME]
    if unknown:
        raise ValueError(f"Benchmarks desconocidos en --only: {unknown}")
    # Preserva orden canonico sin duplicados
    wanted = set(raw)
    return [b for b in BENCH_ORDER if b in wanted]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Runner v2 de benchmarks Intel Python vs conda-forge vs Python 3.14/3.14t."
    )
    ap.add_argument(
        "--machine",
        required=True,
        choices=sorted(MACHINE_CONFIG.keys()),
        help="Maquina destino (define nucleos fisicos y politica de cooldown).",
    )
    ap.add_argument(
        "--envs",
        nargs="+",
        choices=["A", "B", "C", "D"],
        default=["A", "B", "C"],
        help="Ambientes a ejecutar (default: A B C; D solo Grupos 1 y 3).",
    )
    ap.add_argument(
        "--jit",
        choices=["off", "on", "both"],
        default="off",
        help="Variante PYTHON_JIT en C solo Grupo 1 (default: off; on=solo jit1; both=dos pasadas).",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Modo prueba rapida: 1 repeticion, tamanos reducidos, sin cooldown.",
    )
    ap.add_argument(
        "--reps",
        type=int,
        default=7,
        help="Numero de rondas/repeticiones (default: 7; --smoke lo fuerza a 1).",
    )
    ap.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Subconjunto de benchmarks separados por coma (o espacio).",
    )
    ap.add_argument(
        "--out-dir",
        default=DEFAULT_OUT_DIR,
        help=f"Directorio de salida JSON (default: {DEFAULT_OUT_DIR}).",
    )
    ap.add_argument(
        "--no-cooldown",
        action="store_true",
        help="Desactiva las pausas termicas.",
    )
    ap.add_argument(
        "--ootb",
        action="store_true",
        help="Subcorrida out-of-the-box (sin fijar hilos) SOLO en np_matmul y nb_raycast.",
    )
    ap.add_argument(
        "--conda",
        default=DEFAULT_CONDA,
        help=f"Ruta al binario conda (default: {DEFAULT_CONDA}).",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Timeout maximo por ejecucion individual en segundos (default: 1800).",
    )
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Deduplicar manteniendo orden
    envs = list(dict.fromkeys(args.envs))
    reps = 1 if args.smoke else max(1, args.reps)
    physical_cores = MACHINE_CONFIG[args.machine]["physical_cores"]
    cooldown_enabled = (not args.smoke) and (not args.no_cooldown)

    try:
        selected_benches = parse_only_benches(args.only)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    total_ok = 0
    total_fail = 0

    if args.ootb:
        ootb_benches = [b for b in OOTB_BENCHES if b in selected_benches]
        if not ootb_benches:
            print("Error: --ootb solo aplica a np_matmul y nb_raycast; --only los excluyo.", file=sys.stderr)
            return 2
        ok, fail = run_pass(
            pass_label="ootb",
            variant="ootb",
            envs=envs,
            benches=ootb_benches,
            machine=args.machine,
            physical_cores=physical_cores,
            threads_mode="ootb",
            jit_mode="off",
            reps=reps,
            smoke=args.smoke,
            cooldown_enabled=cooldown_enabled,
            out_dir=args.out_dir,
            conda_bin=args.conda,
            timeout_s=args.timeout,
        )
        total_ok += ok
        total_fail += fail
    else:
        if args.jit in ("off", "both"):
            ok, fail = run_pass(
                pass_label="base",
                variant="base",
                envs=envs,
                benches=selected_benches,
                machine=args.machine,
                physical_cores=physical_cores,
                threads_mode="physical",
                jit_mode="off",
                reps=reps,
                smoke=args.smoke,
                cooldown_enabled=cooldown_enabled,
                out_dir=args.out_dir,
                conda_bin=args.conda,
                timeout_s=args.timeout,
            )
            total_ok += ok
            total_fail += fail

        if args.jit in ("on", "both"):
            if "C" not in envs:
                log("AVISO: --jit on/both solo aplica al ambiente C (latest-314), que no esta en --envs; omitido.")
            else:
                g1_benches = [b for b in selected_benches if BENCH_BY_NAME[b]["group"] == 1]
                if not g1_benches:
                    log("AVISO: --jit on/both solo aplica a Grupo 1; ningun benchmark de Grupo 1 seleccionado.")
                else:
                    ok, fail = run_pass(
                        pass_label="jit1 (C Grupo 1)",
                        variant="jit1",
                        envs=["C"],
                        benches=g1_benches,
                        machine=args.machine,
                        physical_cores=physical_cores,
                        threads_mode="physical",
                        jit_mode="on",
                        reps=reps,
                        smoke=args.smoke,
                        cooldown_enabled=False,  # Grupo 1 es monohilo
                        out_dir=args.out_dir,
                        conda_bin=args.conda,
                        timeout_s=args.timeout,
                    )
                    total_ok += ok
                    total_fail += fail

    log(f"=== Fin run_v2.py | exitosos/skipped={total_ok} | fallidos={total_fail} ===")
    if total_ok == 0 and total_fail > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
