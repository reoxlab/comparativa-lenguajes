"""Diagnostico VRAM HAL (RTX 3050 Laptop 4 GB) - round-trip CuPy int64.
Reproduce el hallazgo del plan 04 (arange int64 H2D->D2H) y mapea
las direcciones que fallan. Solo lectura/escritura de VRAM, sin
cambios de hardware, driver ni relojes permanentes.
Uso: conda run -n jax-gpu python vram_diag.py <fase>  (fase = cold|patterns|chunks|hot|cool)
"""
import sys, json, time, subprocess, os
import numpy as np
import cupy as cp

OUT = os.path.expanduser("~/gpu-benchmarks/resultados/gpu/vram-diag")
os.makedirs(OUT, exist_ok=True)

def temp_now():
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.mem,clocks.sm,power.draw",
                                     "--format=csv,noheader"], text=True).strip()
        t, m, s, p = [x.strip() for x in o.split(",")]
        return {"temp_c": int(t.replace(" C", "")), "mem_mhz": int(m.replace(" MHz", "")),
                "sm_mhz": int(s.replace(" MHz", "")), "power_w": float(p.replace(" W", ""))}
    except Exception as e:
        return {"temp_c": None, "error": str(e)}

def build(pattern, n, seed=12345):
    if pattern == "arange":
        return np.arange(n, dtype=np.int64)
    if pattern == "zeros":
        return np.zeros(n, dtype=np.int64)
    if pattern == "ones":      # todos los bits a 1
        return np.full(n, -1, dtype=np.int64)
    if pattern == "random":
        rng = np.random.default_rng(seed)
        return rng.integers(-(2**62), 2**62, size=n, dtype=np.int64)
    if pattern == "alt55":
        return np.full(n, 0x5555555555555555, dtype=np.int64)
    if pattern == "altAA":
        return np.full(n, np.int64(-0x5555555555555556), dtype=np.int64)  # 0xAAAA...
    if pattern == "walk":      # un solo bit a 1, ciclando 0..63
        k = (np.arange(n, dtype=np.int64) % 64)
        return (np.int64(1) << k).astype(np.int64)
    if pattern == "arange_off":  # lo construye el llamador
        raise ValueError("usar build_off")
    raise ValueError(pattern)

def roundtrip(h, tag):
    """h: host int64 array. Devuelve dict con conteos y mapa."""
    t0 = temp_now()
    d = cp.asarray(h)
    cp.cuda.Stream.null.synchronize()
    back = cp.asnumpy(d)
    cp.cuda.Stream.null.synchronize()
    t1 = temp_now()
    del d, back
    # re-leer back antes de borrar: rehacer comparacion arriba
    return t0, t1

def run_one(h, tag, save_idx=True):
    t0 = temp_now()
    d = cp.asarray(h)
    cp.cuda.Stream.null.synchronize()
    back = cp.asnumpy(d)
    cp.cuda.Stream.null.synchronize()
    t1 = temp_now()
    bad = np.nonzero(back != h)[0]
    n_bad = int(len(bad))
    res = {"test": tag, "n_elem": int(h.size), "gib": round(h.nbytes / 2**30, 4),
           "temp_before": t0, "temp_after": t1, "n_bad_elem": n_bad,
           "bad_frac": n_bad / h.size if h.size else 0.0}
    if n_bad:
        xor = (back[bad] ^ h[bad]).astype(np.uint64)
        res["n_bit_errors"] = int(sum(int(v).bit_count() for v in xor))
        res["bad_idx_min"] = int(bad.min()); res["bad_idx_max"] = int(bad.max())
        res["bad_idx_first20"] = [int(i) for i in bad[:20]]
        res["examples"] = [{"idx": int(i), "expected": int(h[i]), "read": int(back[i]),
                            "xor_hex": hex(int(back[i] ^ h[i]))} for i in bad[:10]]
        # histograma por bloques de 64 MiB (8_388_608 elem int64)
        binsz = 8_388_608
        nbins = (h.size + binsz - 1) // binsz
        hist, _ = np.histogram(bad, bins=np.arange(nbins + 1) * binsz)
        res["hist_64mib_bins"] = [int(x) for x in hist]
        res["hist_64mib_range_mib"] = [[int(i * 64), int((i + 1) * 64)] for i in range(nbins)]
        if save_idx:
            np.savez_compressed(os.path.join(OUT, f"badidx_{tag}.npz"),
                                bad_idx=bad.astype(np.int64),
                                expected=h[bad].astype(np.int64),
                                read=back[bad].astype(np.int64))
    else:
        res["n_bit_errors"] = 0
    del d
    print(json.dumps(res, indent=1), flush=True)
    return res

def heat(seconds=90):
    print(f"Calentando GPU {seconds}s con matmul CuPy 4096x4096 fp32...", flush=True)
    a = cp.random.randn(4096, 4096, dtype=cp.float32)
    b = cp.random.randn(4096, 4096, dtype=cp.float32)
    t_end = time.time() + seconds
    while time.time() < t_end:
        c = cp.matmul(a, b)
        cp.cuda.Stream.null.synchronize()
    print("temp tras calentar:", temp_now(), flush=True)
    del a, b, c

def main():
    fase = sys.argv[1] if len(sys.argv) > 1 else "cold"
    print("CuPy", cp.__version__, "| device:", cp.cuda.runtime.getDeviceProperties(0)["name"], flush=True)
    print("temp inicial:", temp_now(), flush=True)
    results = []
    N025 = 33_554_432   # 0.25 GiB int64
    N10 = 134_217_728   # 1.0 GiB int64
    if fase == "cold":
        results.append(run_one(build("arange", N025), "cold_arange_025GiB_run1"))
        results.append(run_one(build("arange", N025), "cold_arange_025GiB_run2"))
        results.append(run_one(build("arange", N10), "cold_arange_10GiB"))
    elif fase == "patterns":
        for pat in ["zeros", "ones", "random", "alt55", "altAA", "walk"]:
            results.append(run_one(build(pat, N025), f"cold_{pat}_025GiB"))
    elif fase == "chunks":
        # 8 x 128 MiB secuenciales, arange global (offset = i*N128)
        N128 = 16_777_216  # 128 MiB int64
        for i in range(8):
            h = np.arange(i * N128, (i + 1) * N128, dtype=np.int64)
            results.append(run_one(h, f"cold_chunk128MiB_{i}_off{i * 128}MiB"))
        # 4 x 256 MiB simultaneas, arange global
        N256 = 33_554_432
        t0 = temp_now()
        bufs = []
        for i in range(4):
            h = np.arange(i * N256, (i + 1) * N256, dtype=np.int64)
            bufs.append((h, cp.asarray(h)))
        cp.cuda.Stream.null.synchronize()
        t1 = temp_now()
        for i, (h, d) in enumerate(bufs):
            back = cp.asnumpy(d)
            bad = np.nonzero(back != h)[0]
            r = {"test": f"cold_simul256MiB_chunk{i}", "n_elem": int(h.size),
                 "gib": 0.25, "temp_before": t0, "temp_after": t1,
                 "n_bad_elem": int(len(bad)), "bad_frac": len(bad) / h.size}
            if len(bad):
                r["bad_idx_min"] = int(bad.min()); r["bad_idx_max"] = int(bad.max())
                r["bad_local_first20"] = [int(x) for x in bad[:20]]
                np.savez_compressed(os.path.join(OUT, f"badidx_simul256MiB_chunk{i}.npz"),
                                    bad_idx=bad.astype(np.int64))
            print(json.dumps(r, indent=1), flush=True)
            results.append(r)
            del d
        # reuso secuencial del mismo tamanio: 4 veces 256 MiB arange desde 0
        for rep in range(4):
            results.append(run_one(build("arange", N256), f"cold_reuse256MiB_rep{rep}"))
    elif fase == "hot":
        heat(90)
        results.append(run_one(build("arange", N025), "hot_arange_025GiB"))
        results.append(run_one(build("arange", N10), "hot_arange_10GiB"))
    elif fase == "cool":
        results.append(run_one(build("arange", N025), "cool_arange_025GiB"))
        results.append(run_one(build("arange", N10), "cool_arange_10GiB"))
    else:
        raise SystemExit(f"fase desconocida: {fase}")
    with open(os.path.join(OUT, f"vram_diag_{fase}.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"FASE {fase} COMPLETA: {sum(r[n_bad_elem] for r in results)} errores-elem en total", flush=True)

if __name__ == "__main__":
    main()
