#!/usr/bin/env python3
"""Benchmark: Numba Intel vs normal + Intel Python vs Python conda.

Compara 4 ambientes (mismo codigo, mismos tamanos, misma semilla):
  - numba-normal:     Python stock conda-forge + numpy/scipy conda-forge + numba actual
  - numba-intel:      Python stock + numpy/scipy conda-forge + numba 0.59.1 del canal intel (TBB + SVML)
  - intel-python:     Python + numpy + scipy del canal intel (MKL) + numba actual
  - numba-normal-059: control, mismas versiones que numba-intel pero builds conda-forge

Metodologia:
  - Semilla fija (12345) en todos los datos. Mismos tamanos en todos los envs.
  - Warmup (sin medir) antes de cada carga: compila los kernels njit y arranca
    los pools de hilos BLAS/numba. La compilacion JIT NO se mide.
  - Cada carga se repite --reps veces (def. 3); se reporta mediana, media y
    desviacion estandar de las repeticiones (no solo el mejor tiempo).
  - Se mide solo el kernel, con time.perf_counter(); la generacion de datos
    queda fuera de la medicion.
  - Los hilos los decide cada libreria por defecto (todos los nucleos).

Uso:
  python benchmark_numba.py [--reps 3] [--quick] [--out resultados.json]
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import scipy
import numba
from numba import njit, prange

SEED = 12345


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- datos -----
def track_segments(nseg=64):
    """Pista cerrada (rectangulo redondeado) como segmentos (nseg, 2, 2)."""
    t = np.linspace(0, 2 * np.pi, nseg, endpoint=False)
    # rectangulo redondeado 100 x 60 con esquinas suaves
    x = 50 * np.sign(np.cos(t)) * np.minimum(1.0, np.abs(np.cos(t)) * 1.4)
    y = 30 * np.sign(np.sin(t)) * np.minimum(1.0, np.abs(np.sin(t)) * 1.4)
    pts = np.stack([x, y], axis=1)
    seg = np.stack([pts, np.roll(pts, -1, axis=0)], axis=1)
    return seg


def make_poses(rng, nposes):
    """Poses aleatorias (x, y, theta) dentro del area de la pista."""
    x = rng.uniform(-45, 45, nposes)
    y = rng.uniform(-25, 25, nposes)
    th = rng.uniform(-np.pi, np.pi, nposes)
    return np.stack([x, y, th], axis=1)


RAY_ANGLES = np.deg2rad(np.array([-85, -50, -22, 0, 22, 50, 85], dtype=np.float64))
RAY_COS = np.cos(RAY_ANGLES)
RAY_SIN = np.sin(RAY_ANGLES)


@njit(parallel=True, fastmath=True)
def raycast_kernel(poses, seg, rmax, out):
    n = poses.shape[0]
    nseg = seg.shape[0]
    for i in prange(n):
        px, py, th = poses[i, 0], poses[i, 1], poses[i, 2]
        ct, st = np.cos(th), np.sin(th)
        for r in range(7):
            # direccion del rayo r en el mundo
            dx = ct * RAY_COS[r] - st * RAY_SIN[r]
            dy = st * RAY_COS[r] + ct * RAY_SIN[r]
            best = rmax
            for s in range(nseg):
                ax, ay = seg[s, 0, 0], seg[s, 0, 1]
                bx, by = seg[s, 1, 0], seg[s, 1, 1]
                ex, ey = bx - ax, by - ay
                den = dx * ey - dy * ex
                if den == 0.0:
                    continue
                t = ((ax - px) * ey - (ay - py) * ex) / den
                u = ((ax - px) * dy - (ay - py) * dx) / den
                if t > 0.0 and 0.0 <= u <= 1.0 and t < best:
                    best = t
            out[i, r] = best


def raycast_reference(poses, seg, rmax):
    """Referencia vectorizada en numpy (solo para verificar, pocas poses)."""
    n = poses.shape[0]
    out = np.full((n, 7), rmax)
    for r in range(7):
        th = poses[:, 2]
        dx = np.cos(th) * RAY_COS[r] - np.sin(th) * RAY_SIN[r]
        dy = np.sin(th) * RAY_COS[r] + np.cos(th) * RAY_SIN[r]
        for s in range(seg.shape[0]):
            ax, ay = seg[s, 0]
            bx, by = seg[s, 1]
            ex, ey = bx - ax, by - ay
            den = dx * ey - dy * ex
            ok = den != 0
            t = np.where(ok, ((ax - poses[:, 0]) * ey - (ay - poses[:, 1]) * ex) / np.where(ok, den, 1), np.inf)
            u = np.where(ok, ((ax - poses[:, 0]) * dy - (ay - poses[:, 1]) * dx) / np.where(ok, den, 1), -1)
            hit = ok & (t > 0) & (u >= 0) & (u <= 1)
            out[:, r] = np.where(hit, np.minimum(out[:, r], np.where(hit, t, rmax)), out[:, r])
    return out


@njit(parallel=True, fastmath=True)
def trans_fast(x, y):
    for i in prange(x.shape[0]):
        v = x[i]
        y[i] = np.sin(v) + np.cos(v) + np.exp(v * 0.001) + np.sqrt(np.abs(v))


@njit(parallel=True, fastmath=False)
def trans_nofast(x, y):
    for i in prange(x.shape[0]):
        v = x[i]
        y[i] = np.sin(v) + np.cos(v) + np.exp(v * 0.001) + np.sqrt(np.abs(v))


@njit(parallel=True, fastmath=True)
def stencil(a, b, iters):
    n, m = a.shape
    for _ in range(iters):
        for i in prange(1, n - 1):
            for j in range(1, m - 1):
                b[i, j] = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])
        for i in prange(1, n - 1):
            for j in range(1, m - 1):
                a[i, j] = b[i, j]


@njit(parallel=True, fastmath=True)
def mandelbrot(width, height, maxiter, out):
    for py in prange(height):
        for px in range(width):
            cx = -2.0 + 3.0 * px / width
            cy = -1.5 + 3.0 * py / height
            zx, zy = 0.0, 0.0
            it = 0
            while zx * zx + zy * zy < 4.0 and it < maxiter:
                zx, zy = zx * zx - zy * zy + cx, 2.0 * zx * zy + cy
                it += 1
            out[py, px] = it


# ---------------------------------------------------------------- cargas -----
def timed(fn, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def summarize(times):
    return {
        "reps": [round(t, 4) for t in times],
        "median": round(statistics.median(times), 4),
        "mean": round(statistics.mean(times), 4),
        "stdev": round(statistics.stdev(times), 4) if len(times) > 1 else 0.0,
        "min": round(min(times), 4),
        "unit": "s",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="tamanos pequenos, 1 rep (prueba)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    reps = 1 if args.quick else args.reps
    q = args.quick

    # tamanos (quick reduce ~10x)
    GEN = 3 if q else 30            # generaciones equivalentes
    POSES_PER_GEN = 12000 if q else 120000   # 200 coches x 600 pasos
    NSEG = 64
    NTRANS = 3_000_000 if q else 30_000_000
    STEN_N, STEN_IT = (1000, 5) if q else (4000, 20)
    MB_W, MB_H, MB_IT = (1000, 750, 50) if q else (4000, 3000, 200)
    MM = 2000 if q else 6000
    SOLVE_N = 2000 if q else 5000
    EIG_N = 1000 if q else 2500
    SVD_M, SVD_N = (1000, 800) if q else (3000, 2000)
    FFT_N = 1024 if q else 4096
    SP_N = 50000 if q else 200000
    SP_NNZ = 500_000 if q else 5_000_000
    SP_MATVEC = 20 if q else 100
    POISSON_N = 100 if q else 200
    ROSEN_N = 100 if q else 300

    rng = np.random.default_rng(SEED)
    meta = {
        "machine": platform.node(),
        "cpu": open("/proc/cpuinfo").read().split("model name")[1].split(":")[1].split("\n")[0].strip(),
        "nproc": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "env": os.environ.get("CONDA_DEFAULT_ENV", "?"),
        "seed": SEED,
        "reps": reps,
        "quick": q,
    }
    log(f"== benchmark en {meta['machine']} | {meta['cpu']} | {meta['nproc']} hilos | env {meta['env']} | numba {meta['numba']} numpy {meta['numpy']} scipy {meta['scipy']}")
    results = {}

    # ---- (a) raycast neuro-autos ----
    seg = track_segments(NSEG)
    poses = make_poses(rng, GEN * POSES_PER_GEN)
    out = np.empty((poses.shape[0], 7))
    raycast_kernel(poses[:1000], seg, 200.0, out[:1000])  # warmup/compila
    ref = raycast_reference(poses[:50], seg, 200.0)
    err = np.abs(out[:50] - ref).max()
    log(f"(a) raycast: verificacion vs referencia numpy, error max = {err:.2e}")
    assert err < 1e-6, "raycast no coincide con la referencia"
    nrays = int(poses.shape[0] * 7)
    t = timed(lambda: raycast_kernel(poses, seg, 200.0, out), reps)
    results["a_raycast"] = summarize(t)
    results["a_raycast"].update({"size": f"{GEN} gen x 200 coches x 600 pasos x 7 rayos = {nrays} rayos, {NSEG} segmentos", "rays": nrays})
    log(f"(a) raycast {nrays} rayos: mediana {results['a_raycast']['median']} s")

    # ---- (b) trascendentes ----
    x = rng.random(NTRANS)
    y = np.empty_like(x)
    trans_fast(x[:1000], y[:1000])
    trans_nofast(x[:1000], y[:1000])
    t = timed(lambda: trans_fast(x, y), reps)
    results["b_trans_fastmath"] = summarize(t)
    results["b_trans_fastmath"].update({"size": f"{NTRANS} elementos, sin+cos+exp+sqrt, fastmath=True"})
    log(f"(b1) trascendentes fastmath: mediana {results['b_trans_fastmath']['median']} s")
    t = timed(lambda: trans_nofast(x, y), reps)
    results["b_trans_nofastmath"] = summarize(t)
    results["b_trans_nofastmath"].update({"size": f"{NTRANS} elementos, sin+cos+exp+sqrt, fastmath=False"})
    log(f"(b2) trascendentes nofastmath: mediana {results['b_trans_nofastmath']['median']} s")
    del x, y

    # ---- (c) stencil ----
    a = rng.random((STEN_N, STEN_N))
    b = np.empty_like(a)
    stencil(a[:100, :100].copy(), b[:100, :100].copy(), 2)
    t = timed(lambda: stencil(a, b, STEN_IT), reps)
    results["c_stencil"] = summarize(t)
    results["c_stencil"].update({"size": f"malla {STEN_N}x{STEN_N}, {STEN_IT} iteraciones"})
    log(f"(c) stencil: mediana {results['c_stencil']['median']} s")
    del a, b

    # ---- (d) mandelbrot ----
    mb = np.empty((MB_H, MB_W), dtype=np.int64)
    mandelbrot(100, 75, 10, np.empty((75, 100), dtype=np.int64))
    t = timed(lambda: mandelbrot(MB_W, MB_H, MB_IT, mb), reps)
    results["d_mandelbrot"] = summarize(t)
    results["d_mandelbrot"].update({"size": f"{MB_W}x{MB_H}, maxiter {MB_IT}", "pixels": MB_W * MB_H})
    log(f"(d) mandelbrot: mediana {results['d_mandelbrot']['median']} s")
    del mb

    # ---- (e) matmul ----
    A = rng.random((MM, MM))
    B = rng.random((MM, MM))
    _ = A[:100, :100] @ B[:100, :100]
    t = timed(lambda: A @ B, reps)
    results["e_matmul"] = summarize(t)
    results["e_matmul"].update({"size": f"{MM}x{MM} float64", "flops": 2 * MM ** 3})
    log(f"(e) matmul: mediana {results['e_matmul']['median']} s")

    # ---- (f) linalg ----
    As = rng.random((SOLVE_N, SOLVE_N))
    bs = rng.random(SOLVE_N)
    _ = np.linalg.solve(As[:100, :100], bs[:100])
    t = timed(lambda: np.linalg.solve(As, bs), reps)
    results["f_solve"] = summarize(t)
    results["f_solve"].update({"size": f"{SOLVE_N}x{SOLVE_N}"})
    log(f"(f1) solve: mediana {results['f_solve']['median']} s")
    Ae = rng.random((EIG_N, EIG_N))
    _ = np.linalg.eigvals(Ae[:100, :100])
    t = timed(lambda: np.linalg.eigvals(Ae), reps)
    results["f_eig"] = summarize(t)
    results["f_eig"].update({"size": f"{EIG_N}x{EIG_N} eigvals"})
    log(f"(f2) eig: mediana {results['f_eig']['median']} s")
    Au = rng.random((SVD_M, SVD_N))
    _ = np.linalg.svd(Au[:100, :100], full_matrices=False)
    t = timed(lambda: np.linalg.svd(Au, full_matrices=False), reps)
    results["f_svd"] = summarize(t)
    results["f_svd"].update({"size": f"{SVD_M}x{SVD_N} svd"})
    log(f"(f3) svd: mediana {results['f_svd']['median']} s")
    del A, B, As, bs, Ae, Au

    # ---- (g) FFT ----
    F = rng.random((FFT_N, FFT_N))
    _ = np.fft.fft2(F[:128, :128])
    t = timed(lambda: np.fft.fft2(F), reps)
    results["g_fft2"] = summarize(t)
    results["g_fft2"].update({"size": f"fft2 {FFT_N}x{FFT_N} float64"})
    log(f"(g) fft2: mediana {results['g_fft2']['median']} s")
    del F

    # ---- (h) sparse ----
    from scipy import sparse
    from scipy.sparse import linalg as spla
    # Construccion manual: sparse.random() intenta reservar un arreglo int64 de
    # SP_N**2 elementos (298 GiB con SP_N=200000) y revienta con _ArrayMemoryError.
    # Generamos los indices directamente con el mismo seed.
    rng_sp = np.random.default_rng(SEED)
    rows = rng_sp.integers(0, SP_N, size=SP_NNZ)
    cols = rng_sp.integers(0, SP_N, size=SP_NNZ)
    dat = rng_sp.random(SP_NNZ)
    S = sparse.csr_matrix((dat, (rows, cols)), shape=(SP_N, SP_N))
    S.sum_duplicates()
    v = rng.random(SP_N)
    _ = S @ v
    t = timed(lambda: [S @ v for _ in range(SP_MATVEC)], reps)
    results["h_sparse_matvec"] = summarize(t)
    results["h_sparse_matvec"].update({"size": f"CSR {SP_N}x{SP_N}, {SP_NNZ} nnz, {SP_MATVEC} matvec por rep"})
    log(f"(h1) sparse matvec: mediana {results['h_sparse_matvec']['median']} s")
    from scipy.sparse import diags
    n = POISSON_N
    main = 4 * np.ones(n * n)
    off = -np.ones(n * n - 1)
    off[n - 1::n] = 0
    L = diags([main, off, off, -np.ones(n * n - n), -np.ones(n * n - n)], [0, 1, -1, n, -n], format="csc")
    rhs = rng.random(n * n)
    _ = spla.spsolve(L[:100, :100], rhs[:100])
    t = timed(lambda: spla.spsolve(L, rhs), reps)
    results["h_sparse_spsolve"] = summarize(t)
    results["h_sparse_spsolve"].update({"size": f"Poisson {n}x{n} = {n*n} incognitas, spsolve"})
    log(f"(h2) sparse spsolve: mediana {results['h_sparse_spsolve']['median']} s")
    del S, v, L, rhs

    # ---- (i) optimize ----
    from scipy.optimize import minimize
    def rosen(x):
        return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
    x0 = np.full(ROSEN_N, 0.5)
    _ = minimize(rosen, np.full(10, 0.5), method="L-BFGS-B", options={"maxiter": 20})
    t = timed(lambda: minimize(rosen, x0, method="L-BFGS-B"), reps)
    results["i_rosenbrock"] = summarize(t)
    results["i_rosenbrock"].update({"size": f"Rosenbrock n={ROSEN_N}, L-BFGS-B"})
    log(f"(i) rosenbrock: mediana {results['i_rosenbrock']['median']} s")

    # hilos cargados al final (TBB/OpenMP/SVML)
    maps = open("/proc/self/maps").read()
    libs = sorted(set(l.split()[-1] for l in maps.splitlines() if ".so" in l and ("tbb" in l or "iomp" in l or "gomp" in l or "svml" in l or "mkl" in l)))
    meta["libs_cargadas"] = libs
    meta["numba_threads"] = numba.get_num_threads()

    data = {"meta": meta, "results": results}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(data, fh, indent=2)
        log(f"resultados guardados en {args.out}")
    print(json.dumps({k: v.get("median") for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
