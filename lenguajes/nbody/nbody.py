#!/usr/bin/env python3
"""N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
Uso: nbody.py <ic_file> <eps> <dt> <steps> <reps>
El archivo de CI tiene lineas '# ...' y una linea por cuerpo:
m x y z vx vy vz. Imprime un objeto JSON en stdout.
"""
import json
import sys
import time

import numpy as np

G = 1.0


def read_ic(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([float(t) for t in line.split()])
    a = np.array(rows, dtype=float)
    return a[:, 0], a[:, 1:4].copy(), a[:, 4:7].copy()


def accel(x, m, eps2):
    dx = x[:, None, :] - x[None, :, :]          # (N, N, 3), dx[i,j] = x_i - x_j
    r2 = (dx ** 2).sum(axis=-1) + eps2
    np.fill_diagonal(r2, np.inf)                # sin auto-interacción (evita 0*inf con eps=0)
    inv_r3 = r2 ** -1.5
    w = inv_r3 * m[None, :]                     # peso con la masa del cuerpo j
    # a_i = sum_j G m_j (x_j - x_i) inv_r3 = -sum_j G m_j dx[i,j] inv_r3
    return -(dx * w[:, :, None]).sum(axis=1) * G


def energy(x, v, m, eps2):
    ke = 0.5 * float((m[:, None] * v ** 2).sum())
    dx = x[:, None, :] - x[None, :, :]
    r = np.sqrt((dx ** 2).sum(axis=-1) + eps2)
    np.fill_diagonal(r, np.inf)
    iu = np.triu_indices(len(x), k=1)
    pe = -float((G * m[iu[0]] * m[iu[1]] / r[iu]).sum())
    return ke + pe


def step(x, v, a, m, eps2, dt):
    v += a * (dt * 0.5)
    x += v * dt
    a = accel(x, m, eps2)
    v += a * (dt * 0.5)
    return a


def main():
    ic_file, eps, dt, steps, reps = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    eps2 = eps * eps
    m, x0, v0 = read_ic(ic_file)
    n = len(m)
    a = accel(x0, m, eps2)
    e0 = energy(x0, v0, m, eps2)
    # calentamiento: 10 pasos sin medir
    x, v = x0.copy(), v0.copy()
    a = accel(x, m, eps2)
    for _ in range(10):
        a = step(x, v, a, m, eps2, dt)
    times = []
    e1 = e0
    for _ in range(reps):
        x, v = x0.copy(), v0.copy()
        a = accel(x, m, eps2)
        t0 = time.perf_counter_ns()
        for _ in range(steps):
            a = step(x, v, a, m, eps2, dt)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
        e1 = energy(x, v, m, eps2)
    closure = None
    if n == 2:
        closure = float(np.max(np.abs(x - x0)))
    out = {
        "language": "Python",
        "N": n,
        "steps": steps,
        "dt": dt,
        "eps": eps,
        "reps": reps,
        "times_s": times,
        "E_initial": e0,
        "E_final": e1,
        "rel_drift": abs(e1 - e0) / abs(e0),
        "closure_err": closure,
        "checksum": float(x.sum() + e1),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
