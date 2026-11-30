#!/usr/bin/env python3
"""N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
Variante Numba de la serie comparativa de lenguajes (Fase 1).
Mismo CLI y mismo JSON que nbody.py; los bucles calientes van con @njit.
Uso: nbody_numba.py <ic_file> <eps> <dt> <steps> <reps>
El archivo de CI tiene lineas '# ...' y una linea por cuerpo:
m x y z vx vy vz. Imprime un objeto JSON en stdout.
"""
import json
import math
import sys
import time

import numpy as np
from numba import njit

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


@njit(cache=False)
def accel_nb(x, m, eps2, a):
    # Bucle por pares i<j con tercera ley de Newton (la mitad de pares,
    # igual que nbody.c / nbody_cy.pyx) y 1/sqrt(r2) al cubo en vez de
    # r2**-1.5 (pow bloquea la vectorizacion y cuesta ~4x por par).
    n = x.shape[0]
    for i in range(n):
        a[i, 0] = 0.0
        a[i, 1] = 0.0
        a[i, 2] = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx0 = x[j, 0] - x[i, 0]
            dx1 = x[j, 1] - x[i, 1]
            dx2 = x[j, 2] - x[i, 2]
            r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + eps2
            inv_r = 1.0 / math.sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            si = m[j] * inv_r3  # G = 1
            sj = m[i] * inv_r3
            a[i, 0] += si * dx0
            a[i, 1] += si * dx1
            a[i, 2] += si * dx2
            a[j, 0] -= sj * dx0
            a[j, 1] -= sj * dx1
            a[j, 2] -= sj * dx2


@njit(cache=False)
def energy_nb(x, v, m, eps2):
    n = x.shape[0]
    ke = 0.0
    for i in range(n):
        ke += 0.5 * m[i] * (v[i, 0] * v[i, 0] + v[i, 1] * v[i, 1]
                            + v[i, 2] * v[i, 2])
    pe = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j, 0] - x[i, 0]
            dy = x[j, 1] - x[i, 1]
            dz = x[j, 2] - x[i, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz + eps2)
            pe -= G * m[i] * m[j] / r
    return ke + pe


@njit(cache=False)
def step_nb(x, v, a, m, eps2, dt):
    n = x.shape[0]
    hdt = 0.5 * dt
    for i in range(n):
        v[i, 0] += a[i, 0] * hdt
        v[i, 1] += a[i, 1] * hdt
        v[i, 2] += a[i, 2] * hdt
        x[i, 0] += v[i, 0] * dt
        x[i, 1] += v[i, 1] * dt
        x[i, 2] += v[i, 2] * dt
    accel_nb(x, m, eps2, a)
    for i in range(n):
        v[i, 0] += a[i, 0] * hdt
        v[i, 1] += a[i, 1] * hdt
        v[i, 2] += a[i, 2] * hdt


def main():
    ic_file, eps, dt, steps, reps = (sys.argv[1], float(sys.argv[2]),
                                     float(sys.argv[3]), int(sys.argv[4]),
                                     int(sys.argv[5]))
    eps2 = eps * eps
    m, x0, v0 = read_ic(ic_file)
    m = np.ascontiguousarray(m)
    x0 = np.ascontiguousarray(x0)
    v0 = np.ascontiguousarray(v0)
    n = len(m)
    a = np.zeros((n, 3))
    accel_nb(x0, m, eps2, a)
    e0 = energy_nb(x0, v0, m, eps2)
    # calentamiento: 10 pasos sin medir (misma ruta de codigo; aqui compila Numba)
    x, v = x0.copy(), v0.copy()
    a = np.zeros((n, 3))
    accel_nb(x, m, eps2, a)
    for _ in range(10):
        step_nb(x, v, a, m, eps2, dt)
    times = []
    e1 = e0
    for _ in range(reps):
        x, v = x0.copy(), v0.copy()
        a = np.zeros((n, 3))
        accel_nb(x, m, eps2, a)
        t0 = time.perf_counter_ns()
        for _ in range(steps):
            step_nb(x, v, a, m, eps2, dt)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
        e1 = energy_nb(x, v, m, eps2)
    closure = None
    if n == 2:
        closure = float(np.max(np.abs(x - x0)))
    out = {
        "language": "Numba",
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
