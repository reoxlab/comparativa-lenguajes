#!/usr/bin/env python3
"""Timed runner for the Cython N-body solver. Same JSON shape as nbody.py.
Usage: nbody_cy_run.py <ic_file> <eps> <dt> <steps> <reps>
Prints one JSON object on stdout.
"""
import json
import sys
import time

import numpy as np
import nbody_cy


def main():
    ic_file, eps, dt, steps, reps = (sys.argv[1], float(sys.argv[2]),
                                     float(sys.argv[3]), int(sys.argv[4]),
                                     int(sys.argv[5]))
    data = np.loadtxt(ic_file, comments="#")
    m = np.ascontiguousarray(data[:, 0])
    x0 = np.ascontiguousarray(data[:, 1:4])
    v0 = np.ascontiguousarray(data[:, 4:7])
    n = len(m)
    # calentamiento: 10 pasos sin medir
    nbody_cy.run_nbody(x0, v0, m, eps, dt, 10)
    times = []
    e0 = e1 = 0.0
    x = v = None
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        x, v, e0, e1 = nbody_cy.run_nbody(x0, v0, m, eps, dt, steps)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    closure = None
    if n == 2:
        closure = float(np.max(np.abs(x - x0)))
    out = {
        "language": "Cython",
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
