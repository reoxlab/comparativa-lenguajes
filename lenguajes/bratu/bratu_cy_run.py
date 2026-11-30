#!/usr/bin/env python3
"""Timed runner for the Cython Bratu solver. Same JSON shape as bratu.py.
Usage: bratu_cy_run.py <lambda> <N> <reps>
Prints one JSON object on stdout.
"""
import json
import math
import sys
import time

import numpy as np
import bratu_cy

BETA = {1.0: 0.758582299525377, 2.0: 1.178775526938701, 3.5: 2.275926831419173}
TOL = 1e-10
MAXIT = 50


def u_exact(x, beta):
    return -2.0 * math.log(math.cosh(beta * (x - 0.5)) / math.cosh(beta * 0.5))


def jnum(v):
    """JSON number: finite -> float, otherwise null (NaN/inf no son JSON válido)."""
    return v if (v is None or math.isfinite(v)) else None


def main():
    lam = float(sys.argv[1])
    n = int(sys.argv[2])
    reps = int(sys.argv[3])
    beta = BETA.get(lam)
    u, it, res = bratu_cy.solve_bratu(lam, n)  # warmup, untimed
    times = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        u, it, res = bratu_cy.solve_bratu(lam, n)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    h = 1.0 / (n + 1)
    x = np.arange(1, n + 1) * h
    out = {
        "language": "Cython",
        "lambda": lam,
        "N": n,
        "tol": TOL,
        "maxit": MAXIT,
        "reps": reps,
        "times_s": times,
        "iterations": it,
        "residual": jnum(res),
        "converged": bool(res < TOL),
        "umax": jnum(float(np.max(u))),
        "checksum": jnum(float(np.sum(u))),
    }
    if beta is not None:
        uex = np.array([u_exact(xi, beta) for xi in x])
        out["max_abs_err"] = jnum(float(np.max(np.abs(u - uex))))
        out["umax_exact"] = 2.0 * math.log(math.cosh(beta * 0.5))
    else:
        out["max_abs_err"] = None
        out["umax_exact"] = None
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
