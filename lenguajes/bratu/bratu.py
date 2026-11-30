#!/usr/bin/env python3
"""Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
FD + Newton, scipy.sparse tridiagonal solve. Reference method, Fase 1.
Usage: bratu.py <lambda> <N> <reps>
Prints one JSON object on stdout.
"""
import json
import math
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

BETA = {1.0: 0.758582299525377, 2.0: 1.178775526938701, 3.5: 2.275926831419173}
TOL = 1e-10
MAXIT = 50


def u_exact(x, beta):
    return -2.0 * math.log(math.cosh(beta * (x - 0.5)) / math.cosh(beta * 0.5))


def solve_bratu(lam, n, tol=TOL, maxit=MAXIT):
    """One Newton solve from u=0. Returns (u, updates_applied, residual)."""
    h = 1.0 / (n + 1)
    h2 = h * h
    u = np.zeros(n)
    off = np.full(n - 1, 1.0 / h2)
    for it in range(maxit):
        lap = (np.concatenate([[0.0], u[:-1]]) - 2 * u
               + np.concatenate([u[1:], [0.0]])) / h2
        f = lap + lam * np.exp(u)
        res = float(np.max(np.abs(f)))
        if res < tol:
            break
        diag = -2.0 / h2 + lam * np.exp(u)
        a = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csc")
        u = u + spsolve(a, -f)
    return u, it, res


def main():
    lam = float(sys.argv[1])
    n = int(sys.argv[2])
    reps = int(sys.argv[3])
    beta = BETA.get(lam)
    u = np.zeros(n)
    times = []
    it = 0
    res = 0.0
    u, it, res = solve_bratu(lam, n)  # warmup, untimed
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        u, it, res = solve_bratu(lam, n)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    h = 1.0 / (n + 1)
    x = np.arange(1, n + 1) * h
    out = {
        "language": "Python",
        "lambda": lam,
        "N": n,
        "tol": TOL,
        "maxit": MAXIT,
        "reps": reps,
        "times_s": times,
        "iterations": it,
        "residual": res,
        "converged": bool(res < TOL),
        "umax": float(np.max(u)),
        "checksum": float(np.sum(u)),
    }
    if beta is not None:
        uex = np.array([u_exact(xi, beta) for xi in x])
        out["max_abs_err"] = float(np.max(np.abs(u - uex)))
        out["umax_exact"] = 2.0 * math.log(math.cosh(beta * 0.5))
    else:
        out["max_abs_err"] = None
        out["umax_exact"] = None
    print(json.dumps(out))


if __name__ == "__main__":
    main()
