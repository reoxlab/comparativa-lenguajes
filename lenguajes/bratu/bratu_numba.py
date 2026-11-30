#!/usr/bin/env python3
"""Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
FD + Newton, solver tridiagonal de Thomas con @njit.
Variante Numba de la serie comparativa de lenguajes (Fase 1, solo verificacion).
Uso: bratu_numba.py <lambda> <N> <reps>
Imprime un objeto JSON en stdout (mismo formato que bratu.py).
"""
import json
import math
import sys
import time

import numpy as np
from numba import njit

BETA = {1.0: 0.758582299525377, 2.0: 1.178775526938701, 3.5: 2.275926831419173}
TOL = 1e-10
MAXIT = 50


def u_exact(x, beta):
    return -2.0 * math.log(math.cosh(beta * (x - 0.5)) / math.cosh(beta * 0.5))


@njit(cache=False)
def solve_nb(lam, n, tol, maxit):
    """Un solve de Newton desde u=0. Devuelve (u, updates, residual).
    updates = actualizaciones de Newton aplicadas (estilo C: 50 si llega
    al maximo sin converger). NaN en el residuo -> +inf (no convergido)."""
    h = 1.0 / (n + 1)
    h2 = h * h
    inv_h2 = 1.0 / h2
    u = np.zeros(n)
    f = np.empty(n)
    du = np.empty(n)
    cp = np.empty(n)
    dp = np.empty(n)
    updates = 0
    res = math.inf
    for _ in range(maxit):
        res = 0.0
        for i in range(n):
            um = u[i - 1] if i > 0 else 0.0
            up = u[i + 1] if i < n - 1 else 0.0
            fi = (um - 2.0 * u[i] + up) * inv_h2 + lam * math.exp(u[i])
            f[i] = fi
            af = math.fabs(fi)
            if not math.isfinite(af):
                res = math.inf
            elif af > res:
                res = af
        if res < tol:
            break
        # Thomas: A * du = -f, A tridiagonal (off = inv_h2,
        # diag = -2*inv_h2 + lam*exp(u_i)).
        for i in range(n):
            diag = -2.0 * inv_h2 + lam * math.exp(u[i])
            if i == 0:
                cp[i] = inv_h2 / diag
                dp[i] = -f[i] / diag
            else:
                m = diag - inv_h2 * cp[i - 1]
                if i < n - 1:
                    cp[i] = inv_h2 / m
                dp[i] = (-f[i] - inv_h2 * dp[i - 1]) / m
        du[n - 1] = dp[n - 1]
        for i in range(n - 2, -1, -1):
            du[i] = dp[i] - cp[i] * du[i + 1]
        for i in range(n):
            u[i] += du[i]
        updates += 1
    return u, updates, res


def main():
    lam = float(sys.argv[1])
    n = int(sys.argv[2])
    reps = int(sys.argv[3])
    beta = BETA.get(lam)
    u, it, res = solve_nb(lam, n, TOL, MAXIT)  # warmup, sin medir (aqui compila Numba)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        u, it, res = solve_nb(lam, n, TOL, MAXIT)
        times.append((time.perf_counter_ns() - t0) * 1e-9)
    h = 1.0 / (n + 1)
    x = np.arange(1, n + 1) * h
    out = {
        "language": "Numba",
        "lambda": lam,
        "N": n,
        "tol": TOL,
        "maxit": MAXIT,
        "reps": reps,
        "times_s": times,
        "iterations": it,
        "residual": res if math.isfinite(res) else None,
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
