# cython: language_level=3
"""Bratu 1D: u'' + lam*exp(u) = 0, x in (0,1), u(0)=u(1)=0.
FD + Newton, tridiagonal (Thomas) solve, typed memoryviews, nogil inner loop.
Reference method, Fase 1. Timed from bratu_cy_run.py (perf_counter_ns)."""
import numpy as np
cimport numpy as cnp
from libc.math cimport exp, fabs, isnan

cdef double beta_for_lambda(double lam):
    if lam == 1.0:
        return 0.758582299525377
    if lam == 2.0:
        return 1.178775526938701
    if lam == 3.5:
        return 2.275926831419173
    return float("nan")


def solve_bratu(double lam, int n, double tol=1e-10, int maxit=50):
    """One Newton solve from u=0. Returns (u, updates_applied, residual)."""
    cdef double h = 1.0 / (n + 1)
    cdef double h2 = h * h
    cdef cnp.ndarray[double, ndim=1] u = np.zeros(n, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=1] F = np.empty(n, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=1] cp = np.empty(n, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=1] dp = np.empty(n, dtype=np.float64)
    cdef double[::1] uv = u
    cdef double[::1] Fv = F
    cdef double[::1] cpv = cp
    cdef double[::1] dpv = dp
    cdef double res = 0.0
    cdef int it, i
    cdef double um, up, f, af, m, bi
    for it in range(maxit):
        res = 0.0
        for i in range(n):
            um = 0.0 if i == 0 else uv[i - 1]
            up = 0.0 if i == n - 1 else uv[i + 1]
            f = (um - 2.0 * uv[i] + up) / h2 + lam * exp(uv[i])
            Fv[i] = f
            af = fabs(f)
            # NaN: las comparaciones con NaN son falsas y el max lo
            # ignoraria (res quedaria 0 -> falso "convergido").
            if isnan(af):
                res = float("inf")
            elif af > res:
                res = af
        if res < tol:
            break
        # Thomas: J du = -F, J = tridiag(1/h2, -2/h2 + lam*exp(u_i), 1/h2)
        with nogil:
            bi = -2.0 / h2 + lam * exp(uv[0])
            cpv[0] = (1.0 / h2) / bi
            dpv[0] = -Fv[0] / bi
            for i in range(1, n):
                bi = -2.0 / h2 + lam * exp(uv[i])
                m = bi - (1.0 / h2) * cpv[i - 1]
                if i < n - 1:
                    cpv[i] = (1.0 / h2) / m
                dpv[i] = (-Fv[i] - (1.0 / h2) * dpv[i - 1]) / m
            for i in range(n - 2, -1, -1):
                dpv[i] = dpv[i] - cpv[i] * dpv[i + 1]
            for i in range(n):
                uv[i] += dpv[i]
    return u, it, res
