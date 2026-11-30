# cython: language_level=3
"""N-cuerpos / Kepler: velocity Verlet (KDK), fuerza directa O(N^2), G=1.
Problema de VELOCIDAD de la serie comparativa de lenguajes (Fase 1).
Loops dobles con memoryviews tipados, nogil. Temporizado desde
nbody_cy_run.py (perf_counter_ns)."""
import numpy as np
cimport numpy as cnp
from libc.math cimport sqrt

cdef void accel(double[:, ::1] x, double[::1] m, double eps2, int n,
                double[:, ::1] a) nogil:
    cdef int i, j, c
    cdef double dx0, dx1, dx2, r2, inv_r, inv_r3, si, sj
    for i in range(n):
        for c in range(3):
            a[i, c] = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dx0 = x[j, 0] - x[i, 0]
            dx1 = x[j, 1] - x[i, 1]
            dx2 = x[j, 2] - x[i, 2]
            r2 = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + eps2
            inv_r = 1.0 / sqrt(r2)
            inv_r3 = inv_r * inv_r * inv_r
            si = m[j] * inv_r3
            sj = m[i] * inv_r3
            a[i, 0] += si * dx0
            a[i, 1] += si * dx1
            a[i, 2] += si * dx2
            a[j, 0] -= sj * dx0
            a[j, 1] -= sj * dx1
            a[j, 2] -= sj * dx2

cdef double total_energy(double[:, ::1] x, double[:, ::1] v, double[::1] m,
                         double eps2, int n) nogil:
    cdef int i, j
    cdef double ke = 0.0, pe = 0.0, dx0, dx1, dx2, r
    for i in range(n):
        ke += 0.5 * m[i] * (v[i, 0] * v[i, 0] + v[i, 1] * v[i, 1] +
                            v[i, 2] * v[i, 2])
    for i in range(n):
        for j in range(i + 1, n):
            dx0 = x[j, 0] - x[i, 0]
            dx1 = x[j, 1] - x[i, 1]
            dx2 = x[j, 2] - x[i, 2]
            r = sqrt(dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + eps2)
            pe -= m[i] * m[j] / r
    return ke + pe

def run_nbody(cnp.ndarray[double, ndim=2] x0, cnp.ndarray[double, ndim=2] v0,
              cnp.ndarray[double, ndim=1] m, double eps, double dt, int steps):
    """Una corrida KDK completa desde x0,v0. Devuelve (x, v, E0, E1)."""
    cdef int n = x0.shape[0]
    cdef double eps2 = eps * eps
    cdef cnp.ndarray[double, ndim=2] x = np.array(x0, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=2] v = np.array(v0, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=2] a = np.zeros((n, 3), dtype=np.float64)
    cdef double[:, ::1] xv = x, vv = v, av = a
    cdef double[::1] mv = m
    cdef double e0, e1
    cdef int s, i, c
    e0 = total_energy(xv, vv, mv, eps2, n)
    accel(xv, mv, eps2, n, av)
    with nogil:
        for s in range(steps):
            for i in range(n):
                for c in range(3):
                    vv[i, c] += av[i, c] * (dt * 0.5)
            for i in range(n):
                for c in range(3):
                    xv[i, c] += vv[i, c] * dt
            accel(xv, mv, eps2, n, av)
            for i in range(n):
                for c in range(3):
                    vv[i, c] += av[i, c] * (dt * 0.5)
    e1 = total_energy(xv, vv, mv, eps2, n)
    return np.asarray(x), np.asarray(v), e0, e1
