#!/usr/bin/env python3
"""Genera las condiciones iniciales del problema N-cuerpos/Kepler (idénticas
para los 7 lenguajes: todos leen los archivos, nadie genera con su RNG).
- ic_n1024.txt: N=1024, posiciones uniformes en la esfera unidad, velocidades
  gaussianas virializadas (2K/|U| = 1, U con eps=0.01), masas m = 1/N, G = 1.
- ic_kepler_r1.txt / ic_kepler_r4.txt: 2 cuerpos, órbita circular exacta.
Semilla fija: 12345. Salida en el directorio de trabajo.
"""
import json
import math

import numpy as np

SEED = 12345
G = 1.0
EPS = 0.01


def potential_energy(pos, m, eps):
    n = len(pos)
    dx = pos[:, None, :] - pos[None, :, :]
    r = np.sqrt((dx ** 2).sum(axis=-1) + eps ** 2)
    np.fill_diagonal(r, np.inf)
    iu = np.triu_indices(n, k=1)
    return -float(G * (m[iu[0]] * m[iu[1]] / r[iu]).sum())


def write_ic(path, pos, vel, mass, header):
    n = len(pos)
    with open(path, "w") as fh:
        fh.write(f"# {header}\n")
        fh.write(f"# N={n} G={G} eps={EPS} seed={SEED}\n")
        for i in range(n):
            fh.write("%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n" % (
                mass[i], pos[i, 0], pos[i, 1], pos[i, 2],
                vel[i, 0], vel[i, 1], vel[i, 2]))
    print(f"wrote {path} N={n}")


def main():
    rng = np.random.default_rng(SEED)
    n = 1024
    # posiciones uniformes en la esfera unidad (rechazo)
    pos = np.empty((0, 3))
    while len(pos) < n:
        p = rng.uniform(-1.0, 1.0, size=(4096, 3))
        pos = np.vstack([pos, p[(p ** 2).sum(axis=1) <= 1.0]])
    pos = pos[:n].copy()
    # velocidades gaussianas
    vel = rng.normal(0.0, 1.0, size=(n, 3))
    mass = np.full(n, 1.0 / n)
    # centrar baricentro y quitar momento neto
    com = (pos * mass[:, None]).sum(axis=0) / mass.sum()
    pos = pos - com
    p_tot = (vel * mass[:, None]).sum(axis=0)
    vel = vel - p_tot / mass.sum()
    # virializar: 2K/|U| = 1 (U con el eps de la corrida)
    u = potential_energy(pos, mass, EPS)
    k = 0.5 * float((mass[:, None] * vel ** 2).sum())
    scale = math.sqrt(abs(u) / (2.0 * k))
    vel = vel * scale
    k2 = 0.5 * float((mass[:, None] * vel ** 2).sum())
    print(f"N={n} U={u:.12g} K={k2:.12g} 2K/|U|={2*k2/abs(u):.12g}")
    write_ic("ic_n1024.txt", pos, vel, mass,
             "N-cuerpos velocidad: esfera unidad, virial 2K/|U|=1, eps=0.01")
    manifest = {"seed": SEED, "G": G, "eps": EPS, "N": n,
                "U_initial": u, "K_initial": k2,
                "virial_ratio": 2 * k2 / abs(u),
                "recipe": "uniform sphere r<=1 (rejection), gaussian velocities, "
                          "barycentre centred, net momentum removed, rescaled to 2K/|U|=1"}
    with open("ic_n1024.json", "w") as fh:
        json.dump(manifest, fh, indent=2)

    # Kepler r=1: m=0.5, separacion 1, omega=1, T=2*pi
    pos1 = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel1 = np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])
    write_ic("ic_kepler_r1.txt", pos1, vel1, np.array([0.5, 0.5]),
             "Kepler r=1: circular, omega=1, T=2*pi, eps=0 en la corrida")
    # Kepler r=4: separacion 4, omega=1/8, T=16*pi
    pos4 = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    vel4 = np.array([[0.0, -0.25, 0.0], [0.0, 0.25, 0.0]])
    write_ic("ic_kepler_r4.txt", pos4, vel4, np.array([0.5, 0.5]),
             "Kepler r=4: circular, omega=1/8, T=16*pi, eps=0 en la corrida")


if __name__ == "__main__":
    main()
