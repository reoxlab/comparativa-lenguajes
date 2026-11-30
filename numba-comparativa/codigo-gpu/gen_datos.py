#!/usr/bin/env python3
"""Genera los datos de entrada compartidos de la fase GPU (semilla 12345).

Una sola generacion en host con numpy.random.default_rng(12345) en
float64 (misma receta que la v2: rng.random, A = rng + N*I en solve,
A = 0.5*(X+X.T) en eigh). Se guarda cada matriz en float64 y en
float32 (astype) como binario crudo row-major (.bin) + manifest.json.

Python (JAX/CuPy/CPU) lee con np.fromfile; C++ lee con fread y
traspone en host a column-major donde cuBLAS/cuSOLVER lo exige.
La generacion queda fuera de toda ventana cronometrada.

Uso: python gen_datos.py [--data-dir DIR] [--force]
"""
import argparse
import json
import os
import sys

import numpy as np

SEED = 12345

# (nombre, forma campaña, forma smoke)
BENCHES = {
    "matmul": {"shapes": {"A": (6000, 6000), "B": (6000, 6000)},
               "smoke_shapes": {"A": (2000, 2000), "B": (2000, 2000)}},
    "solve": {"shapes": {"A": (5000, 5000), "b": (5000,)},
              "smoke_shapes": {"A": (2000, 2000), "b": (2000,)}},
    "eigh": {"shapes": {"A": (3000, 3000)},
             "smoke_shapes": {"A": (1000, 1000)}},
    "svd": {"shapes": {"A": (3000, 2000)},
            "smoke_shapes": {"A": (1000, 800)}},
}


def gen_bench(rng, bench, shapes):
    """Genera las matrices float64 de una carga con la receta v2."""
    if bench == "matmul":
        return {"A": rng.random(shapes["A"]), "B": rng.random(shapes["B"])}
    if bench == "solve":
        n = shapes["A"][0]
        a = rng.random(shapes["A"]) + n * np.eye(n, dtype=np.float64)
        return {"A": a, "b": rng.random(shapes["b"])}
    if bench == "eigh":
        x = rng.random(shapes["A"])
        return {"A": 0.5 * (x + x.T)}
    if bench == "svd":
        return {"A": rng.random(shapes["A"])}
    raise ValueError(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir or os.path.join(here, "datos")
    os.makedirs(data_dir, exist_ok=True)
    manifest_path = os.path.join(data_dir, "manifest.json")
    if os.path.exists(manifest_path) and not args.force:
        print(f"datos ya generados en {data_dir} (usa --force para regenerar)")
        return 0
    rng = np.random.default_rng(SEED)
    manifest = {"seed": SEED, "files": {}}
    for bench, spec in BENCHES.items():
        for tag, shapes in (("camp", spec["shapes"]),
                            ("smoke", spec["smoke_shapes"])):
            data = gen_bench(rng, bench, shapes)
            for key, arr in data.items():
                for dtype, arr_c in (("f64", arr),
                                     ("f32", arr.astype(np.float32))):
                    fname = f"{bench}_{tag}_{key}_{dtype}.bin"
                    path = os.path.join(data_dir, fname)
                    arr_c.tofile(path)
                    manifest["files"][fname] = {
                        "bench": bench, "tag": tag, "key": key,
                        "dtype": dtype, "shape": list(arr.shape),
                        "nbytes": int(arr_c.nbytes),
                    }
                    print(f"{fname}: {arr.shape} {dtype} "
                          f"{arr_c.nbytes / 2**20:.1f} MiB")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    total = sum(v["nbytes"] for v in manifest["files"].values())
    print(f"total: {total / 2**30:.2f} GiB en {data_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
