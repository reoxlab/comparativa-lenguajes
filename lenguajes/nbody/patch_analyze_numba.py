#!/usr/bin/env python3
"""Parchea analyze.py y analyze_nbody.py para agregar la variante numba."""
import sys

# --- analyze_nbody.py ---
p = "analyze_nbody.py"
s = open(p).read()
old = '''    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "Outer/Total vectorizado",
                "nbody.wl", "wolfram", 2),
}'''
new = '''    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "Outer/Total vectorizado",
                "nbody.wl", "wolfram", 2),
    "numba": ("Numba", "intel-python (Python 3.11.11, numba 0.68.1)",
              "@njit, bucles compilados", "nbody_numba.py", "python", 3),
}'''
assert old in s, "nbody VARIANTS anchor no encontrado"
s = s.replace(old, new, 1)
old = '''    "cython": 0.4, "wolfram": 0.4,
}'''
new = '''    "cython": 0.4, "wolfram": 0.4, "numba": 0.3,
}'''
assert old in s, "nbody DEV_HOURS anchor no encontrado"
s = s.replace(old, new, 1)
open(p, "w").write(s)
print("analyze_nbody.py parchado OK")

# --- analyze.py ---
p = "analyze.py"
s = open(p).read()
old = '''    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "SparseArray + LinearSolve",
                "bratu.wl", "wolfram", 1),
}'''
new = '''    "wolfram": ("Wolfram", "Wolfram Engine 15.0.1 (reox)", "SparseArray + LinearSolve",
                "bratu.wl", "wolfram", 1),
    "numba": ("Numba", "intel-python (Python 3.11.11, numba 0.68.1)",
              "@njit + Thomas", "bratu_numba.py", "python", 3),
}'''
assert old in s, "bratu VARIANTS anchor no encontrado"
s = s.replace(old, new, 1)
old = '''    "cython": 0.4, "wolfram": 0.6,
}'''
new = '''    "cython": 0.4, "wolfram": 0.6, "numba": 0.2,
}'''
assert old in s, "bratu DEV_HOURS anchor no encontrado"
s = s.replace(old, new, 1)
old = '"Wolfram reportan 50 al llegar al máximo; Python/Octave/Cython 49: "'
new = '"Wolfram/Numba reportan 50 al llegar al máximo; Python/Octave/Cython 49: "'
assert old in s, "nota it anchor no encontrado"
s = s.replace(old, new, 1)
open(p, "w").write(s)
print("analyze.py parchado OK")
