"""Build the Cython Bratu extension (gcc, -O3 -march=native)."""
from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy

ext = Extension(
    "bratu_cy",
    ["bratu_cy.pyx"],
    include_dirs=[numpy.get_include()],
    extra_compile_args=["-O3", "-march=native"],
)

setup(ext_modules=cythonize([ext], language_level=3))
