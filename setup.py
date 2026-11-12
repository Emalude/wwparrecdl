"""Builds the Cython simulator. Project metadata lives in pyproject.toml."""
import sys

import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

# Forbid fused multiply-add so floating-point results do not depend on the compiler's
# contraction choices (MSVC does not contract by default and has no such flag).
compile_args = [] if sys.platform == "win32" else ["-ffp-contract=off"]

setup(
    ext_modules=cythonize(
        [Extension(
            "wwparrecdl._simulator",
            ["src/wwparrecdl/_simulator.pyx"],
            include_dirs=[numpy.get_include()],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            extra_compile_args=compile_args,
        )],
        language_level=3,
    )
)
