"""COGS 118A Final Project source package.

Caps BLAS/OpenMP thread pools to 1 thread per process before NumPy/scikit-learn
initialize, preventing 22-core futex thrashing on mini-batch MLP updates and
nested multi-process cross-validation.
"""

from __future__ import annotations

import os

for _blas_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")
