"""Floating-point operation counts of the narrowphase, from the counting CPU build
(native/rc_count.cpp): every +, -, *, /, sqrt of the kernel source counted, fma as 2.
Used to place the GPU kernels on the measured FMA roof."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

from .native import MESH_FIELDS, NATIVE

_F = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
_I = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')


class OpCounter:
    def __init__(self, out_dir):
        out = Path(out_dir) / 'librigid_count.dylib'
        subprocess.run(['clang++', '-std=c++17', '-O1', '-ffp-contract=off', '-shared', '-fPIC', '-I', str(NATIVE),
                        str(NATIVE / 'rc_count.cpp'), '-o', str(out)], check=True)
        self.lib = ctypes.CDLL(str(out))
        self.lib.rc_count.argtypes = [_F, _I, _I, _I, _I, _I, _F, _I, _I, _I, _I, _I, _I, _I, _F, ctypes.c_float,
                                      ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        self.lib.rc_count.restype = ctypes.c_longlong

    def __call__(self, tables, geoms, margin=0.0, gap=0.0, tolerance=1e-6, iterations=35):
        """Flops of one narrowphase call; geoms as for native.CpuNarrowphase."""
        gi = np.array([[g[0], g[1]] for g in geoms], np.int32).ravel()
        gf = np.concatenate([np.r_[g[2], np.ravel(g[3]), g[4], g[5]] for g in geoms]).astype(np.float32)
        n = ctypes.c_int(0)
        return int(self.lib.rc_count(*(tables[name] for name, _, _ in MESH_FIELDS), gi, gf, margin, gap, tolerance,
                                     iterations, ctypes.byref(n)))
