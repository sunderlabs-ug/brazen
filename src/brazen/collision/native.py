"""The float32 rigid contact kernels (native/rc_*.metal) built for the CPU, plus the mesh
tables they read, taken unchanged from MuJoCo's compiled model."""
import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NATIVE = Path(__file__).resolve().parents[1] / 'native'   # shipped as package data
SHADERS = ('rc_vec.metal', 'rc_support.metal', 'rc_gjk.metal', 'rc_gjk_loop.metal', 'rc_epa.metal', 'rc_epa_loop.metal',
           'rc_features.metal', 'rc_clip.metal', 'rc_touch.metal', 'rc_ccd.metal', 'rc_boxbox.metal',
           'rc_prim.metal', 'rc_capbox.metal', 'rc_planemesh.metal', 'rc_narrow.metal')
NP_MAX = 8   # contacts per pair (rc_vec.metal)
MESH_FIELDS = (('vert', 'mesh_vert', np.float32), ('vertadr', 'mesh_vertadr', np.int32),
               ('vertnum', 'mesh_vertnum', np.int32), ('graphadr', 'mesh_graphadr', np.int32),
               ('graph', 'mesh_graph', np.int32), ('polyadr', 'mesh_polyadr', np.int32),
               ('polynormal', 'mesh_polynormal', np.float32), ('polyvertadr', 'mesh_polyvertadr', np.int32),
               ('polyvertnum', 'mesh_polyvertnum', np.int32), ('polyvert', 'mesh_polyvert', np.int32),
               ('polymapadr', 'mesh_polymapadr', np.int32), ('polymapnum', 'mesh_polymapnum', np.int32),
               ('polymap', 'mesh_polymap', np.int32))
_F = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
_I = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')


def _graph_with_seeds(m):
    """mesh_graph with each mesh's 27 hill-climb seeds (mesh_extrema) placed just before its graph
    block, and graphadr pointing at the block (so the seeds sit at graphadr - 27, rc_support.metal)."""
    graph, adr = [], np.full(m.nmesh, -1, np.int32)
    extrema = np.asarray(m.mesh_extrema).reshape(-1)
    at = 0
    for i in range(m.nmesh):
        g = int(m.mesh_graphadr[i])
        if g < 0:
            continue
        numvert, numface = int(m.mesh_graph[g]), int(m.mesh_graph[g + 1])
        block = m.mesh_graph[g:g + 2 + 3 * numvert + 6 * numface]
        graph += [extrema[27 * i:27 * i + 27], block]
        adr[i] = at + 27
        at += 27 + len(block)
    return (np.concatenate(graph).astype(np.int32) if graph else np.zeros(0, np.int32)), adr


def mesh_tables(m):
    """MuJoCo's mesh arrays as contiguous float32 / int32 (a 1-element dummy when empty); the graph
    carries the hill-climb seeds (_graph_with_seeds)."""
    out = {}
    graph, graphadr = _graph_with_seeds(m)
    for name, field, dtype in MESH_FIELDS:
        a = graph if name == 'graph' else (graphadr if name == 'graphadr' else getattr(m, field))
        a = np.ascontiguousarray(a, dtype).ravel()
        out[name] = a if a.size else np.zeros(1, dtype)
    return out


@dataclass
class CpuNarrowphase:
    lib: object

    def __call__(self, tables, geoms, margin=0.0, gap=0.0, tolerance=1e-6, iterations=35):
        """geoms: two (type, mesh id, pos, rot, size, rbound) in MuJoCo's order -> [(dist, pos, frame)];
        raises for pair types the kernels do not handle."""
        gi = np.array([[g[0], g[1]] for g in geoms], np.int32).ravel()
        gf = np.concatenate([np.r_[g[2], np.ravel(g[3]), g[4], g[5]] for g in geoms]).astype(np.float32)
        dist, pos, frame = (np.zeros(w * NP_MAX, np.float32) for w in (1, 3, 9))
        n = self.lib.rc_narrowphase(*(tables[name] for name, _, _ in MESH_FIELDS), gi, gf, margin, gap, tolerance,
                                    iterations, dist, pos, frame)
        if n == -2:
            raise RuntimeError('EPA polytope ran out of space (EPA_MAXV/MAXF)')
        if n < 0:
            raise NotImplementedError(f'float32 narrowphase for geom types {gi[0]}, {gi[2]} is not ported')
        F = frame.reshape(NP_MAX, 3, 3).astype(np.float64)
        return [(float(dist[i]), pos[3 * i:3 * i + 3].astype(np.float64), F[i]) for i in range(n)]


def narrow_batch(lib, tables, gi, gf, mg, ids, capacity=512, tolerance=1e-6, iterations=35):
    """Contacts of a batch of pairs as (n, 14) rows (see rc_cpu.cpp rc_narrow_batch)."""
    out = np.zeros(14 * capacity, np.float32)
    n = lib.rc_narrow_batch(*(tables[name] for name, _, _ in MESH_FIELDS), len(ids), gi, gf, mg, ids, tolerance,
                            iterations, out, capacity)
    if n == -2:
        raise RuntimeError('EPA polytope ran out of space (EPA_MAXV/MAXF)')
    if n == -3:
        raise RuntimeError(f'more than {capacity} contacts')
    return out[:14 * n].reshape(n, 14)


def build(out_dir):
    out = Path(out_dir) / 'librigid_cpu.dylib'
    subprocess.run(['clang++', '-std=c++17', '-O2', '-ffp-contract=off', '-shared', '-fPIC', '-I', str(NATIVE),
                    str(NATIVE / 'rc_cpu.cpp'), '-o', str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.rc_narrowphase.argtypes = [_F, _I, _I, _I, _I, _I, _F, _I, _I, _I, _I, _I, _I, _I, _F, ctypes.c_float,
                                   ctypes.c_float, ctypes.c_float, ctypes.c_int, _F, _F, _F]
    lib.rc_narrowphase.restype = ctypes.c_int
    lib.rc_narrow_batch.argtypes = [_F, _I, _I, _I, _I, _I, _F, _I, _I, _I, _I, _I, _I, ctypes.c_int, _I, _F, _F, _I,
                                    ctypes.c_float, ctypes.c_int, _F, ctypes.c_int]
    lib.rc_narrow_batch.restype = ctypes.c_int
    return CpuNarrowphase(lib)
