"""The rigid contact kernels on the GPU: narrowphase of a batch of geom pairs (one thread each)."""
import struct

import numpy as np

from .. import _metal as rm

from .native import MESH_FIELDS, NATIVE, NP_MAX, SHADERS

OUT = (('n', 'i', 1), ('dist', 'f', NP_MAX), ('pos', 'f', 3 * NP_MAX), ('frame', 'f', 9 * NP_MAX))


def source():
    lines = ['#include <metal_stdlib>', 'using namespace metal;']
    return '\n'.join(lines + [(NATIVE / f).read_text() for f in (*SHADERS, 'rc_pair_kernel.metal')])


class GpuPairs:
    """Narrowphase of `count` pairs at a time against fixed mesh tables (mesh_tables())."""

    def __init__(self, tables, count, threads=64):
        self.count, self.threads = count, threads
        sizes = [4 * tables[name].size for name, _, _ in MESH_FIELDS]
        sizes += [4 * 4 * count, 4 * 32 * count] + [4 * w * count for _, _, w in OUT]
        self.ctx = rm.create(source(), sizes)
        self.buf = [rm.view(self.ctx, i, 'f' if tables[name].dtype == np.float32 else 'i')
                    for i, (name, _, _) in enumerate(MESH_FIELDS)]
        for b, (name, _, _) in zip(self.buf, MESH_FIELDS):
            b[:] = tables[name]
        k = len(MESH_FIELDS)
        self.gi, self.gf = rm.view(self.ctx, k, 'i'), rm.view(self.ctx, k + 1, 'f')
        self.out = {name: rm.view(self.ctx, k + 2 + j, kind) for j, (name, kind, _) in enumerate(OUT)}
        self._programs = {}

    def __call__(self, pairs, margin=0.0, gap=0.0, tolerance=1e-6, iterations=35):
        """pairs: list of two (type, mesh id, pos, rot, size, rbound); returns per pair [(dist, pos, frame)]."""
        n = len(pairs)
        if n > self.count:
            raise ValueError(f'{n} pairs > capacity {self.count}')
        self.gi[:4 * n] = np.array([[g[0], g[1]] for pair in pairs for g in pair], np.int32).ravel()
        self.gf[:32 * n] = np.concatenate([np.r_[g[2], np.ravel(g[3]), g[4], g[5]] for pair in pairs for g in pair])
        consts = struct.pack('IfffI', n, margin, gap, tolerance, iterations)
        key = (n, consts)
        if key not in self._programs:
            grid = ((n + self.threads - 1) // self.threads, 1, 1)
            self._programs[key] = rm.program(self.ctx, [('rc_pairs', grid, (self.threads, 1, 1), consts)])
        ms = rm.run(self.ctx, [self._programs[key]])
        cnt = self.out['n'][:n].copy()
        dist, pos = self.out['dist'].reshape(-1, NP_MAX), self.out['pos'].reshape(-1, NP_MAX, 3)
        frame = self.out['frame'].reshape(-1, NP_MAX, 3, 3)
        res = [[(float(dist[t, i]), pos[t, i].astype(np.float64), frame[t, i].astype(np.float64)) for i in range(c)]
               if c >= 0 else None for t, c in enumerate(cnt)]
        return res, ms
