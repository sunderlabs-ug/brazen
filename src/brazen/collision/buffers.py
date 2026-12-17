"""Metal buffer layout shared by allocation, work-list growth and CPU-only inspection."""
import numpy as np

from ..diagnostics import BrazenError
from .groups import build_groups
from .native import MESH_FIELDS, mesh_tables

CW = 14
WORK, TEMP = 19, 26


def _nonempty(a):
    """Metal requires at least one element even for a scene with no groups."""
    return a.ravel() if a.size else np.zeros(1, a.dtype)


def work_capacity(n_env, work_per_env, n_pair):
    if min(n_env, work_per_env) < 1:
        raise BrazenError('invalid_capacity', 'work_per_env', 'Environment and work counts must be positive.',
                          'Use at least one environment and one work slot per environment.')
    return n_env * min(work_per_env, n_pair) if n_pair else 1


def estimate(sizes):
    return dict(total_bytes=sum(sizes), buffer_bytes=sizes)


def check_budget(sizes, budget):
    if budget is not None and sum(sizes) > budget:
        raise BrazenError('memory_budget_exceeded', 'memory_budget_bytes',
                          f'Metal buffers require {sum(sizes)} bytes, exceeding the {budget} byte budget.',
                          'Reduce n_env or increase memory_budget_bytes.', estimate(sizes))


class CollisionBuffers:
    def __init__(self, m, lay, n_env, max_con, capacity, frames, extra_sizes):
        cg, pp, g = lay.cg, lay.pp, lay.pairs
        frame, lpos, lrot, self.n_frame = frames
        geom_i = np.c_[cg.type, m.geom_dataid, frame].astype(np.int32)
        geom_f = np.c_[cg.size, cg.rbound, np.reshape(lpos, (-1, 3)), np.reshape(lrot, (-1, 9))].astype(np.float32)
        pair_i = np.c_[g, lay.kind].astype(np.int32)
        pair_f = np.c_[pp.margin, pp.gap].astype(np.float32)
        grp = build_groups(m, cg, g, lay.kind, pp.margin + pp.gap)
        self.n_group = len(grp.gi)
        tables = mesh_tables(m)
        static = [_nonempty(a) for a in [tables[name] for name, _, _ in MESH_FIELDS] +
                  [geom_i, geom_f, pair_i, pair_f]]
        tail = [_nonempty(a) for a in (grp.gi, grp.gf, grp.geoms, grp.matrix)]
        self.initial = [*enumerate(static), *enumerate(tail, len(static) + 4)]
        # Buffer 25 holds two pair histograms and two indirect dispatch grids.
        self.sizes = [int(n) for n in (
            *(a.nbytes for a in static), 48 * n_env * self.n_frame, 4 * (n_env + 12),
            24 * capacity, 4 * CW * n_env * max_con, *(a.nbytes for a in tail),
            4 * (2 * (len(g) + 1) + 6), 24 * capacity, *extra_sizes)]
