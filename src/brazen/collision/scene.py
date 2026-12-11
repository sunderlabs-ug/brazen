"""Scene-level collision of a batch of envs on the GPU (native/rc_scene.metal).

All envs share one compiled MuJoCo model: its static candidate pairs (pairs.py, called in
MuJoCo's type order) and geometry. Per env, geom poses come in an env-local frame (world
pose minus an env origin near the interaction, so float32 keeps sub-micron resolution).
One command buffer runs: clear counters, broad- and midphase (bounding spheres per weld-body
group, geom and pair; groups.py), narrowphase over the
primitive list and over the CCD list. Pairs whose narrowphase is not ported are never
scheduled; `unported` lists them so callers can account for them.
"""
import struct

import numpy as np

from .. import _metal as rm

from .collide import CONVEX
from .collide import PRIMITIVE as SPHERE_CAPSULE_PRIMITIVES
from .geoms import BOX, CAPSULE, CYLINDER, MESH, PLANE, SPHERE, export_geoms
from .groups import build_groups
from .native import MESH_FIELDS, NATIVE, SHADERS, mesh_tables
from .pairs import PairParams, candidate_pairs, pair_params

CW = 14


PRIMITIVE, CCD, UNPORTED = 0, 1, -1
PRIMITIVES = {(PLANE, BOX), (PLANE, CYLINDER), (PLANE, MESH), (BOX, BOX)} | SPHERE_CAPSULE_PRIMITIVES
CCD_PAIRS = CONVEX
MC_MAXN, MC_MAXPOLY = 48, 150   # rc_features.metal: polygons per mesh vertex, vertices per polygon


def pair_kind(t1, t2):
    """PRIMITIVE (work list 0: MuJoCo C's closed-form pair functions), CCD (list 1: GJK, then EPA
    and multi-contact in list 2) or UNPORTED (never scheduled; listed in `unported`)."""
    if (t1, t2) in PRIMITIVES:
        return PRIMITIVE
    return CCD if (t1, t2) in CCD_PAIRS else UNPORTED


def _check_meshes(m, meshes):
    """The float32 multi-contact holds fixed-size feature lists: refuse meshes that exceed them."""
    for i in sorted(meshes):
        a, n = m.mesh_vertadr[i], m.mesh_vertnum[i]
        pa, pn = m.mesh_polyadr[i], m.mesh_polynum[i]
        if pn == 0:
            raise ValueError(f'mesh {i}: no polygons (multi-contact needs them)')
        if m.mesh_polymapnum[a:a + n].max() > MC_MAXN or m.mesh_polyvertnum[pa:pa + pn].max() > MC_MAXPOLY:
            raise ValueError(f'mesh {i}: more than {MC_MAXN} polygons at a vertex or {MC_MAXPOLY} vertices in a polygon')


def source():
    lines = ['#include <metal_stdlib>', 'using namespace metal;']
    return '\n'.join(lines + [(NATIVE / f).read_text() for f in (*SHADERS, 'rc_scene.metal', 'rc_scene_epa.metal')])


def _nonempty(a):
    """Metal buffers hold at least one element (a scene whose pairs all go elsewhere has no groups)."""
    a = np.asarray(a)
    return a if a.size else np.zeros(1, a.dtype if a.dtype in (np.float32, np.int32) else np.int32)


class Layout:
    """Candidate pairs in the scene pass's order (call order within a pair; primitives, CCD,
    unported), their kinds and contact parameters."""

    def __init__(self, m):
        self.cg = cg = export_geoms(m)
        pp = pair_params(cg, candidate_pairs(m))
        g = pp.geom.copy()
        swap = cg.type[g[:, 0]] > cg.type[g[:, 1]]
        g[swap] = g[swap][:, ::-1]
        kind = np.array([pair_kind(cg.type[a], cg.type[b]) for a, b in g], np.int32)
        order = np.argsort(np.where(kind == UNPORTED, 2, kind), kind='stable')
        self.pp = PairParams(**{f: getattr(pp, f)[order] for f in PairParams.__dataclass_fields__})
        self.pairs, self.kind = g[order], kind[order]


class SceneCollision:
    """extra_source / extra_sizes / extra_stages: kernels compiled into the same library, with
    buffers 27.. (at most three), and kernels (name, threads per env, threadgroup size) that
    run_program() runs around the collision pass: the first before it, the others after it.
    frames: None (run() gives every geom's pose: each geom is its own frame) or (frame of each
    geom, its pos (G, 3) and rot (G, 9) in the frame, frame count) when the first extra kernel
    writes the frames (buffer `frames`, 12 floats per frame and env, frame-major)."""
    layout = staticmethod(Layout)

    def __init__(self, m, n_env, max_con=64, work_per_env=128, threads=64, tolerance=1e-6, iterations=35,
                 narrow_grid=262144, extra_source='', extra_sizes=(), extra_stages=None, frames=None):
        lay = Layout(m)
        cg, pp, g, self.kind = lay.cg, lay.pp, lay.pairs, lay.kind
        self.pairs, self.pp = g, pp
        n_prim = int((self.kind == PRIMITIVE).sum())
        _check_meshes(m, {int(m.geom_dataid[x]) for x in g[self.kind == CCD].ravel() if cg.type[x] == MESH})
        self.unported = g[self.kind < 0]
        self.n_env, self.n_geom, self.n_pair, self.max_con = n_env, m.ngeom, len(g), max_con
        # Each candidate can enter a given work list at most once per environment.
        self.capacity = n_env * min(work_per_env, len(g)) if len(g) else 1
        self.threads = threads
        tables = mesh_tables(m)
        if frames is None:
            frames = (np.arange(m.ngeom), np.zeros((m.ngeom, 3)), np.tile(np.eye(3).ravel(), (m.ngeom, 1)), m.ngeom)
        frame, lpos, lrot, self.n_frame = frames
        geom_i = np.c_[cg.type, m.geom_dataid, frame].astype(np.int32)
        geom_f = np.c_[cg.size, cg.rbound, np.reshape(lpos, (-1, 3)), np.reshape(lrot, (-1, 9))].astype(np.float32)
        pair_i = np.c_[g, self.kind].astype(np.int32)
        pair_f = np.c_[pp.margin, pp.gap].astype(np.float32)
        grp = build_groups(m, cg, g, self.kind, pp.margin + pp.gap)
        self.n_group = len(grp.gi)
        static = [_nonempty(a) for a in [tables[name] for name, _, _ in MESH_FIELDS] +
                  [geom_i.ravel(), geom_f.ravel(), pair_i.ravel(), pair_f.ravel()]]
        tail = [_nonempty(grp.gi.ravel()), _nonempty(grp.gf.ravel()), _nonempty(grp.geoms), _nonempty(grp.matrix)]
        sizes = [4 * a.size for a in static] + [4 * 12 * n_env * self.n_frame, 4 * (n_env + 12), 4 * 6 * self.capacity,
                                                 4 * CW * n_env * max_con] + [4 * a.size for a in tail] + \
            [4 * (len(g) + 1), 4 * 6 * self.capacity]
        direct = 0 < n_prim == len(g) <= work_per_env
        defines = ''
        if direct and np.isin(cg.type[g], (PLANE, SPHERE, CAPSULE)).all():
            defines += '#define RC_ROUND_ONLY 1\n'
        # Kinematics can clear the counters for direct dispatch. If the grid
        # reuses centres, buffer 26 has six words per pair for four per geom.
        direct_step = direct and extra_stages and extra_stages[0][0] == 'rs_kin_kernel'
        if direct_step:
            defines += '#define RC_DIRECT_STEP 1\n'
            if len(g) > m.ngeom:
                defines += '#define RC_CACHE_CENTRES 1\n'
        self.ctx = rm.create(defines + source() + '\n' + extra_source, sizes + list(extra_sizes))
        k = len(static)
        for i, a in [*enumerate(static), *enumerate(tail, k + 4)]:
            rm.view(self.ctx, i, 'f' if a.dtype == np.float32 else 'i')[:] = a
        self.frames = rm.view(self.ctx, k, 'f')
        self.counts = rm.view(self.ctx, k + 1, 'u')
        self.contacts_buf = rm.view(self.ctx, k + 3, 'f')
        consts = lambda lst: struct.pack('6IfiIII', n_env, len(g), m.ngeom, max_con, self.capacity, lst,  # noqa: E731
                                         tolerance, iterations, narrow_grid, self.n_group, n_prim)
        tg = (threads, 1, 1)
        grid = lambda n: ((n + threads - 1) // threads, 1, 1)  # noqa: E731
        stages = [[('rc_clear', grid(max(n_env + 6, len(g) + 1)), tg, consts(0)),
                   ('rc_broad', grid(max(1, n_env * self.n_group)), tg, consts(0)), ('rc_scan', (1, 1, 1), (1024, 1, 1), consts(0)),
                   ('rc_scatter', grid(narrow_grid), tg, consts(0))],
                  [('rc_prim', grid(narrow_grid), tg, consts(0))], [('rc_gjk', grid(narrow_grid), tg, consts(1))],
                  [('rc_narrow', grid(narrow_grid), tg, consts(2))]]
        self.program = rm.program(self.ctx, [d for stage in stages for d in stage])
        self.stages = stages   # dispatch lists, kept for per-dispatch profiling (bench/profile_stages.py)
        self.stage_programs = [rm.program(self.ctx, stage) for stage in stages]
        if extra_stages:   # ((kernel, threads per env, threadgroup size), ...): the first before the pass, the rest after
            ex = [(k, ((n_env * per + size - 1) // size, 1, 1), (size, 1, 1), consts(0)) for k, per, size in extra_stages]
            self.extra_dispatches = ex
            self.extra_programs = [rm.program(self.ctx, [d]) for d in ex]
            # The contact buffer starts empty. With no pairs, nothing can populate it.
            collision = [d for stage in stages for d in stage] if len(g) else []
            # Primitive-only steps can visit every pair directly when the whole
            # grid fits. Keep the work lists for standalone collision diagnostics.
            if direct:
                collision = [] if direct_step else [stages[0][0]]
                collision.append(('rc_prim', grid(min(narrow_grid, self.capacity)), tg, consts(3)))
            self.full_dispatches = [ex[0], *collision, *ex[1:]]
            self.full_program = rm.program(self.ctx, self.full_dispatches)

    def run(self, xpos, xmat):
        """xpos (E, G, 3), xmat (E, G, 3, 3) in the env-local frame (geoms as their own frames);
        returns GPU ms."""
        self.frames.reshape(self.n_geom, self.n_env, 12)[:] = np.concatenate(
            [np.asarray(xpos, np.float32), np.asarray(xmat, np.float32).reshape(self.n_env, self.n_geom, 9)],
            axis=2).transpose(1, 0, 2)
        return self._checked(rm.run(self.ctx, [self.program]))

    def run_program(self):
        """The extra kernels around the collision pass (the frames come from the first one)."""
        return self._checked(rm.run(self.ctx, [self.full_program]))

    def _checked(self, ms):
        """Raises when any step since the last check overflowed a work list (the last step's counters and the sticky
        maxima rc_clear keeps of the earlier ones; a silent overflow drops contacts: a tire fell through the floor)."""
        e = self.n_env
        peak = lambda k: max(int(self.counts[e + k]), int(self.counts[e + k + 6]))  # noqa: E731
        prim, ccd, epa, poly, hits = (peak(k) for k in range(5))
        self.counts[e + 6:e + 12] = 0
        if hits > 2 * self.capacity or max(prim, ccd, epa) > self.capacity:
            raise RuntimeError(f'{hits} broadphase hits; primitive / CCD / EPA lists {prim} / {ccd} / {epa} overflow '
                               f'{self.capacity} slots per list (raise work_per_env)')
        if poly:
            raise RuntimeError(f'{poly} EPA polytopes ran out of space (EPA_MAXV/MAXF)')
        return ms

    def profile(self):
        """GPU ms of the four stages (clear + broad/midphase + sort by pair, primitives, GJK,
        CCD narrowphase), each in its own command buffer, on the poses
        of the last run()."""
        return [rm.run(self.ctx, [p]) for p in self.stage_programs]

    @property
    def work(self):
        """Work-list lengths (primitives, CCD, CCD needing EPA) of the last run."""
        return self.counts[self.n_env:self.n_env + 3].copy()

    def env_contacts(self, e):
        """[(pair index, dist, pos (3,), frame (3, 3))] of env e, in GPU completion order."""
        n = int(self.counts[e])
        if n > self.max_con:
            raise RuntimeError(f'env {e}: {n} contacts overflow the {self.max_con} slots')
        rows = self.contacts_buf.reshape(self.n_env, self.max_con, CW)[e, :n]
        return [(int(r[13:14].view(np.uint32)[0]), float(r[0]), r[1:4].astype(np.float64),
                 r[4:13].reshape(3, 3).astype(np.float64)) for r in rows]
