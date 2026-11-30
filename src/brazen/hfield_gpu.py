"""The heightfield pass of the GPU step (native/rc_hfield.metal) and the per-env options that
come with it: generated header lines, the shared height table and the per-env tile placement.

An env lives in the MuJoCo model's world frame shifted by a per-env offset (a terrain tile's origin),
so that its coordinates stay small in float32: grid point (r, c) of the heightfield lies at
((c - c0) dx, (r - r0) dy) in the env's frame, at the height MuJoCo derives from its normalized
data (hfield_data * size[2] + the geom's z). Modes: 'c' (MuJoCo C 3.10, golden hfield.py) and 'warp'
(MuJoCo Warp 3.10, golden hfield_warp.py)."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from .collision.geoms import HFIELD

MODES = {'c': 0, 'warp': 1}


@dataclass(frozen=True)
class HFieldGrid:
    heights: np.ndarray   # (nrow, ncol) float32 world z of every grid point
    dx: float
    dy: float
    zbot: float           # world z of the prisms' base
    ztop: float           # world z of the heightfield's top
    x0: float             # world x, y of grid point (0, 0)
    y0: float
    mode: str = 'warp'
    tolerance: float = 1e-6
    iterations: int = 35

    @classmethod
    def of_model(cls, m, mode, geom=None):
        """The (single) heightfield geom of a compiled model; its frame must be unrotated."""
        geom = int(np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_HFIELD)[0]) if geom is None else geom
        if not np.allclose(m.geom_quat[geom], [1, 0, 0, 0]) or m.geom_bodyid[geom] != 0:
            raise ValueError('the heightfield pass needs a world heightfield without rotation')
        h = int(m.geom_dataid[geom])
        nrow, ncol, adr = int(m.hfield_nrow[h]), int(m.hfield_ncol[h]), int(m.hfield_adr[h])
        s = m.hfield_size[h]
        pos = m.geom_pos[geom]
        data = m.hfield_data[adr:adr + nrow * ncol].reshape(nrow, ncol).astype(np.float64)
        return cls(heights=(data * s[2] + pos[2]).astype(np.float32), dx=2 * s[0] / (ncol - 1), dy=2 * s[1] / (nrow - 1),
                   zbot=float(pos[2] - s[3]), ztop=float(pos[2] + s[2]), x0=float(pos[0] - s[0]), y0=float(pos[1] - s[1]),
                   mode=mode, tolerance=float(m.opt.ccd_tolerance), iterations=int(m.opt.ccd_iterations))

    def placement(self, offset_xy, hfield_origin):
        """Per env (E, 5): c0, r0 of the env frame's origin (world offset_xy, on grid points) and the
        heightfield frame's origin in the env frame."""
        off = np.asarray(offset_xy, float).reshape(-1, 2)
        c = (off[:, 0] - self.x0) / self.dx
        r = (off[:, 1] - self.y0) / self.dy
        if np.abs(c - np.round(c)).max() > 1e-6 or np.abs(r - np.round(r)).max() > 1e-6:
            raise ValueError('env offsets must lie on heightfield grid points')
        o = np.asarray(hfield_origin, float)
        return np.c_[np.round(c), np.round(r), o[0] - off[:, 0], o[1] - off[:, 1], np.full(len(off), o[2])]


def header_lines(grid, pairs, pp, geom_type):
    """#defines and tables of rc_hfield.metal for the scene pass's pair order."""
    rows = [k for k, (a, b) in enumerate(pairs) if geom_type[a] == HFIELD or geom_type[b] == HFIELD]
    for k in rows:
        if geom_type[pairs[k][0]] != HFIELD or geom_type[pairs[k][1]] not in (2, 3):
            raise ValueError('the heightfield pass handles heightfield pairs with spheres and capsules')
    f = lambda v: f'{float(np.float32(v)):.9e}f'  # noqa: E731
    arr = lambda kind, name, vals: f'constant {kind} {name}[{len(vals)}] = {{{", ".join(vals)}}};'  # noqa: E731
    return [f'#define HF_NPAIR {len(rows)}', f'#define HF_NROW {grid.heights.shape[0]}',
            f'#define HF_NCOL {grid.heights.shape[1]}', f'#define HF_MODE {MODES[grid.mode]}',
            f'#define HF_ITERS {grid.iterations}', f'#define HF_DX {f(grid.dx)}', f'#define HF_DY {f(grid.dy)}',
            f'#define HF_ZBOT {f(grid.zbot)}', f'#define HF_ZTOP {f(grid.ztop)}', f'#define HF_TOL {f(grid.tolerance)}',
            arr('int', 'HF_PAIR', [str(k) for k in rows]), arr('int', 'HF_GEOM', [str(int(pairs[k][1])) for k in rows]),
            arr('float', 'HF_MARGIN', [f(pp.margin[k]) for k in rows]), arr('float', 'HF_GAP', [f(pp.gap[k]) for k in rows])]


def payload_lines(tm, m, body):
    """A per-env payload: a point mass at `body`'s centre of mass (its link's frame)."""
    link = int(tm.body_link[body])
    R, p = tm.bodies.rot[body], tm.bodies.pos[body]
    com = p + R @ m.body_ipos[body]
    return [f'#define PAYLOAD_LINK {link}'] + [f'#define PAYLOAD_COM_{a} {float(np.float32(v)):.9e}f' for a, v in zip('XYZ', com)]
