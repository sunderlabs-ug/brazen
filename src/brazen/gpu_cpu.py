"""CPU build of the float32 step kernels (native/rs_*.metal) for one model, to check them
against the float64 golden (brazen/step.py) env by env."""
import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .collision.native import NATIVE
from .gpu_model import header

SCRATCH = ('R', 'P', 'S', 'origin', 'J', 'aref', 'D', 'kind', 'force', 'count', 'qderiv')
WORK = ('M', 'smooth', 'bias', 'a0', 'qacc', 'qfrc_constraint')
_F = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
_I = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')


class StepCounter:
    """Flops of one kinematics + step per GPU kernel: kinematics, prepare, Newton, finish
    (rs_count.cpp: the step's source with a counting scalar)."""

    def __init__(self, header_dir, out_dir):
        # a fresh directory per build: dlopen returns an already loaded library of the same path
        lib = Path(tempfile.mkdtemp(dir=out_dir)) / 'librs_count.dylib'
        subprocess.run(['clang++', '-std=c++17', '-O1', '-shared', '-fPIC', '-I', str(header_dir), '-I', str(NATIVE),
                        str(NATIVE / 'rs_count.cpp'), '-o', str(lib)], check=True)
        self.lib = ctypes.CDLL(str(lib))
        self.lib.rs_count.argtypes = [_F, _F, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                      np.ctypeslib.ndpointer(np.int64, flags='C_CONTIGUOUS')]
        self.lib.rs_count.restype = ctypes.c_longlong

    def __call__(self, st, contacts):
        c = np.ascontiguousarray(contacts.ravel() if len(contacts) else np.zeros(14, np.float32), np.float32)
        status, parts = ctypes.c_int(0), np.zeros(4, np.int64)
        self.lib.rs_count(np.ascontiguousarray(st, np.float32), c, len(contacts), len(st), ctypes.byref(status), parts)
        if status.value:
            raise RuntimeError(f'step status {status.value}')
        return parts


class CpuStep:
    """rs_kinematics and rs_step on the CPU for a TreeModel and its scene's pairs."""

    def __init__(self, tm, pairs, pp, geom_body, focus_link, impratio, max_rows=256, max_con=64, out_dir=None, screws=()):
        d = Path(out_dir or tempfile.mkdtemp())
        self.dir = d
        hdr = header(tm, pairs, pp, geom_body, focus_link, max_rows, max_con, impratio, screws)
        (d / 'rs_model.h').write_text(hdr)
        self.layout = layout(hdr)
        lib = d / 'librs_cpu.dylib'
        subprocess.run(['clang++', '-std=c++17', '-O2', '-ffp-contract=off', '-shared', '-fPIC', '-I', str(d), '-I', str(NATIVE),
                        str(NATIVE / 'rs_cpu.cpp'), '-o', str(lib)], check=True)
        self.lib = ctypes.CDLL(str(lib))
        self.lib.rs_sizes.argtypes = [_I]
        self.lib.rs_kin.argtypes = [_F, _F, _F]
        self.lib.rs_one_step.argtypes = [_F, _F, _F, _F, ctypes.c_int]
        self.lib.rs_one_step.restype = ctypes.c_int
        sizes = np.zeros(3, np.int32)
        self.lib.rs_sizes(sizes)
        self.st_stride, self.sc_stride, self.tw_size = (int(x) for x in sizes)
        self.work = np.zeros(self.tw_size, np.float32)
        self.lib.rs_offsets.argtypes = [_I]
        off = np.zeros(len(SCRATCH) + len(WORK), np.int32)
        self.lib.rs_offsets(off)
        self.offsets = dict(zip(SCRATCH + WORK, off.tolist()))
        self.max_rows = max_rows
        self.tm, self.ngeom = tm, len(tm.geoms.link)

    def state(self, q, qd, ctrl, mocap_pos, mocap_quat, gain=None, bias=None, xfrc=None, warm=None, eq_active=None,
              frictionloss=None, limited=None):
        """One env's state; actuator gain (U,) and bias (U, 3) default to the exported model's;
        xfrc (L, 6): applied force and torque per link at its origin (default none); warm (NV,):
        the solver's warmstart, MuJoCo's qacc_warmstart (default zero, as after mj_resetData);
        eq_active (NEQ,) and frictionloss (NV,): MuJoCo's d.eq_active and current dof_frictionloss
        and limited (L,) joint-limit flags per link (default the exported model's)."""
        tm = self.tm
        st = np.zeros(self.st_stride, np.float32)
        nu = len(tm.actuators.gain)
        st[:tm.nq], st[tm.nq:tm.nq + tm.nv], st[tm.nq + tm.nv:tm.nq + tm.nv + nu] = q, qd, ctrl
        o = tm.nq + tm.nv + nu
        st[o:o + 3 * tm.nmocap] = np.ravel(mocap_pos)
        st[o + 3 * tm.nmocap:o + 7 * tm.nmocap] = np.ravel(mocap_quat)
        o += 7 * tm.nmocap
        st[o:o + nu] = tm.actuators.gain if gain is None else gain
        st[o + nu:o + 4 * nu] = np.ravel(tm.actuators.bias if bias is None else bias)
        nl = len(tm.links.parent)
        if xfrc is not None:
            st[o + 4 * nu:o + 4 * nu + 6 * nl] = np.ravel(xfrc)
        if warm is not None:
            st[o + 4 * nu + 6 * nl:o + 4 * nu + 6 * nl + tm.nv] = warm
        lo = self.layout
        st[lo['ST_EQACT']:lo['ST_EQACT'] + len(tm.equalities.type)] = tm.equalities.active if eq_active is None else eq_active
        st[lo['ST_FRIC']:lo['ST_FRIC'] + tm.nv] = tm.dofs.frictionloss if frictionloss is None else frictionloss
        st[lo['ST_LIM']:lo['ST_LIM'] + nl] = tm.joints.limited if limited is None else limited
        return st

    def screws(self, st):
        """The screw engagement update (rs_screw.metal) on one env's state, in place."""
        self.lib.rs_screws.argtypes = [_F]
        self.lib.rs_screws(st)

    def kinematics(self, st):
        sc = np.zeros(self.sc_stride, np.float32)
        xpose = np.zeros(12 * self.ngeom, np.float32)
        self.lib.rs_kin(st, sc, xpose)
        return sc, xpose.reshape(self.ngeom, 12)

    def step(self, st, sc, contacts):
        """contacts: (n, 14) float32 rows as the collision pass writes them (pair id as int bits)."""
        c = np.ascontiguousarray(contacts, np.float32).reshape(-1)
        if c.size == 0:
            c = np.zeros(14, np.float32)
        return self.lib.rs_one_step(st, sc, self.work, c, len(contacts))

    def scratch(self, sc):
        """Named views of an env's scratch after a step: M, rows (J, aref, D, force) etc."""
        o, nv, L, mr = self.offsets, self.tm.nv, len(self.tm.links.parent), self.max_rows
        nr = int(sc[o['count']])
        get = lambda k, n: (self.work if k in WORK else sc)[o[k]:o[k] + n]  # noqa: E731
        return dict(R=get('R', 9 * L).reshape(L, 3, 3), P=get('P', 3 * L).reshape(L, 3), S=get('S', 6 * nv).reshape(nv, 6),
                    origin=get('origin', 3), M=get('M', nv * nv).reshape(nv, nv), qderiv=get('qderiv', nv * nv).reshape(nv, nv),
                    smooth=get('smooth', nv), bias=get('bias', nv), a0=get('a0', nv), qacc=get('qacc', nv),
                    qfrc_constraint=get('qfrc_constraint', nv), J=get('J', nv * mr).reshape(mr, nv)[:nr], aref=get('aref', nr),
                    D=get('D', nr), kind=get('kind', nr), force=get('force', nr), nrows=nr, ncon=int(sc[o['count'] + 1]))


def header_sizes(hdr):
    """The integer #defines of rs_model.h."""
    d = {}
    for line in hdr.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == '#define' and parts[2].lstrip('-').isdigit():
            d[parts[1]] = int(parts[2])
    return d


def layout(hdr):
    """Offsets of rs_common.metal's per-env state (ST_*), scratch (SC_*) and work area (TW_*,
    relative to SC_W) for a model header, with ST_STRIDE and SC_STRIDE."""
    d = header_sizes(hdr)
    nq, nv, nu, nm, nl, mr, mc = (d[k] for k in ('NQ', 'NV', 'NU', 'NMOCAP', 'NL', 'MAXROWS', 'MAXCON'))
    dr = d.get('LINK_DR', 0)
    o = {}

    def chain(prefix, start, items):
        at = start
        for name, size in items:
            o[prefix + name] = at
            at += size
        return at
    o['ST_STRIDE'] = chain('ST_', 0, [('Q', nq), ('QD', nv), ('CTRL', nu), ('MPOS', 3 * nm), ('MQUAT', 4 * nm),
                                      ('GAIN', nu), ('BIAS', 3 * nu), ('XFRC', 6 * nl),
                                      ('WARM', nv), ('EQACT', d['NEQ']), ('FRIC', nv), ('LIM', nl), ('HF', 5),
                                      ('PFRIC', d['NP'] if d['PAIR_FRICTION'] else 0), ('PAYLOAD', 1),
                                      ('LMASS', nl * dr), ('LCOM', 3 * nl * dr), ('ARM', nv * dr), ('STATS', 5)])
    links, dofs = d['DYN_NL'], d['DYN_NV']
    tw = chain('TW_', 0, [('M', nv * nv), ('L', dofs * nv), ('SMOOTH', nv), ('BIAS', nv), ('A0', nv), ('QACC', nv),
                          ('GRAD', nv), ('DIR', nv), ('TMP', nv), ('U', nv), ('COL', 6 * dofs), ('SCALAR', 32)])
    o['SC_STRIDE'] = chain('SC_', 0, [
        ('R', 9 * nl), ('P', 3 * nl), ('AXIS', 3 * nl), ('ANCHOR', 3 * nl), ('S', 6 * nv), ('ORIGIN', 4), ('V', 6 * nl),
        ('ACC', 6 * nl), ('J', d['J_COPIES'] * mr * nv), ('AREF', mr), ('D', mr), ('FL', mr), ('KIND', mr), ('FORCE', mr),
        ('JA', mr), ('JD', mr), ('FN', mr if d['NOSLIP_IT'] else 0), ('CON', 8 * mc), ('ZONE', mc), ('HC', d['HC_STRIDE'] * mc), ('XA', mr),
        ('INER', 13 * links), ('COMP', 13 * links), ('F', 12 * links), ('MOM', d['MOM_ROWS'] * nv), ('DF', nu), ('QDER', dofs * nv),
        ('COUNT', 4), ('W', tw)])
    return o


def strides(hdr):
    """(state, scratch) floats per env from rs_model.h's sizes (rs_common.metal's layout)."""
    o = layout(hdr)
    return o['ST_STRIDE'], o['SC_STRIDE']
