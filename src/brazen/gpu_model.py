"""A TreeModel and its scene's contact pairs as a generated C/Metal header (rs_model.h): sizes
as #defines and every model table as a `constant` array, for the float32 step kernels
(native/rs_*.metal). One header per compiled MuJoCo model; all envs share it.

Per-row constants are folded in here: an equality's or a pair's invweight (MuJoCo's
body_invweight0 / dof_invweight0 sums, as constraints.py uses them), and per pair the
mixed contact parameters (pairs.pair_params) in the scene pass's pair order."""
import numpy as np

from .force_limits import header_lines as force_limit_lines
from .model import BALL, EQ_CONNECT, WORLD
from .step import m_pattern

MAX_DOFS = 128
LANES = 32   # one Metal SIMD group per env (rs_common.metal)


DEFAULT_CON, DEFAULT_ROWS, DEFAULT_WORK = 64, 256, 384


def fused_solve(tm):
    """Explicit Euler can retire the inertias and factor after the mass solve."""
    return (8 <= tm.nv <= LANES and len(tm.links.parent) <= LANES
            and tm.euler and tm.pyramidal and not tm.noslip_iterations
            and not (tm.eulerdamp and tm.dofs.damping.any()))


def simulation_buffers(tm, offsets, n_env, table=0, env_floats=0, env_global=0):
    frames = (tm.geoms.link + 1, tm.geoms.pos, tm.geoms.rot, len(tm.links.parent) + 1)
    sizes = [4 * offsets['ST_STRIDE'] * n_env, 4 * (offsets['SC_STRIDE'] * n_env + table),
             4 * (n_env * (1 + env_floats) + env_global)]
    return frames, sizes


def _dof_masks(tm):
    """Per link: bits of the dofs on its chain (the dofs that move it), as rs_rows.point_jac walks."""
    lk, dof = tm.links, tm.dofs
    out = []
    for k in range(len(lk.parent)):
        link, last = k, -1
        while link >= 0 and last < 0:
            if lk.dofnum[link]:
                last = lk.dofadr[link] + lk.dofnum[link] - 1
            link = lk.parent[link]
        m, i = 0, last
        while i >= 0:
            m, i = m | (1 << int(i)), dof.parent[i]
        out.append(m)
    return out


def _levels(tm):
    """Links grouped by depth in the tree (LV_START offsets into LV_LINK) and each link's children
    (CH_ADR, CH_NUM into CH_LIST): the step's tree passes run one depth at a time, the links of a
    depth spread over lanes (rs_kin.metal, rs_dyn.metal)."""
    parent = np.asarray(tm.links.parent)
    depth = np.zeros(len(parent), int)
    for k in range(len(parent)):
        depth[k] = depth[parent[k]] + 1 if parent[k] >= 0 else 0
    order = np.argsort(depth, kind='stable')
    start = np.searchsorted(depth[order], np.arange(depth.max() + 2))
    children = [np.flatnonzero(parent == k) for k in range(len(parent))]
    adr = np.cumsum([0] + [len(c) for c in children])[:-1]
    flat = np.concatenate(children) if any(len(c) for c in children) else np.zeros(1, int)
    return len(start) - 1, start, order, adr, [len(c) for c in children], flat


def _dof_trees(tm):
    """Per dof: its kinematic tree (the root-most link above it), MuJoCo's unit of islands."""
    parent = tm.links.parent
    out = []
    for k in tm.dofs.link:
        while parent[k] >= 0:
            k = parent[k]
        out.append(k)
    return out


def _arr(kind, name, values):
    # Avoid implicit float64 promotion when a 64-bit mask includes bit 63.
    v = np.asarray(values, dtype=np.uint64 if kind == 'ulong' else None).ravel()
    if v.size == 0:
        v = np.zeros(1)
    if kind in ('int', 'uint'):
        body = ', '.join(str(int(x)) for x in v)
    elif kind == 'ulong':
        body = ', '.join(f'{int(x)}ul' for x in v)
    else:
        body = ', '.join(f'{float(np.float32(x)):.9e}f' for x in v)
    return f'constant {kind} {name}[{v.size}] = {{{body}}};'


def screw_tables(screws):
    """Constant tables of the screw state machine (rs_screw.metal) from ScrewParams."""
    out = [f'#define NSCREW {len(screws)}']
    if screws:
        ne = {len(s.eqs) for s in screws}
        if len(ne) != 1:
            raise ValueError(f'screw chains switch different numbers of equalities: {sorted(ne)}')
        out += [f'#define SW_NE {ne.pop()}',
                _arr('int', 'SW_QADR', [s.qadr for s in screws]), _arr('int', 'SW_DOF', [s.axial_dof for s in screws]),
                _arr('int', 'SW_EQ', [s.eqs for s in screws]), _arr('int', 'SW_STOP', [s.stop_link for s in screws]),
                _arr('float', 'SW_F', [[s.a0, s.lead, 2 * np.pi / s.fold, s.engage_below, s.on_axis, s.release_theta,
                                        s.friction] for s in screws])]
    return out


def header(tm, pairs, pp, geom_body, focus_link, max_rows, max_con, impratio, screws=(), extra=(), fused=False):
    """C source of rs_model.h. pairs: (P, 2) geoms in call order; pp: their PairParams;
    focus_link: link whose origin is the env-local frame origin (-1: world origin); screws:
    ScrewParams of screw chains whose engagement the step runs (rs_screw.metal); extra: lines
    that override the optional features' defaults below (per-env pair friction, a per-env
    payload, the heightfield pass: brazen/hfield_gpu.py)."""
    lk, dof, jt, eq, tn, act, fb = tm.links, tm.dofs, tm.joints, tm.equalities, tm.tendons, tm.actuators, tm.free_bodies
    L = len(lk.parent)
    if not 1 <= tm.nv <= MAX_DOFS:
        raise ValueError(f'{tm.nv} dofs: the step kernel requires 1 to {MAX_DOFS} dofs')
    masks = _dof_masks(tm)
    if tm.nv > 64:
        masks = [(mask & ((1 << 64) - 1), mask >> 64) for mask in masks]
    dims = {int(c) for c in np.asarray(pp.condim).ravel()}
    trees = _dof_trees(tm)
    # Noslip reuses cone storage and keeps the active block in registers.
    noslip = tm.noslip_iterations > 0
    # Device scratch sizes shared by gpu_cpu.layout and rs_common.metal.
    # Fused Euler keeps link temporaries and small Jacobians on chip. Direct
    # joint actuators in a single SIMD group need no matrix of moment arms.
    nu = len(act.gain)
    local_j = fused and 0 < max_rows <= LANES
    # Sorting finishes before any row is built. Only borrow the device
    # Jacobian when every contact record fits, including inactive contacts.
    hc_stride = 14 if tm.pyramidal and not noslip else 36
    if fused and not local_j and max_rows * tm.nv >= hc_stride * max_con:
        hc_stride = 0
    defs = dict(NQ=tm.nq, NV=tm.nv, NL=L, NU=nu, NEQ=len(eq.type), NT=len(tn.adr), NW=len(tn.coef),
                NMOCAP=tm.nmocap, NG=len(tm.geoms.link), NP=len(pairs), MAXROWS=max_rows, MAXCON=max_con,
                SINGLE_TREE=int(len(set(trees)) == 1), RS_FUSED_SOLVE=int(fused),
                DYN_NL=0 if fused else L, DYN_NV=0 if fused else tm.nv,
                MOM_ROWS=0 if fused and not len(tn.adr) and nu <= LANES else nu,
                J_COPIES=0 if local_j else 1,
                HC_STRIDE=hc_stride,
                FOCUS_LINK=focus_link, NOSLIP_IT=tm.noslip_iterations, ISLANDS=int(tm.islands),
                PYRAMIDAL=int(tm.pyramidal), EULER=int(tm.euler), EULERDAMP=int(tm.eulerdamp),
                IDENTITY_LINK_ROTATIONS=int((lk.rot == np.eye(3)).all()),
                HAS_DAMPING=int(dof.damping.any()), HAS_BALL=int((lk.jnt_type == BALL).any()), NTLIM=int(tn.limited.sum()),
                **{f'HAS_DIM{c}': int(c in dims) for c in (1, 3, 4, 6)})   # the condims pairs use
    fdefs = dict(DT=tm.timestep, NOSLIP_TOL=tm.noslip_tolerance, GX=tm.gravity[0],
                 GY=tm.gravity[1], GZ=tm.gravity[2], IMPRATIO_F=impratio)
    eq_iw = np.zeros(len(eq.type))
    for e in range(len(eq.type)):
        if eq.type[e] == EQ_CONNECT:
            eq_iw[e] = tm.body_invweight0[eq.body1[e], 0] + tm.body_invweight0[eq.body2[e], 0]
        else:
            k1, k2 = eq.obj1[e], eq.obj2[e]
            eq_iw[e] = dof.invweight0[lk.dofadr[k1]] + (dof.invweight0[lk.dofadr[k2]] if k2 >= 0 else 0.0)
    g1, g2 = pairs[:, 0], pairs[:, 1]
    pair_iw = tm.body_invweight0[geom_body[g1], 0] + tm.body_invweight0[geom_body[g2], 0]
    out = ['// Generated by brazen/gpu_model.py: do not edit.']
    out += [f'#define {k} {int(v)}' for k, v in defs.items()]
    out += [f'#define {k} {float(np.float32(v)):.9e}f' for k, v in fdefs.items()]
    out += [
        _arr('int', 'L_PARENT', lk.parent), _arr('int', 'L_MOCAP', lk.mocap), _arr('int', 'L_JTYPE', lk.jnt_type),
        _arr('int', 'L_QADR', lk.qposadr), _arr('int', 'L_DADR', lk.dofadr), _arr('int', 'L_DNUM', lk.dofnum),
_arr('int', 'L_ACTFRC', jt.actfrclimited),
        _arr('int', 'L_FREEGYRO', fb.eligible), _arr('ulong' if tm.nv > 32 else 'uint', 'L_DOFMASK', masks),
        _arr('float', 'L_POS', lk.pos), _arr('float', 'L_ROT', lk.rot), _arr('float', 'L_JAXIS', lk.jnt_axis),
        _arr('float', 'L_JPOS', lk.jnt_pos), _arr('float', 'L_MASS', lk.mass), _arr('float', 'L_COM', lk.com),
        _arr('float', 'L_INERTIA', lk.inertia), _arr('float', 'L_GCMASS', lk.gravcomp_mass),
        _arr('float', 'L_GCMOM', lk.gravcomp_moment), _arr('float', 'L_QPOS0', jt.qpos0),
        _arr('float', 'L_SPRINGREF', jt.springref), _arr('float', 'L_SPRINGQ', jt.springquat),
        _arr('float', 'L_STIFF', jt.stiffness),
        _arr('float', 'L_RANGE', jt.range), _arr('float', 'L_MARGIN', jt.margin), _arr('float', 'L_SOLREF', jt.solref),
        _arr('float', 'L_SOLIMP', jt.solimp), _arr('float', 'L_ACTFRCRANGE', jt.actfrcrange),
        _arr('int', 'D_LINK', dof.link), _arr('int', 'D_PARENT', dof.parent), _arr('int', 'D_TREE', trees),
        _arr('int', 'D_RELATED', m_pattern(tm)), _arr('float', 'D_ARMATURE', dof.armature),
        _arr('float', 'D_DAMPING', dof.damping),
        _arr('float', 'D_INVWEIGHT', dof.invweight0), _arr('float', 'D_FSOLREF', dof.friction_solref),
        _arr('float', 'D_FSOLIMP', dof.friction_solimp),
        _arr('int', 'G_LINK', tm.geoms.link), _arr('float', 'G_POS', tm.geoms.pos), _arr('float', 'G_ROT', tm.geoms.rot),
        _arr('int', 'T_ADR', tn.adr), _arr('int', 'T_NUM', tn.num), _arr('int', 'W_QADR', tn.qposadr),
        _arr('int', 'W_DOF', tn.dof), _arr('float', 'W_COEF', tn.coef), _arr('int', 'T_LIMITED', np.flatnonzero(tn.limited)),
        _arr('float', 'T_RANGE', tn.range), _arr('float', 'T_MARGIN', tn.margin), _arr('float', 'T_SOLREF', tn.solref),
        _arr('float', 'T_SOLIMP', tn.solimp), _arr('float', 'T_IW', tn.invweight0),
        _arr('int', 'A_TRN', act.trntype), _arr('int', 'A_TARGET', act.target), _arr('int', 'A_CTRLLIM', act.ctrllimited),
        _arr('int', 'A_FORCELIM', act.forcelimited), _arr('float', 'A_GEAR', act.gear),
        _arr('float', 'A_CTRLRANGE', act.ctrlrange),
        _arr('float', 'A_FORCERANGE', act.forcerange),
        _arr('int', 'E_TYPE', eq.type), _arr('int', 'E_OBJ1', eq.obj1), _arr('int', 'E_OBJ2', eq.obj2),
        _arr('float', 'E_ANCHOR1', eq.anchor1), _arr('float', 'E_ANCHOR2', eq.anchor2), _arr('float', 'E_POLY', eq.poly),
        _arr('float', 'E_SOLREF', eq.solref), _arr('float', 'E_SOLIMP', eq.solimp), _arr('float', 'E_IW', eq_iw),
        _arr('int', 'P_LINK1', tm.geoms.link[g1]), _arr('int', 'P_LINK2', tm.geoms.link[g2]),
        _arr('int', 'P_DIM', pp.condim), _arr('float', 'P_FRICTION', pp.friction), _arr('float', 'P_SOLREF', pp.solref),
        _arr('float', 'P_SOLIMP', pp.solimp), _arr('float', 'P_MARGIN', pp.margin), _arr('float', 'P_IW', pair_iw)]
    nlv, lv_start, lv_link, ch_adr, ch_num, ch_list = _levels(tm)
    out += [f'#define LV_N {nlv}', _arr('int', 'LV_START', lv_start), _arr('int', 'LV_LINK', lv_link),
            _arr('int', 'CH_ADR', ch_adr), _arr('int', 'CH_NUM', ch_num), _arr('int', 'CH_LIST', ch_list)]
    out += screw_tables(screws)
    out += force_limit_lines(tm, _arr)
    given = {line.split()[1] for line in extra if line.startswith('#define')}
    defaults = dict(PAIR_FRICTION=0, PAYLOAD_LINK=-1, HF_NPAIR=0, LINK_DR=0)
    out += [f'#define {k} {v}' for k, v in defaults.items() if k not in given] + list(extra)
    assert WORLD == -1
    return '\n'.join(out) + '\n'
