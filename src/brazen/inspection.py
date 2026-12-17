"""Inspect a compiled MuJoCo model and plan allocations without importing the Metal host."""
from numbers import Integral

import numpy as np

from .collision.buffers import CollisionBuffers, check_budget, estimate, work_capacity
from .collision.geoms import CAPSULE, HFIELD, SPHERE
from .collision.scene import CCD, PRIMITIVE, UNPORTED, Layout, classify_pairs
from .diagnostics import BrazenError
from .export import check, export
from .gpu_cpu import layout
from .gpu_model import DEFAULT_CON, DEFAULT_ROWS, DEFAULT_WORK, MAX_DOFS, fused_solve, header, simulation_buffers
from .hfield_gpu import HFieldGrid


def _feature(path, what):
    if what.startswith('integrator'):
        path, fix = 'model.opt.integrator', 'Choose Euler or implicitfast.'
    elif what.startswith('solver'):
        path, fix = 'model.opt.solver', 'Choose Newton.'
    elif '.actuator[' in path:
        fix = 'Use a fixed gain and affine or zero bias on a slide, hinge or fixed tendon.'
    elif '.tendon[' in path:
        fix = 'Use a fixed joint tendon without passive forces or armature.'
    elif '.equality[' in path:
        fix = 'Use a body connect or a hinge or slide joint equality.'
    else:
        fix = f'Remove {what} from the model before exporting.'
    return BrazenError('unsupported_feature', path, what, fix)


def _coverage(m, classified, errors):
    pairs, kind = classified
    other = pairs[kind == UNPORTED]
    hf = (m.geom_type[other[:, 0]] == HFIELD) & np.isin(m.geom_type[other[:, 1]], (SPHERE, CAPSULE))
    fields = np.unique(other[hf, 0])
    table = 0
    if len(fields) > 1:
        errors.append(BrazenError('multiple_heightfields', 'model.geom', 'The heightfield pass uses one grid.',
                                  'Use one unrotated heightfield attached to the world.'))
        hf[:] = False
    elif len(fields):
        try:
            table = HFieldGrid.of_model(m, 'c', int(fields[0])).heights.size
        except ValueError as exc:
            errors.append(BrazenError('invalid_heightfield', f'model.geom[{fields[0]}]', str(exc),
                                      'Attach the unrotated heightfield to the world.'))
            hf[:] = False
    missing = other[~hf]
    if len(missing):
        a, b = missing[0]
        errors.append(BrazenError('unsupported_pair', f'model.geom[{a},{b}]',
                                  f'{len(missing)} candidate pairs have no collision kernel.',
                                  'Use supported collision shapes for the listed geom ids or exclude those contacts.'))
    return dict(total=len(pairs), supported=int((kind >= 0).sum()), primitive=int((kind == PRIMITIVE).sum()),
                ccd=int((kind == CCD).sum()), heightfield_handled=other[hf].tolist(),
                unhandled=missing.tolist()), table


def inspect_model(model, n_env=1, focus_body=0, max_con=None, max_rows=None, work_per_env=None,
                  memory_budget_bytes=None):
    """Plan the standard RigidSim buffers, including a required heightfield grid.

    Pair ids are MuJoCo geometry ids. Byte counts exclude compiled pipelines,
    driver overhead and caller-owned arrays. No Metal context is created.
    """
    m = model
    errors = []
    limits = dict(n_env=n_env, max_con=DEFAULT_CON if max_con is None else max_con,
                  max_rows=DEFAULT_ROWS if max_rows is None else max_rows,
                  work_per_env=DEFAULT_WORK if work_per_env is None else work_per_env)
    for key, value in limits.items():
        if not isinstance(value, Integral) or value < 1:
            errors.append(BrazenError('invalid_capacity', key, f'Invalid {key}.', 'Use a positive integer.'))
        else:
            limits[key] = int(value)
    if not isinstance(focus_body, Integral) or not 0 <= focus_body < m.nbody:
        errors.append(BrazenError('invalid_focus', 'focus_body', f'Body {focus_body} does not exist.',
                                  f'Choose a body id from 0 to {m.nbody - 1}.'))
    if not 1 <= m.nv <= MAX_DOFS:
        errors.append(BrazenError('unsupported_dofs', 'model.nv', f'Found {m.nv} degrees of freedom.',
                                  f'Use a model with 1 to {MAX_DOFS} degrees of freedom.'))
    if m.npair:
        errors.append(_feature('model.pair', 'explicit contact pairs'))

    def collect(ok, path, what):
        if not ok:
            errors.append(_feature(path, what))

    check(m, 'model', collect)
    classified = classify_pairs(m)
    coverage, table = _coverage(m, classified, errors)
    result = dict(nq=m.nq, nv=m.nv, ngeom=m.ngeom, pairs=coverage, estimate=None,
                  requirements=['Pass hfield=HFieldGrid.of_model(model, "c") to RigidSim.'] if table else [])
    if not errors:
        tm = export(m)
        try:
            lay = Layout(m, classified)
            hdr = header(tm, lay.pairs, lay.pp, m.geom_bodyid, int(tm.body_link[focus_body]), limits['max_rows'],
                         limits['max_con'], m.opt.impratio, fused=fused_solve(tm))
            frames, extra = simulation_buffers(tm, layout(hdr), limits['n_env'], table)
            capacity = work_capacity(limits['n_env'], limits['work_per_env'], len(lay.pairs))
            buffers = CollisionBuffers(m, lay, limits['n_env'], limits['max_con'], capacity, frames, extra)
            result.update(estimate=estimate(buffers.sizes), limits=limits)
            check_budget(buffers.sizes, memory_budget_bytes)
        except BrazenError as exc:
            errors.append(exc)
        except ValueError as exc:
            errors.append(BrazenError('collision_layout', 'model.geom', str(exc),
                                      'Simplify the collision meshes or reduce the geometry count per body.'))
    return dict(ok=not errors, diagnostics=[err.to_dict() for err in errors], **result)
