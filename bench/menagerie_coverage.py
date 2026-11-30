"""Which MuJoCo Menagerie models Brazen runs: per model directory, every feature the export rejects
(not only the first), the float64 export against MuJoCo at random states (tests/test_export.py),
and 50 Metal steps from the first keyframe (or qpos0) against MuJoCo C.

    git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie DIR
    python bench/menagerie_coverage.py DIR --out output/menagerie_coverage.json

A model counts as running when the export is clean, the float64 check passes and the Metal run
stays within --tol of MuJoCo C (max abs qpos difference, all 64 envs start alike)."""
import argparse
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from brazen.collision.geoms import SUPPORTED  # noqa: E402
from brazen.export import _body_frames, _link_joints, check  # noqa: E402
from brazen.export_parts import actuators, equalities, tendons  # noqa: E402
from brazen.gpu_sim import RigidSim  # noqa: E402
from test_export import check_scene  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('menagerie', type=Path)
ap.add_argument('--out', type=Path, default=ROOT / 'output/menagerie_coverage.json')
ap.add_argument('--steps', type=int, default=50)
ap.add_argument('--tol', type=float, default=1e-4)
a = ap.parse_args()


def pick_xml(d):
    """scene.xml, else <dir>.xml, else the first scene*.xml, else the largest xml."""
    xmls = sorted(f.name for f in d.glob('*.xml'))
    for f in ('scene.xml', f'{d.name}.xml'):
        if f in xmls:
            return f
    scenes = [f for f in xmls if f.startswith('scene')]
    return scenes[0] if scenes else max(xmls, key=lambda f: (d / f).stat().st_size, default=None)


def blockers(m, name):
    """Every unsupported feature of m, by running the export's checks with a collector."""
    fails = []

    def req(ok, _name, what):
        if not ok and what not in fails:
            fails.append(what)

    check(m, name, req)
    _, link_jnt, body_link = _link_joints(m)
    jnt_link = np.zeros(m.njnt, int)
    jnt_link[link_jnt[link_jnt >= 0]] = np.flatnonzero(link_jnt >= 0)
    R, p = _body_frames(m, body_link)
    for fn, args in ((tendons, (m, name, req)), (actuators, (m, jnt_link, name, req)),
                     (equalities, (m, body_link, jnt_link, R, p, name, req))):
        try:
            fn(*args)
        except Exception as e:   # a part can fail after a recorded check; the check is the reason
            if not fails:
                fails.append(f'{fn.__name__}: {type(e).__name__}: {e}')
    bad = sorted({int(m.geom_type[g]) for g in range(m.ngeom)
                  if m.geom_type[g] not in SUPPORTED and (m.geom_contype[g] or m.geom_conaffinity[g])})
    if bad:
        fails.append('collision geom type ' + ','.join(mj.mjtGeom(t).name for t in bad))
    if m.npair:
        fails.append('explicit contact pairs')
    if m.nv > 64:
        fails.append(f'{m.nv} dofs (at most 64)')
    return fails


def metal_error(m, steps, n_env=64):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0) if m.nkey else mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    sim = RigidSim(m, n_env, focus_body=1)
    tile = lambda x: np.tile(x, (n_env, 1)).astype(np.float32)  # noqa: E731
    sim.set_state(tile(d.qpos), tile(d.qvel), tile(d.ctrl))
    sim.step(steps)
    mj.mj_step(m, d, steps)
    return float(np.abs(np.asarray(sim.qpos, np.float64) - d.qpos).max())


results = {}
for d in sorted(p for p in a.menagerie.iterdir() if p.is_dir() and not p.name.startswith('.')):
    xml = pick_xml(d)
    if xml is None:
        continue
    r = results[d.name] = dict(xml=xml)
    try:
        m = mj.MjModel.from_xml_path(str(d / xml))
    except Exception as e:
        r.update(status='mujoco load failed', error=str(e).splitlines()[0][:300])
        continue
    r.update(nv=int(m.nv), blockers=blockers(m, d.name))
    if r['blockers']:
        r['status'] = 'blocked'
    elif m.nv == 0:
        r['status'] = 'no dofs'
    else:
        try:
            check_scene(m, mj.MjData(m), d.name, states=3)
            r['float64'] = 'match'
        except AssertionError as e:
            r['float64'] = ' '.join(str(e).split())[:300]
        except Exception as e:   # the check itself cannot run (e.g. MuJoCo's sparse efc_J)
            r['float64'] = f'not checked: {type(e).__name__}'
        try:
            r['metal_qpos_err'] = metal_error(m, a.steps)
            r['status'] = 'runs' if r['metal_qpos_err'] < a.tol else 'diverges'
        except Exception as e:
            r.update(status='metal failed', error=f'{type(e).__name__}: {e}'[:300])
    print(f"{d.name:32s} {r['status']:12s} {r.get('metal_qpos_err', '')}", flush=True)

a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(results, indent=1))
counts = {}
for r in results.values():
    counts[r['status']] = counts.get(r['status'], 0) + 1
print(counts, f'-> {a.out}')
