"""Export helpers for frames (bodies, geoms, sites), fixed tendons, actuators and equalities."""
import mujoco as mj
import numpy as np

from .spatial import quat_to_mat
from .model import EQ_CONNECT, EQ_JOINT, TRN_JOINT, TRN_TENDON, WORLD, Actuators, Equalities, Frames, Tendons

assert (TRN_JOINT, TRN_TENDON) == (int(mj.mjtTrn.mjTRN_JOINT), int(mj.mjtTrn.mjTRN_TENDON))
assert (EQ_CONNECT, EQ_JOINT) == (int(mj.mjtEq.mjEQ_CONNECT), int(mj.mjtEq.mjEQ_JOINT))


def frames(body_link, R, p, bodyid, pos, quat):
    """Frames of objects attached to MuJoCo bodies, re-expressed in their links."""
    rot = np.array([R[b] @ quat_to_mat(q) for b, q in zip(bodyid, quat)]).reshape(-1, 3, 3)
    out = np.array([p[b] + R[b] @ x for b, x in zip(bodyid, pos)]).reshape(-1, 3)
    return Frames(link=body_link[bodyid].copy(), pos=out, rot=rot)


def local_frames(m, bodyid, pos, quat, sameframe):
    """Object pose in its body as MuJoCo C evaluates it: mj_kinematics takes the body or inertial
    frame (or rotation) directly where the compiler flagged them as equal (mjtSameFrame), and the
    stored pos/quat can differ from those frames in the last digits (~1e-6 for mesh geoms)."""
    pos, quat = pos.copy(), quat.copy()
    for i, (b, same) in enumerate(zip(bodyid, sameframe)):
        if same == mj.mjtSameFrame.mjSAMEFRAME_BODY:
            pos[i], quat[i] = 0.0, (1.0, 0.0, 0.0, 0.0)
        elif same == mj.mjtSameFrame.mjSAMEFRAME_INERTIA:
            pos[i], quat[i] = m.body_ipos[b], m.body_iquat[b]
        elif same == mj.mjtSameFrame.mjSAMEFRAME_BODYROT:
            quat[i] = (1.0, 0.0, 0.0, 0.0)
        elif same == mj.mjtSameFrame.mjSAMEFRAME_INERTIAROT:
            quat[i] = m.body_iquat[b]
    return pos, quat


def check_parts(m, name, require):
    for t in range(m.ntendon):
        path = f'{name}.tendon[{t}]'
        a, n = m.tendon_adr[t], m.tendon_num[t]
        require((m.wrap_type[a:a + n] == mj.mjtWrap.mjWRAP_JOINT).all(), path, 'spatial tendon')
        require(m.tendon_stiffness[t] == 0 and m.tendon_damping[t] == 0
                and m.tendon_frictionloss[t] == 0 and m.tendon_armature[t] == 0
                and not m.tendon_stiffnesspoly[t].any() and not m.tendon_dampingpoly[t].any()
                and not m.tendon_actfrclimited[t],
                path, 'tendon springs, damping, friction, armature or actuator force range')
    for a in range(m.nu):
        path = f'{name}.actuator[{a}]'
        trn = int(m.actuator_trntype[a])
        require(trn in (TRN_JOINT, TRN_TENDON), path, f'actuator transmission {trn}')
        require(m.actuator_dyntype[a] == mj.mjtDyn.mjDYN_NONE and m.actuator_actnum[a] == 0, path,
                'actuator dynamics')
        require(m.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED, path, 'non-fixed actuator gain')
        require(int(m.actuator_biastype[a]) in (int(mj.mjtBias.mjBIAS_AFFINE), int(mj.mjtBias.mjBIAS_NONE)), path, 'actuator bias')
        require(not m.actuator_gear[a, 1:].any(), path, 'actuator gear beyond the first component')
        require(m.actuator_damping[a] == 0 and m.actuator_armature[a] == 0 and not m.actuator_dampingpoly[a].any()
                and m.actuator_delay[a] == 0, path, 'actuator damping, armature or delay')
        if trn == TRN_JOINT:
            j = m.actuator_trnid[a, 0]
            require(int(m.jnt_type[j]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)), path,
                    'actuated free or ball joint')
    for e in range(m.neq):
        path = f'{name}.equality[{e}]'
        kind = int(m.eq_type[e])
        b1 = m.eq_obj1id[e]
        if kind == EQ_CONNECT:
            require(m.eq_objtype[e] == mj.mjtObj.mjOBJ_BODY, path, 'connect between sites')
        elif kind == EQ_JOINT:
            require(int(m.jnt_type[b1]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)), path, 'joint equality type')
        else:
            require(False, path, f'equality type {kind}')


def tendons(m):
    joints = m.wrap_objid[:m.nwrap]
    return Tendons(adr=m.tendon_adr.copy(), num=m.tendon_num.copy(), qposadr=m.jnt_qposadr[joints].copy(),
                   dof=m.jnt_dofadr[joints].copy(), coef=m.wrap_prm[:m.nwrap].copy(),
                   limited=m.tendon_limited.astype(bool), range=m.tendon_range.copy(), margin=m.tendon_margin.copy(),
                   solref=m.tendon_solref_lim.copy(), solimp=m.tendon_solimp_lim.copy(),
                   invweight0=m.tendon_invweight0.copy())


def actuators(m, jnt_link):
    target = m.actuator_trnid[:, 0].copy()
    joint = m.actuator_trntype == TRN_JOINT
    target[joint] = jnt_link[target[joint]]
    bias = np.where((m.actuator_biastype == mj.mjtBias.mjBIAS_AFFINE)[:, None], m.actuator_biasprm[:, :3], 0.0)
    return Actuators(trntype=m.actuator_trntype.copy(), target=target, gear=m.actuator_gear[:, 0].copy(),
                     gain=m.actuator_gainprm[:, 0].copy(), bias=bias, ctrllimited=m.actuator_ctrllimited.astype(bool),
                     ctrlrange=m.actuator_ctrlrange.copy(), forcelimited=m.actuator_forcelimited.astype(bool),
                     forcerange=m.actuator_forcerange.copy())


def equalities(m, body_link, jnt_link, R, p):
    n = m.neq
    obj1, obj2 = np.full(n, WORLD), np.full(n, WORLD)
    anchor1, anchor2, poly = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros((n, 5))
    for e in range(n):
        kind = int(m.eq_type[e])
        b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
        if kind == EQ_CONNECT:
            obj1[e], obj2[e] = body_link[b1], body_link[b2]
            anchor1[e] = p[b1] + R[b1] @ m.eq_data[e, 0:3]
            anchor2[e] = p[b2] + R[b2] @ m.eq_data[e, 3:6]
        elif kind == EQ_JOINT:
            obj1[e] = jnt_link[b1]
            obj2[e] = jnt_link[b2] if b2 >= 0 else -1
            poly[e] = m.eq_data[e, :5]
    return Equalities(type=m.eq_type.copy(), obj1=obj1, obj2=obj2, body1=m.eq_obj1id.copy(), body2=m.eq_obj2id.copy(),
                      anchor1=anchor1, anchor2=anchor2, poly=poly,
                      solref=m.eq_solref.copy(), solimp=m.eq_solimp.copy(), active=m.eq_active0.astype(bool))
