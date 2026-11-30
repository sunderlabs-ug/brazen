"""Vendor-spec actuator force limits that MuJoCo's constant forcerange cannot express, applied
after it in the float64 golden (dynamics.actuation) and the float32 step (rs_dyn.metal).

envelopes: max |force| of a joint actuator as a function of its joint angle, tabulated on a
uniform grid and interpolated linearly, held at the end values outside it (Spot's knees, whose
linkage ratio changes with the angle).
pairs: |force_a - force_b| <= limit for two actuators driven through a differential (Spot's
SH1/EL0: the motors see (tau_sh1 - tau_el0) / N and tau_el0 / N, so tau_el0's own limit is a
constant forcerange and the pair limit bounds the difference)."""
from dataclasses import dataclass

import numpy as np

from .model import TRN_JOINT


@dataclass(frozen=True)
class ForceLimits:
    env_act: np.ndarray       # (E,) joint-transmission actuators with an envelope
    env_q0: np.ndarray        # (E,) joint angle of the first grid point
    env_dq: np.ndarray        # (E,) grid step (> 0)
    env_force: tuple          # E arrays of max |force| at the grid points (at least 2 each)
    pair_act: np.ndarray      # (P,) actuator a of each differential pair
    pair_partner: np.ndarray  # (P,) actuator b
    pair_limit: np.ndarray    # (P,) max |force_a - force_b|


def check(fl, tm):
    """Raise on limits the step cannot apply as stated."""
    act = tm.actuators
    for u in fl.env_act:
        if act.trntype[u] != TRN_JOINT:
            raise ValueError(f'actuator {u}: force envelopes need a joint transmission')
    if (np.asarray(fl.env_dq) <= 0).any() or any(len(f) < 2 for f in fl.env_force):
        raise ValueError('force envelopes need a positive grid step and at least two points')
    used = np.r_[fl.pair_act, fl.pair_partner].astype(int)
    if len(set(used.tolist())) != len(used):
        raise ValueError('an actuator may belong to one differential pair only')
    if len(fl.pair_act) and len(act.gain) > 32:
        raise ValueError('differential pairs need at most 32 actuators (rs_dyn.metal keeps their forces in lanes)')


def envelope(fl, e, qj):
    """Max |force| of envelope e at joint angle qj (float64, as the kernel interpolates in float32)."""
    f = np.asarray(fl.env_force[e], np.float64)
    t = np.clip((qj - fl.env_q0[e]) / fl.env_dq[e], 0.0, len(f) - 1)
    i = min(int(t), len(f) - 2)
    return f[i] + (t - i) * (f[i + 1] - f[i])


def apply(fl, tm, q, force, dforce):
    """Envelopes, then pairs, on actuator forces already clamped to forcerange; an active limit
    zeroes the actuator's d force / d velocity as forcerange's clamp does."""
    force, dforce = force.copy(), dforce.copy()
    lk = tm.links
    for e, u in enumerate(fl.env_act):
        lim = envelope(fl, e, q[lk.qposadr[tm.actuators.target[u]]])
        if abs(force[u]) >= lim:
            force[u], dforce[u] = np.clip(force[u], -lim, lim), 0.0
    for a, b, lim in zip(fl.pair_act, fl.pair_partner, fl.pair_limit):
        d = force[a] - force[b]
        if abs(d) >= lim:
            force[a], dforce[a] = force[b] + np.clip(d, -lim, lim), 0.0
    return force, dforce


def header_lines(tm, arr):
    """rs_model.h tables of tm's limits (arr: gpu_model._arr); FL_NENV and FL_NPAIR 0 without them."""
    fl, nu = tm.force_limits, len(tm.actuators.gain)
    if fl is None:
        return ['#define FL_NENV 0', '#define FL_NPAIR 0']
    check(fl, tm)
    a_env = np.full(nu, -1)
    a_env[np.asarray(fl.env_act, int)] = np.arange(len(fl.env_act))
    n = [len(f) for f in fl.env_force]
    flat = np.concatenate([np.asarray(f, np.float64) for f in fl.env_force]) if n else np.zeros(1)
    return [f'#define FL_NENV {len(fl.env_act)}', f'#define FL_NPAIR {len(fl.pair_act)}',
            arr('int', 'A_ENV', a_env), arr('float', 'ENV_Q0', fl.env_q0), arr('float', 'ENV_DQ', fl.env_dq),
            arr('int', 'ENV_ADR', np.cumsum([0] + n)[:-1]), arr('int', 'ENV_N', n), arr('float', 'ENV_F', flat),
            arr('int', 'FL_PAIR_A', fl.pair_act), arr('int', 'FL_PAIR_B', fl.pair_partner),
            arr('float', 'FL_PAIR_L', fl.pair_limit)]
