# Ported from MuJoCo 4.0.1, src/engine/engine_solver.c (solNoSlip, inertiaScale, ARdiaginv, extractBlock,
# residual, costChange, solveQCQP) and engine_util_solve.c (mju_QCQP2, mju_QCQP3, mju_QCQP,
# mju_cholFactor, mju_cholSolve). Copyright 2021 DeepMind Technologies Limited. Licensed under
# the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Modified:
# translated to Python/NumPy as the float64 golden for the GPU step.
"""MuJoCo's noslip post-pass: after the main solver, Gauss-Seidel sweeps over the dry-friction
rows and the friction components of contacts (elliptic, or opposing pyramid edges) with the soft-constraint regularizer R
removed (no slip), normal forces fixed, per constraint island, until the cost improvement,
scaled by the inverse trace of the island's inertia (MuJoCo 4), drops below noslip_tolerance."""
import math

import numpy as np

from .constraints import CONTACT, FRICTION

MINVAL = 1e-15


def islands(J):
    """Row lists of the constraint islands: dofs coupled through a row share an island."""
    nv = J.shape[1]
    parent = list(range(nv))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for row in J:
        dofs = np.flatnonzero(row)
        for d in dofs[1:]:
            parent[find(d)] = find(dofs[0])
    groups = {}
    for i, row in enumerate(J):
        dofs = np.flatnonzero(row)
        groups.setdefault(find(dofs[0]) if len(dofs) else -1, []).append(i)
    return sorted(groups.values(), key=lambda rows: rows[0])


def _chol(A, n, mindiag):
    L, rank = A.copy(), n
    for j in range(n):
        t = L[j, j] - (L[j, :j] @ L[j, :j] if j else 0.0)
        if t < mindiag:
            t, rank = mindiag, rank - 1
        L[j, j] = math.sqrt(t)
        inv = 1 / L[j, j]
        for i in range(j + 1, n):
            L[i, j] = (L[i, j] - L[i, :j] @ L[j, :j]) * inv
    return L, rank


def _chol_solve(L, b):
    n, x = len(b), b.copy()
    for i in range(n):
        x[i] = (x[i] - (L[i, :i] @ x[:i] if i else 0.0)) / L[i, i]
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            x[i] -= L[j, i] * x[j]
        x[i] /= L[i, i]
    return x


def _qcqp_small(A, b, d, r):
    """mju_QCQP2 / mju_QCQP3: the multiplier's Newton iteration with the explicit inverse of
    A + la (adjugate over determinant) and C's determinant threshold."""
    n = len(b)
    bs, As = b * d, A * np.outer(d, d)
    la, v = 0.0, np.zeros(n)
    for _ in range(20):
        Al = As + la * np.eye(n)
        if n == 2:
            det = Al[0, 0] * Al[1, 1] - Al[0, 1] * Al[0, 1]
            adj = np.array([[Al[1, 1], -Al[0, 1]], [-Al[0, 1], Al[0, 0]]])
        else:
            adj = np.array([[Al[1, 1] * Al[2, 2] - Al[1, 2] ** 2, Al[0, 2] * Al[1, 2] - Al[0, 1] * Al[2, 2],
                             Al[0, 1] * Al[1, 2] - Al[0, 2] * Al[1, 1]],
                            [0.0, Al[0, 0] * Al[2, 2] - Al[0, 2] ** 2, Al[0, 1] * Al[0, 2] - Al[1, 2] * Al[0, 0]],
                            [0.0, 0.0, Al[0, 0] * Al[1, 1] - Al[0, 1] ** 2]])
            adj[1, 0], adj[2, 0], adj[2, 1] = adj[0, 1], adj[0, 2], adj[1, 2]
            det = Al[0, 0] * adj[0, 0] + Al[0, 1] * adj[0, 1] + Al[0, 2] * adj[0, 2]
        if det < 1e-10:
            return np.zeros(n), False
        P = adj / det
        v = -P @ bs
        val = v @ v - r * r
        if val < 1e-10:
            break
        deriv = -2.0 * (v @ P @ v)
        delta = -val / deriv
        if delta < 1e-10:
            break
        la += delta
    return v * d, la != 0


def qcqp(A, b, d, r):
    """min 0.5 x'Ax + x'b s.t. sum (x_i / d_i)^2 <= r^2: mju_QCQP2 / mju_QCQP3 for 2 and 3
    rows (as engine_solver.c picks them), else mju_QCQP. Returns (x, constrained)."""
    n = len(b)
    if n in (2, 3):
        return _qcqp_small(A, b, d, r)
    bs, As = b * d, A * np.outer(d, d)
    la, x = 0.0, np.zeros(n)
    for _ in range(20):
        L, rank = _chol(As + la * np.eye(n), n, 1e-10)
        if rank < n:
            return np.zeros(n), False
        x = -_chol_solve(L, bs)
        val = x @ x - r * r
        if val < 1e-10:
            break
        deriv = -2.0 * (x @ _chol_solve(L, x))
        delta = -val / deriv
        if delta < 1e-10:
            break
        la += delta
    return x * d, la != 0


def _edge_pair(A, b, old):
    """Two opposing pyramid edges (mid + y, mid - y): the best y in [-mid, mid], their sum fixed."""
    mid, k1 = 0.5 * (old[0] + old[1]), A[0, 0] + A[1, 1] - A[0, 1] - A[1, 0]
    y = 0.0 if k1 < MINVAL else min(max(-(mid * (A[0, 0] - A[1, 1]) + b[0] - b[1]) / k1, -mid), mid)
    return np.array([mid + y, mid - y])


def _cost_change(A, force, old, res):
    delta = force - old
    change = 0.5 * delta @ A @ delta + delta @ res
    return (old.copy(), 0.0) if change > 1e-10 else (force, change)


def dof_trees(parent):
    """Kinematic tree (root dof) of every dof, from MuJoCo's dof_parentid."""
    out = []
    for i in range(len(parent)):
        while parent[i] >= 0:
            i = parent[i]
        out.append(i)
    return np.array(out)


def inertia_scale(M, J, rows, trees):
    """MuJoCo 4's inertiaScale: 1 / trace of M over the island's dofs (the dofs of every tree a
    row of the island touches; all dofs for the monolithic solve, trees None)."""
    if trees is None:
        dofs = np.arange(M.shape[0])
    else:
        touched = set(trees[np.flatnonzero(np.any(J[rows] != 0, axis=0))])
        dofs = np.flatnonzero([t in touched for t in trees])
    return 1 / max(MINVAL, float(np.trace(M[np.ix_(dofs, dofs)])))


def noslip(M, a0, J, aref, D, kind, fl, contacts, force, iterations, tolerance, dof_parent, by_island=True,
           pyramids=()):
    """Noslip-corrected row forces (and the count of sweeps per island; one island when
    MuJoCo's islands are disabled)."""
    R = 1.0 / D
    AR = J @ np.linalg.solve(M, J.T) + np.diag(R)
    b = J @ a0 - aref
    f = force.copy()
    trees = dof_trees(dof_parent) if by_island else None
    starts = {c[0]: c for c in contacts}
    pairs = {s + 2 * j for s, dim in pyramids for j in range(dim - 1)}   # first rows of opposing edges
    sweeps = []
    for rows in (islands(J) if by_island else [list(range(len(D)))]):
        scale = inertia_scale(M, J, rows, trees)
        arinv = {i: 1 / max(MINVAL, AR[i, i] - R[i]) for i in rows}
        it = 0
        while it < iterations:
            improvement = sum(0.5 * f[i] * f[i] * R[i] for i in rows) if it == 0 else 0.0
            for i in rows:
                if kind[i] != FRICTION:
                    continue
                res = b[i] + AR[i] @ f - R[i] * f[i]
                old = f[i]
                f[i] = min(max(f[i] - res * arinv[i], -fl[i]), fl[i])
                delta = f[i] - old
                improvement -= 0.5 * delta * delta / arinv[i] + delta * res
            for i in rows:
                if i in pairs:
                    sl = slice(i, i + 2)
                    res = b[sl] + AR[sl] @ f - R[sl] * f[sl]
                    old, Ac = f[sl].copy(), AR[sl, sl] - np.diag(R[sl])
                    f[sl], change = _cost_change(Ac, _edge_pair(Ac, res - Ac @ old, old), old, res)
                    improvement -= change
                    continue
                if kind[i] != CONTACT or i not in starts or starts[i][1] == 1:   # frictionless contacts: none
                    continue
                _, dim, _, mu = starts[i]
                sl = slice(i + 1, i + dim)
                res = b[sl] + AR[sl] @ f - R[sl] * f[sl]
                old = f[sl].copy()
                Ac = AR[sl, sl].copy()
                Ac[np.diag_indices(dim - 1)] = np.maximum(1e-10, np.diag(Ac) - R[sl])
                bc = res - Ac @ old
                if f[i] < MINVAL:
                    new = np.zeros(dim - 1)
                else:
                    v, active = qcqp(Ac, bc, mu[:dim - 1], f[i])
                    if active:
                        s = sum(v[j] * v[j] / (mu[j] * mu[j]) for j in range(dim - 1))
                        v = v * math.sqrt(f[i] * f[i] / max(MINVAL, s))
                    new = v
                new, change = _cost_change(Ac, new, old, res)
                f[sl] = new
                improvement -= change
            it += 1
            if improvement * scale < tolerance:
                break
        sweeps.append(it)
    return f, sweeps
