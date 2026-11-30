"""MuJoCo's primal constraint problem, solved in float64 by Newton's method (golden for the GPU).

minimize  1/2 (a - a0)^T M (a - a0) + sum of constraint costs at x = J a - aref
- equality rows: 1/2 D x^2; friction loss: Huber with slope frictionloss;
- limits: 1/2 D x^2 for x < 0;
- elliptic contacts (N = mu x_0, U_j = friction_j x_j, T = |U|): zero when N >= mu T (top),
  1/2 sum D x^2 when mu N + T <= 0 (bottom), else 1/2 dm (N - mu T)^2 with
  dm = D_0 / (mu^2 (1 + mu^2)) (cone surface).
The cost, forces and Hessian (including the cone block) follow MuJoCo Warp's solver.py
(Apache-2.0), a port of MuJoCo C. The problem is strictly convex, so any exact minimizer
reproduces MuJoCo's solution up to its tolerance; here the line search is exact (bracketed
root of the directional derivative) and Newton runs to a relative gradient of 1e-13.
"""
import numpy as np

from .constraints import EQUALITY, FRICTION


def evaluate(a, M, a0, J, aref, D, kind, fl, contacts):
    """(cost, gradient, row forces, quadratic-row mask, cone contacts [(rows, hcone)])."""
    x = J @ a - aref
    force, quad, cost = np.zeros(len(D)), np.zeros(len(D), bool), 0.0
    in_contact = np.zeros(len(D), bool)
    for start, dim, _, _ in contacts:
        in_contact[start:start + dim] = True
    for i in np.flatnonzero(~in_contact):
        if kind[i] == EQUALITY or (kind[i] != FRICTION and x[i] < 0):
            force[i], quad[i], cost = -D[i] * x[i], True, cost + 0.5 * D[i] * x[i] ** 2
        elif kind[i] == FRICTION:
            rf = fl[i] / D[i]
            if x[i] <= -rf:
                force[i], cost = fl[i], cost - fl[i] * (0.5 * rf + x[i])
            elif x[i] >= rf:
                force[i], cost = -fl[i], cost - fl[i] * (0.5 * rf - x[i])
            else:
                force[i], quad[i], cost = -D[i] * x[i], True, cost + 0.5 * D[i] * x[i] ** 2
    cones = []
    for start, dim, mu, fr in contacts:
        rows = np.arange(start, start + dim)
        xs = x[rows]
        if dim == 1:
            if xs[0] < 0:
                force[start], quad[start], cost = -D[start] * xs[0], True, cost + 0.5 * D[start] * xs[0] ** 2
            continue
        N, U = mu * xs[0], xs[1:] * fr[:dim - 1]
        T = np.sqrt(U @ U)
        if N >= mu * T or (T <= 0 and N >= 0):
            continue
        if mu * N + T <= 0 or (T <= 0 and N < 0):
            force[rows], quad[rows] = -D[rows] * xs, True
            cost += 0.5 * (D[rows] * xs * xs).sum()
            continue
        dm = D[start] / (mu * mu * (1 + mu * mu))
        nmt = N - mu * T
        fn = -dm * nmt * mu
        force[start] = fn
        force[rows[1:]] = -fn / T * U * fr[:dim - 1]
        cost += 0.5 * dm * nmt * nmt
        cones.append((rows, _cone_hessian(mu, fr, dim, N, U, dm)))
    r = a - a0
    cost += 0.5 * r @ M @ r
    return cost, M @ r - J.T @ force, force, quad, cones


def _cone_hessian(mu, fr, dim, n, U, dm):
    u = np.r_[n, U]
    t = max(np.sqrt(U @ U), 1e-15)
    ttt = max(t ** 3, 1e-15)
    h = np.zeros((dim, dim))
    for i in range(dim):
        for j in range(i + 1):
            if i == 0 and j == 0:
                v = 1.0
            elif j == 0:
                v = -mu / t * u[i]
            else:
                v = mu * n / ttt * u[i] * u[j] + ((mu * mu - mu * n / t) if i == j else 0.0)
            s = np.r_[mu, fr[:dim - 1]]
            h[i, j] = h[j, i] = v * dm * s[i] * s[j]
    return h


def hessian(M, J, D, quad, cones):
    H = M + (J[quad].T * D[quad]) @ J[quad]
    for rows, h in cones:
        H += J[rows].T @ h @ J[rows]
    return H


def _line_search(a, d, args):
    """alpha minimizing cost(a + alpha d): root of the directional derivative by bracketing."""
    slope = lambda al: evaluate(a + al * d, *args)[1] @ d  # noqa: E731
    lo, hi = 0.0, 1.0
    while slope(hi) < 0:
        lo, hi = hi, 2 * hi
        if hi > 1e6:
            return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if slope(mid) < 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def solve(M, a0, J, aref, D, kind, fl, contacts, iterations=100):
    """(qacc, row forces, qfrc_constraint, iterations used)."""
    args = (M, a0, J, aref, D, kind, fl, contacts)
    a = a0.copy()
    scale = max(1.0, np.abs(M @ a0).max(), np.abs(J.T @ (D * aref)).max() if len(D) else 0.0)
    for it in range(iterations):
        _, grad, force, quad, cones = evaluate(a, *args)
        if np.abs(grad).max() < 1e-13 * scale:
            break
        d = -np.linalg.solve(hessian(M, J, D, quad, cones), grad)
        a = a + _line_search(a, d, args) * d
    _, _, force, _, _ = evaluate(a, *args)
    return a, force, J.T @ force, it
