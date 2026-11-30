"""3-vector helpers on Python floats in MuJoCo C's arithmetic order, for the float64 goldens
ported from MuJoCo C. Vectors are lists of 3 floats; matrices row-major lists of 9 floats."""
import math

MINVAL = 1e-15
MINVAL2 = MINVAL * MINVAL
MAXVAL2 = 1e10 * 1e10
MAX_LIMIT = 1.7976931348623157e308   # DBL_MAX


def fdiv(a, b):
    """a / b with IEEE semantics for b == 0 (C divides by zero in degenerate branches)."""
    if b != 0:
        return a / b
    if a == 0 or a != a:
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def add3(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def sub3(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def scl3(a, s):
    return [s * a[0], s * a[1], s * a[2]]


def cross3(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm3(a):
    return math.sqrt(dot3(a, a))


def det3(a, b, c):
    return a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])


def normalize3(v):
    """mju_normalize3: (norm, unit vector; (1, 0, 0) below MINVAL)."""
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < MINVAL:
        return n, [1.0, 0.0, 0.0]
    inv = 1 / n
    return n, [v[0] * inv, v[1] * inv, v[2] * inv]


def mat_vec(m, v):
    return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]


def mat_t_vec(m, v):
    return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2], m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]


def local_to_global(m, v, pos):
    r = mat_vec(m, v)
    return [r[0] + pos[0], r[1] + pos[1], r[2] + pos[2]]


def mat_mat(a, b):
    return [a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j] for i in range(3) for j in range(3)]


def lincomb(coef, vs):
    """C's lincomb for n = len(vs) vectors (sum in index order)."""
    if not vs:
        return [0.0, 0.0, 0.0]
    out = [coef[0] * vs[0][0], coef[0] * vs[0][1], coef[0] * vs[0][2]]
    for c, v in zip(coef[1:len(vs)], vs[1:]):
        out = [out[0] + c * v[0], out[1] + c * v[1], out[2] + c * v[2]]
    return out


def make_frame(n, tangent=None):
    """mju_makeFrame from a normal and an optional tangent hint: rows (normal, y, z) as lists."""
    _, a = normalize3(n)
    if tangent is not None and dot3(tangent, tangent) >= 0.25:
        b = list(tangent)
    else:
        b = [0.0, 1.0, 0.0] if -0.5 < a[1] < 0.5 else [0.0, 0.0, 1.0]
    d = dot3(a, b)
    b = [b[0] - a[0] * d, b[1] - a[1] * d, b[2] - a[2] * d]
    _, b = normalize3(b)
    return [a, b, cross3(a, b)]
