// QCQPs of the float32 noslip pass (golden: brazen/noslip.qcqp), ported from MuJoCo 4.0.1
// engine_util_solve.c mju_QCQP, mju_QCQP2 and mju_QCQP3; Copyright 2021 DeepMind Technologies
// Limited, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0; modified: float32,
// Metal, block size a template constant so the small arrays stay in registers.

// mju_QCQP: min 0.5 x'Ax + x'b s.t. sum (x_i/d_i)^2 <= r^2 for a block of N <= 5 rows (N a
// template constant so the small arrays stay in registers); returns constrained
template <int N> inline bool qcqp_n(thread const float *A, thread const float *b, thread const float *d, float r, thread float *x) {
    float As[N * N], bs[N], L[N * N], la = 0.0f;
    UNROLL_FULL for (int i = 0; i < N; ++i) { bs[i] = b[i] * d[i]; UNROLL_FULL for (int j = 0; j < N; ++j) As[i * N + j] = A[i * N + j] * d[i] * d[j]; }
    for (int iter = 0; iter < 20; ++iter) {
        int rank = N;
        UNROLL_FULL for (int j = 0; j < N; ++j) {   // mju_cholFactor of As + la I with mindiag 1e-10
            float t = As[j * N + j] + la;
            UNROLL_FULL for (int k = 0; k < j; ++k) t -= L[j * N + k] * L[j * N + k];
            if (t < 1e-10f) { t = 1e-10f; rank--; }
            L[j * N + j] = sqrt(t);
            UNROLL_FULL for (int i = j + 1; i < N; ++i) {
                float s = As[i * N + j];
                UNROLL_FULL for (int k = 0; k < j; ++k) s -= L[i * N + k] * L[j * N + k];
                L[i * N + j] = s / L[j * N + j];
            }
        }
        if (rank < N) { UNROLL_FULL for (int i = 0; i < N; ++i) x[i] = 0.0f; return false; }
        float y[N], z[N];
        UNROLL_FULL for (int i = 0; i < N; ++i) { float s = bs[i]; UNROLL_FULL for (int k = 0; k < i; ++k) s -= L[i * N + k] * y[k]; y[i] = s / L[i * N + i]; }
        UNROLL_FULL for (int i = N - 1; i >= 0; --i) { float s = y[i]; UNROLL_FULL for (int k = i + 1; k < N; ++k) s -= L[k * N + i] * y[k]; y[i] = s / L[i * N + i]; }
        float val = -r * r;
        UNROLL_FULL for (int i = 0; i < N; ++i) { x[i] = -y[i]; val += x[i] * x[i]; }
        if (val < 1e-10f) break;
        UNROLL_FULL for (int i = 0; i < N; ++i) { float s = x[i]; UNROLL_FULL for (int k = 0; k < i; ++k) s -= L[i * N + k] * z[k]; z[i] = s / L[i * N + i]; }
        UNROLL_FULL for (int i = N - 1; i >= 0; --i) { float s = z[i]; UNROLL_FULL for (int k = i + 1; k < N; ++k) s -= L[k * N + i] * z[k]; z[i] = s / L[i * N + i]; }
        float deriv = 0.0f;
        UNROLL_FULL for (int i = 0; i < N; ++i) deriv += x[i] * z[i];
        deriv *= -2.0f;
        float delta = -val / deriv;
        if (delta < 1e-10f) break;
        la += delta;
    }
    UNROLL_FULL for (int i = 0; i < N; ++i) x[i] *= d[i];
    return la != 0.0f;
}

// mju_QCQP2 / mju_QCQP3 (2 and 3 rows: the same multiplier iteration with the inverse of A + la
// as adjugate over determinant, C's determinant threshold); other sizes mju_QCQP
template <int N> inline bool qcqp(thread const float *A, thread const float *b, thread const float *d, float r, thread float *x) {
    if (N != 2 && N != 3) return qcqp_n<N>(A, b, d, r, x);
    float As[9], bs[3], v[3] = {0.0f, 0.0f, 0.0f}, la = 0.0f;
    UNROLL_FULL for (int i = 0; i < N; ++i) { bs[i] = b[i] * d[i]; UNROLL_FULL for (int j = 0; j < N; ++j) As[3 * i + j] = A[i * N + j] * d[i] * d[j]; }
    for (int iter = 0; iter < 20; ++iter) {
        float P[9], det;
        if (N == 2) {
            det = (As[0] + la) * (As[4] + la) - As[1] * As[1];
            P[0] = As[4] + la; P[4] = As[0] + la; P[1] = P[3] = -As[1];
        } else {
            float a11 = As[0] + la, a22 = As[4] + la, a33 = As[8] + la, a12 = As[1], a13 = As[2], a23 = As[5];
            P[0] = a22 * a33 - a23 * a23; P[4] = a11 * a33 - a13 * a13; P[8] = a11 * a22 - a12 * a12;
            P[1] = P[3] = a13 * a23 - a12 * a33; P[2] = P[6] = a12 * a23 - a13 * a22; P[5] = P[7] = a12 * a13 - a23 * a11;
            det = a11 * P[0] + a12 * P[1] + a13 * P[2];
        }
        if (det < 1e-10f) { UNROLL_FULL for (int i = 0; i < N; ++i) x[i] = 0.0f; return false; }
        float detinv = 1.0f / det, val = -r * r, vpv = 0.0f;
        UNROLL_FULL for (int i = 0; i < 9; ++i) P[i] *= detinv;
        UNROLL_FULL for (int i = 0; i < N; ++i) { float s = 0.0f; UNROLL_FULL for (int j = 0; j < N; ++j) s -= P[3 * i + j] * bs[j]; v[i] = s; val += s * s; }
        if (val < 1e-10f) break;
        UNROLL_FULL for (int i = 0; i < N; ++i) UNROLL_FULL for (int j = 0; j < N; ++j) vpv += v[i] * P[3 * i + j] * v[j];
        float delta = -val / (-2.0f * vpv);
        if (delta < 1e-10f) break;
        la += delta;
    }
    UNROLL_FULL for (int i = 0; i < N; ++i) x[i] = v[i] * d[i];
    return la != 0.0f;
}

// Two opposing pyramid edges f = (mid + y, mid - y): the unregularized minimum over y in [-mid, mid]
// with their sum, which carries the normal force, fixed (solNoSlip's pyramidal branch).
inline void edge_pair(thread const float *A, thread const float *b, thread const float *old, thread float *f) {
    float mid = 0.5f * (old[0] + old[1]), k1 = A[0] + A[3] - A[1] - A[2];
    float y = k1 < 1e-15f ? 0.0f : clamp(-(mid * (A[0] - A[3]) + b[0] - b[1]) / k1, -mid, mid);
    f[0] = mid + y;
    f[1] = mid - y;
}
