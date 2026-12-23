"""Part 3b: coefficient c of omega^2 at FINITE omega (Table 3 = tab:c, second column, D = 2).

The kinetic operator on matrices phi (indices a, b = 0..N-1 of the planar oscillator) is
    (K + mu) phi = D o phi - (omega/2) sum_j X_j phi X_j,     D_ab = (e_a + e_b)/2 + mu,
i.e. Z[(L_E + R_E)/2 - omega J] + mu with Z = 1, J = (1/2) sum_j L_{X_j} R_{X_j}, R_X phi = phi X
(this is X_j (x) X_j^T on H (x) H-bar). X1 is real symmetric and X2 = i Y with Y real antisymmetric,
so X2 phi X2 = -Y phi Y and the operator is real symmetric, positive definite for |omega| < 1.

The planar tadpole at the external level n is T(n) = T_L(n) + T_R(n),
    T_L(n) = sum_m [(K + mu)^{-1}]_{(n m),(n m)},   T_R(n) = sum_m [(K + mu)^{-1}]_{(m n),(m n)}.
The columns (n m), m = 0..N-1, are obtained by a block conjugate gradient with the diagonal
preconditioner D^{-1} (Appendix D, "One-loop coefficients"); every column converges separately.
Then, with Delta(omega) = T(1) - T(0) (finite difference between the levels 0 and e_1),
    a(omega)/a_0 = Delta(omega)/Delta(0),     c(omega) := (1 - a(omega)/a_0)/omega^2 .

Two values are printed: c_raw, the truncated result, and c_corr = c_raw + (leadC - leadT), where
leadC - leadT is the Weyl-tail correction of the leading part (2/D)R_0 - Disp/Z_2, the same as in
part3_coefficient_c.py (it is independent of omega). The CG solver is checked against dense
inversion for a small N, and c(omega -> 0) against the exact order-omega^2 coefficient c_exact.
"""
import numpy as np
from cgw.spectrum import planar, weyl_alpha


def make_ops(e, X, mu, omega):
    X1 = np.ascontiguousarray(X[0].real)
    Y = np.ascontiguousarray(X[1].imag)
    Dm = np.add.outer(e, e) / 2 + mu

    def apply(P):                                   # P: (k, N, N)
        return Dm * P - 0.5 * omega * (X1 @ P @ X1 - Y @ P @ Y)
    return apply, Dm


def block_cg(apply, Dm, B, tol=1e-12, maxit=2000):
    """Solve A x_k = b_k for each slice k of B with Jacobi-preconditioned CG (independent columns)."""
    Minv = 1.0 / Dm
    x = np.zeros_like(B)
    r = B.copy()
    z = Minv * r
    p = z.copy()
    rz = np.einsum("kij,kij->k", r, z)
    bnorm = np.sqrt(np.einsum("kij,kij->k", B, B))
    for it in range(maxit):
        Ap = apply(p)
        alpha = rz / np.einsum("kij,kij->k", p, Ap)
        x += alpha[:, None, None] * p
        r -= alpha[:, None, None] * Ap
        res = np.sqrt(np.einsum("kij,kij->k", r, r)) / bnorm
        if res.max() < tol:
            return x, it + 1, res.max()
        z = Minv * r
        rz_new = np.einsum("kij,kij->k", r, z)
        p = z + (rz_new / rz)[:, None, None] * p
        rz = rz_new
    return x, maxit, res.max()


def tadpole(e, X, mu, omega, n, both=False, tol=1e-12):
    """T_L(n) (+ T_R(n) if both) at finite omega; returns (T, iterations)."""
    N = len(e)
    apply, Dm = make_ops(e, X, mu, omega)
    B = np.zeros((N, N, N))
    B[np.arange(N), n, np.arange(N)] = 1.0          # columns (n, m)
    x, it, _ = block_cg(apply, Dm, B, tol)
    TL = x[np.arange(N), n, np.arange(N)].sum()
    if not both:
        return 2 * TL, it                            # T_R = T_L by the transpose symmetry
    B = np.zeros((N, N, N))
    B[np.arange(N), np.arange(N), n] = 1.0          # columns (m, n)
    x, it2, _ = block_cg(apply, Dm, B, tol)
    TR = x[np.arange(N), np.arange(N), n].sum()
    return TL + TR, max(it, it2), TL, TR


def dense_check():
    """CG against dense inversion, and T_L = T_R, for N = 24."""
    e, X = planar(0.5, 24, 30., 1400)
    mu, omega = 4., 0.9
    apply, Dm = make_ops(e, X, mu, omega)
    N = len(e)
    I = np.eye(N * N).reshape(N * N, N, N)
    A = apply(I).reshape(N * N, N * N)
    G = np.linalg.inv(A)
    d = np.diag(G).reshape(N, N)
    err = 0.0
    for n in (0, 1):
        T, _, TL, TR = tadpole(e, X, mu, omega, n, both=True)
        err = max(err, abs(TL - d[n].sum()), abs(TR - d[:, n].sum()))
        print(f"  n={n}: T_L={TL:.12f}  dense={d[n].sum():.12f}   T_L - T_R = {TL - TR:.1e}")
    print(f"  max |CG - dense| = {err:.1e},  symmetric: {np.abs(A - A.T).max():.1e},"
          f"  min eigenvalue {np.linalg.eigvalsh(A).min():.4f}")


def c_finite(e, X, mu, omegas, tol=1e-12):
    D0 = c_delta(e, X, mu, 0.0, tol)
    out = []
    for om in omegas:
        D, it = c_delta(e, X, mu, om, tol, iters=True)
        out.append(((1 - D / D0) / om ** 2, it))
    return out


def c_delta(e, X, mu, omega, tol, iters=False):
    T1, i1 = tadpole(e, X, mu, omega, 1, tol=tol)
    T0, i0 = tadpole(e, X, mu, omega, 0, tol=tol)
    return (T1 - T0, max(i0, i1)) if iters else T1 - T0
