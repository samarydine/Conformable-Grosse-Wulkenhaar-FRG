"""Coefficient c of omega^2 in a(omega) (Section 5.2, Appendix E)."""
import numpy as np
from math import gamma
from scipy.integrate import quad
from cgw.spectrum import planar, weyl_alpha, weyl_D


def c_exact(ev, Xs, mu, n0, n1):
    Dm = np.add.outer(ev, ev) / 2 + mu
    M = 1.0 / Dm

    def T2(n):
        w = 1.0 / Dm[n] ** 2
        tot = 0.0
        for Xm in Xs:
            for Xn in Xs:
                A = Xm[n, :] * Xn[:, n]
                B = Xm * Xn.T
                A2 = Xm[:, n] * Xn[n, :]
                tot = tot + 0.25 * (A @ (M @ (B @ w)) + A2 @ (M.T @ (B.T @ w)))
        return np.real(tot)

    T0 = lambda n: 2 * M[n].sum()
    return -(T2(n1) - T2(n0)) / (T0(n1) - T0(n0))


def weyl_tail(kap, s, Ec, mu, k):
    """int_Ec^oo kap s E^(s-1) (E/2+mu)^(-k) dE, in the variable E/Ec and with a purely relative tolerance
    (the integral can be as small as 1e-8, below the default absolute tolerance of scipy)."""
    f = lambda v: v ** (s - 1) * (v / 2 + mu / Ec) ** (-k)
    if k <= s:
        return np.inf
    return kap * s * Ec ** (s - k) * quad(lambda t: f(1 / t) / t ** 2, 0, 1, epsabs=0, epsrel=1e-11, limit=400)[0]


def c_corrected(ev, Xs, mu, n0, n1, dim, kap, s, Ec):
    u = 1.0 / (ev / 2 + mu)
    Z2, Z3 = (u ** 2).sum(), (u ** 3).sum()
    disp = 0.5 * (np.abs(Xs[0]) ** 2 * np.add.outer(u, u) * np.subtract.outer(u, u) ** 2).sum()
    leadT = (2 / dim) * (2 - 2 * mu * Z3 / Z2) - disp / Z2
    Z2 += weyl_tail(kap, s, Ec, mu, 2)
    Z3 += weyl_tail(kap, s, Ec, mu, 3)
    leadC = (2 / dim) * (2 - 2 * mu * Z3 / Z2) - disp / Z2
    c = c_exact(ev, Xs, mu, n0, n1)
    return dict(c=c, cCorr=c - leadT + leadC, leadCorr=leadC, rest=c - leadT)


def gamma_alpha(alpha, e, X):
    X1, X2 = X
    K = np.real(np.diag(1j * (X1 @ X2 - X2 @ X1)))
    return (K[0] - K[1]) / (12 * (e[1] - e[0]) * weyl_alpha(alpha) * 2 ** alpha
                            * gamma(1 + alpha) * gamma(2 - alpha))


def weyl_check(alpha, e):
    n = len(e)
    ks = [n // 4, n // 2, n]
    return [(k - 0.5) / (weyl_alpha(alpha) * e[k - 1] ** alpha) for k in ks]


def product_basis(e, X, nD):
    x1, x2 = X
    np_ = len(e)
    pairs = sorted((e[i] + e[j], i, j) for i in range(np_) for j in range(np_))[:nD]
    E = np.array([p[0] for p in pairs])
    I1 = np.array([p[1] for p in pairs]); J1 = np.array([p[2] for p in pairs])
    dI = (J1[:, None] == J1[None, :]).astype(float)
    dJ = (I1[:, None] == I1[None, :]).astype(float)
    sub = lambda x, idx: x[np.ix_(idx, idx)]
    Xs = [sub(x1, I1) * dI, sub(x2, I1) * dI, sub(x1, J1) * dJ, sub(x2, J1) * dJ]
    n1 = [k for k, p in enumerate(pairs) if (p[1], p[2]) == (1, 0)][0]
    return E, Xs, 0, n1
