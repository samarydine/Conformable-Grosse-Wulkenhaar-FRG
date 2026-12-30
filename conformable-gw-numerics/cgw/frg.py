"""Functional renormalisation group, planar sector, Litim regulator (Section 10)."""
import numpy as np
import mpmath as mp
from scipy.integrate import solve_ivp

mp.mp.dps = 40


def etaW(m, g, s):
    return -s * g / (6 * (1 + m) ** 2 - g)


def bm(m, g, e, s):
    return -(1 - e) * m - (g / 3) * (1 - e / (1 + s)) / (1 + m) ** 2


def bg(m, g, e, s):
    return g * (s - 2 + 2 * e + (2 * g / 3) * (1 - e / (1 + s)) / (1 + m) ** 3)


def Is(m, s):
    """int_1^oo x^(s-1)/(x+m)^2 dx, with w = x^(s-2): a smooth integrand on (0,1) for every s < 2."""
    return mp.quad(lambda w: 1 / (1 + m * w ** (1 / (2 - s))) ** 2, [0, 1]) / (2 - s)


def logz(m, g, s):
    a = 1 - g / (6 * (1 + m) ** 2)
    return mp.log(a / (a - g * s * Is(m, s) / 6))


def ward_coeffs(m, g, s, h=mp.mpf(10) ** -12):
    """eta = grad log zeta . beta(eta) is linear in eta: returns (f0, f1 - f0)."""
    lm = (logz(m + h, g, s) - logz(m - h, g, s)) / (2 * h)
    lg = (logz(m, g + h, s) - logz(m, g - h, s)) / (2 * h)
    f0 = lm * bm(m, g, 0, s) + lg * bg(m, g, 0, s)
    f1 = lm * bm(m, g, 1, s) + lg * bg(m, g, 1, s) - 1
    return f0, f1 - f0


def etaA(m, g, s):
    f0, a = ward_coeffs(m, g, s)
    return -f0 / a


def x_ward(s):
    return mp.mpf(-(2 - s)) / (4 - s), 12 * (2 - s) / mp.mpf(4 - s) ** 3


def theta(B, x, h):
    J = mp.matrix(2, 2)
    for j in range(2):
        xp = list(x); xm = list(x); xp[j] += h; xm[j] -= h
        bp, bmn = B(*xp), B(*xm)
        for i in range(2):
            J[i, j] = (bp[i] - bmn[i]) / (2 * h)
    ev = mp.eig(J)[0]
    return sorted([-mp.re(v) for v in ev], reverse=True)


def naive_fp(s, guess):
    s = mp.mpf(s)
    BN = lambda m, g: [bm(m, g, etaW(m, g, s), s), bg(m, g, etaW(m, g, s), s)]
    m, g = mp.findroot(lambda m, g: BN(m, g), guess)
    return m, g, BN


def lpa(s, d=1e-3):
    """Analytic branch u = a1 x + a2 x^2 (x = r - r0) of u' = (u/2)/(-1/(1+u)^2 + (s-1) r/2)."""
    r0 = 2 / (s - 1)
    a1 = (2 - s) / 4
    # order x^2 of u' * 2 * (2u - 3u^2 + (s-1)x/2) - u = 0 (expansion of the denominator at r0)
    # 2[2 a2 x][2 a1 x + (s-1)x/2] + 2 a1 [2 a2 x^2 - 3 a1^2 x^2] - a2 x^2 = 0
    a2 = 6 * a1 ** 3 / (4 * (2 * a1 + (s - 1) / 2) + 4 * a1 - 1)
    rhs = lambda r, u: (u / 2) / (-1 / (1 + u) ** 2 + (s - 1) * r / 2)
    sol = solve_ivp(rhs, (r0 - d, 0), [-a1 * d + a2 * d ** 2], rtol=1e-12, atol=1e-14, method="DOP853")
    mu = sol.y[0, -1]
    return mu, -3 * mu * (1 + mu) ** 2


def poly_inv(P, K):
    """Coefficients 0..K of 1/P(r) for a power series P (P[0] != 0)."""
    Q = np.zeros(K + 1)
    Q[0] = 1 / P[0]
    for k in range(1, K + 1):
        Q[k] = -sum(P[j] * Q[k - j] for j in range(1, min(k, len(P) - 1) + 1)) / P[0]
    return Q


def lpa_betas(c, s, K):
    """beta_k, k = 1..K, for w(r) = sum_{j=1}^{K+1} c_j r^j (c[0] = c_1)."""
    wp = np.array([(j + 1) * c[j] for j in range(len(c))])       # w'(r) coefficients
    P = np.zeros(K + 1); P[0] = 1
    P[:min(len(wp), K + 1)] += 2 * wp[:K + 1]
    F = poly_inv(P, K)
    return np.array([-(s + (1 - s) * k) * c[k - 1] + F[k] for k in range(1, K + 1)])


def lpa_coeffs(mu, s, nmax):
    """Recursion of numerics.wl lpaCoeffs: c_1 = mu/2, c_{k+1} from beta_k = 0."""
    c = [mu / 2]
    for k in range(1, nmax):
        f = lambda x: lpa_betas(np.array(c + [x]), s, k)[k - 1]
        f0, f1 = f(0.), f(1.)
        c.append(-f0 / (f1 - f0))
    return np.array(c)
