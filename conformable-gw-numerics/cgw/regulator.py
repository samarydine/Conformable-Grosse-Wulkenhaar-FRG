"""T1 flow for the regulator rho(y) = b y/(e^y - 1): dependence of Table 6 on the regulator (Section 8.2)."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import fsolve

_x, _w = np.polynomial.legendre.leggauss(60)
_ed = np.concatenate([[0], np.geomspace(1e-6, 600, 40)])
Y = np.concatenate([(p + q) / 2 + (q - p) / 2 * _x for p, q in zip(_ed[:-1], _ed[1:])])
WT = np.concatenate([(q - p) / 2 * _w for p, q in zip(_ed[:-1], _ed[1:])])


class Exponential:
    def __init__(self, b, s):
        self.s, self.w = s, WT * s * Y ** (s - 1)
        e, x = np.exp(-Y), -np.expm1(-Y)
        self.r, self.d = b * Y * e / x, b * e / x - b * Y * e / x ** 2
        self.d2 = -2 * b * e / x ** 2 + b * Y * e * (1 + e) / x ** 3
        # near y = 0 the closed forms cancel: rho = b(1 - y/2 + y^2/12 - ...)
        t = Y < 1e-3
        self.r[t], self.d[t], self.d2[t] = b * (1 - Y[t] / 2 + Y[t] ** 2 / 12), b * (-.5 + Y[t] / 6), b / 6

    def thresholds(self, m):
        P, a = Y + self.r + m, self.r - Y * self.d
        S = lambda f: float((self.w * f).sum())
        return S(a / P**2), S(self.r / P**2), S(a / P**3), S(self.r / P**3), P, a, S

    def beta(self, m, g, eta):
        A2, B2, A3, B3, *_ = self.thresholds(m)
        return np.array([-(1 - eta) * m - g / 3 * (A2 - eta * B2), g * (self.s - 2 + 2 * eta + 2 * g / 3 * (A3 - eta * B3))])

    def eta_projection(self, m, g):
        """(8.12): eta = (g/6) int dm d/dy (s_eta/P^2)."""
        *_, P, a, S = self.thresholds(m)
        A = S(-Y * self.d2 / P**2 - 2 * a * (1 + self.d) / P**3)
        B = S(self.d / P**2 - 2 * self.r * (1 + self.d) / P**3)
        return g / 6 * A / (1 + g / 6 * B)

    def log_zeta(self, m, g):
        """(W): zeta = (1 + g A/6)/(1 - g B/6), A = int dm rho'/P^2, B = int dm 1/P^2."""
        P = Y + self.r + m; s = self.s; Ym = 600.
        tail = s * Ym ** (s - 2) * quad(lambda t: t ** (1 - s) / (1 + m * t / Ym) ** 2, 0, 1, epsabs=0)[0]
        return np.log((1 + g * float((self.w * self.d / P**2).sum()) / 6) / (1 - g * (float((self.w / P**2).sum()) + tail) / 6))

    def eta_ward(self, m, g, h=1e-5):
        lm = (self.log_zeta(m + h, g) - self.log_zeta(m - h, g)) / (2 * h)
        lg = (self.log_zeta(m, g + h) - self.log_zeta(m, g - h)) / (2 * h)
        f = lambda e: np.dot((lm, lg), self.beta(m, g, e)) - e
        return -f(0.) / (f(1.) - f(0.))

    def fixed_point(self, eta, guesses):
        """First fixed point with g > 0; returns (m, g, eta, exponents)."""
        f = lambda v: self.beta(v[0], v[1], eta(v[0], v[1]))
        for x0 in guesses:
            v, _, ok, _ = fsolve(f, x0, full_output=True, xtol=1e-12)
            if ok == 1 and v[1] > 1e-3:
                h = 1e-4
                J = np.array([(f(v + d) - f(v - d)) / (2 * h) for d in np.eye(2) * h]).T
                return v[0], v[1], eta(*v), np.sort(-np.linalg.eigvals(J).real)[::-1]
        raise RuntimeError("no fixed point found")
