"""Reduced flow below the critical line (Section 6) and beta-functions on it (Section 7).

dG/dsigma = G - w^2 G^2, dw/dsigma = (1 - alpha w^2) w G/(2 alpha), sigma = (2-s) log(mu0/mu), D = 2."""
import numpy as np
np.seterr(divide="ignore", invalid="ignore")
from scipy.integrate import solve_ivp


def muc(alpha, w0, G0=0.01, cfun=None, tmax=400.):
    def rhs(t, y):
        G, w = y
        c = alpha if cfun is None else cfun(t)
        return [G - (c / alpha) * w ** 2 * G ** 2, (1 - c * w ** 2) * w * G / (2 * alpha)]
    ev = lambda t, y: y[1] - 1.0
    ev.terminal, ev.direction = True, 1
    sol = solve_ivp(rhs, (0, tmax), [G0, w0], events=ev, rtol=1e-11, atol=1e-13, method="DOP853")
    tc, Gc = sol.t_events[0][0], sol.y_events[0][0][0]
    return np.exp(-tc / (2 - alpha)), Gc


def closed_form_half(w0, G0=0.01):
    """alpha = 1/2: first integral C = (G - a)/(1 - a w^2) - a log(w^2/(1 - a w^2)) (Prop. 6.2)."""
    a = 0.5
    C = (G0 - a) / (1 - a * w0 ** 2) - a * np.log(w0 ** 2 / (1 - a * w0 ** 2))
    return a + (1 - a) * (C + a * np.log(1 / (1 - a)))


CMOD = {0.5: (0.0161, 0.021, 2.46e-2, 0.42 * 0.224), 0.25: (3.28e-3, 0.0074, 8.26e-3, 0.)}


def c_of(a, mu):
    m = CMOD[a]
    return a + (m[0] - m[1]) * mu ** (-2 * a) + m[2] * mu ** (-a) - m[3] / mu


def bO(al, x):
    return (1 - x ** 2) * ((1 + x ** 2) ** 2 - al * (1 - x ** 2) ** 2) / (x * (1 + x ** 2) ** 3)


def bL(al, x):
    return 4 * (1 - x ** 2) * (1 + al + (1 - al) * x ** 2) / (1 + x ** 2) ** 3
