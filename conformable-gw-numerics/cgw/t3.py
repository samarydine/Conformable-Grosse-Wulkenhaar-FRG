"""T3 flow: level-dependent Z and Ward-closed vertex (W') (Section 10.7)."""
import warnings
import numpy as np
from scipy.integrate import quad

warnings.filterwarnings("ignore", "The iteration is not making good progress")


def What(a, b, c, m, cb, nb):
    return (1 + 4 * a * cb + 2 * b * cb + 2 * c * cb + 4 * a ** 2 * cb * nb + 8 * a * b * cb ** 2
            + 8 * a * c * cb ** 2 + 4 * b * c * cb * nb - 4 * m * nb)


def Ginv(a, c, m, cb, nb):
    return 1 + m + cb * (a ** 2 + c ** 2) + nb * a * c


def F(a, b, m, cb, nb, s, eta):
    def part(x, z):
        f = lambda y: (s * y ** (s - 1) * What(x, z, 2 * y, m, cb, nb) * (1 - eta * (1 - (x / 2 + y)))
                       / Ginv(x, 2 * y, m, cb, nb) ** 2)
        return quad(f, 0, 1 - x / 2, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return part(a, b) + part(b, a)


def flow(m, cb, nb, ghat, s=2.0, h=1e-4):
    def d(e):
        f00 = F(0, 0, m, cb, nb, s, e)
        fp0, fm0 = F(h, 0, m, cb, nb, s, e), F(-h, 0, m, cb, nb, s, e)
        return np.array([f00, (fp0 - fm0) / (2 * h), (fp0 - 2 * f00 + fm0) / h ** 2,
                         (F(h, h, m, cb, nb, s, e) - F(h, -h, m, cb, nb, s, e)
                          - F(-h, h, m, cb, nb, s, e) + F(-h, -h, m, cb, nb, s, e)) / (4 * h ** 2)])
    A = d(0.); B = d(1.) - A
    eta = (ghat / 3) * A[1] / (1 - (ghat / 3) * B[1])
    Fv = A + eta * B
    return np.array([-(1 - eta) * m - (ghat / 6) * Fv[0], (1 + eta) * cb - (ghat / 12) * Fv[2],
                     (1 + eta) * nb - (ghat / 6) * Fv[3], eta])
