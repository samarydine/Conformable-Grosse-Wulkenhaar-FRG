"""The Ward relation (eq:gw4) against the planar one-loop vertex (status of Proposition planar), D = 2.

The closed planar equation (eq:sd) is solved numerically (planar_equation.solve, dense version,
same h and cut-off N h = 20).  With Gamma = 1/G, (eq:gw4) defines
    Gamma4_abcd = lambda [Gamma_bc Gamma_da - Gamma_ab Gamma_cd] / ((E_a - E_c)(E_b - E_d)).
Its expansion Gamma4 = lambda (1 + lambda V2 + O(lambda^2)) is compared with the planar one-loop
vertex in the normalisation of (eq:sd) (S = 1/2 sum H|Phi|^2 + lambda/4 Tr Phi^4):
    V2_direct(a,b,c,d) = - h sum_p [ G0_ap G0_cp + G0_bp G0_dp ],   G0_ab = 1/(E_a + E_b),
the two planar bubbles on the corners (a,c) and (b,d).  V2 is extracted from the numerical
solution by the symmetric difference V2 = [f(eps) - f(-eps)]/(2 eps), f(lam) = Gamma4/lam,
whose error is O(eps^2).  The dense discretisation (sum over p != a in eq:sd) differs from the
direct sum at order h, so the comparison is made for h = 0.1, 0.05, 0.025: the difference must
decrease like h.  (a,b,c,d) = (1,0,0,1) is the coupling's external index (e_1,0)(0,e_1).
"""
import numpy as np
from cgw.planar_equation import solve


def gamma4(E, G, a, b, c, d, lam):
    Gam = 1 / G
    return lam * (Gam[b, c] * Gam[d, a] - Gam[a, b] * Gam[c, d]) / ((E[a] - E[c]) * (E[b] - E[d]))


def v2_direct(E, h, a, b, c, d):
    G0 = 1 / np.add.outer(E, E)
    return -h * (G0[a] @ G0[c] + G0[b] @ G0[d])


QUADS = [(1, 0, 0, 1), (2, 0, 0, 1), (3, 1, 0, 2), (5, 2, 1, 4)]


def compare(alpha, m2, h, eps=1e-3):
    N = int(round(20 / h))
    sols = {}
    for lam in (eps, -eps):
        E, G, err = solve(alpha, m2, lam=lam, h=h, N=N)
        sols[lam] = (E, G)
    E = sols[eps][0]
    rows = []
    for q in QUADS:
        f = [gamma4(sols[l][0], sols[l][1], *q, l) / l for l in (eps, -eps)]
        v2 = (f[0] - f[1]) / (2 * eps)
        vd = v2_direct(E, h, *q)
        rows.append((q, v2, vd, abs(v2 - vd) / abs(vd)))
    return rows
