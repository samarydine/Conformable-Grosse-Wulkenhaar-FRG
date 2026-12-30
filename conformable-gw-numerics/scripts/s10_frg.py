"""Section 10: Tables 9 and 10, exponents, epsilon-expansion, exact spectrum."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mpmath as mp
import numpy as np
from scipy.optimize import brentq
from cgw.frg import Is, bg, bm, etaA, etaW, lpa, lpa_betas, lpa_coeffs, naive_fp, theta, ward_coeffs, x_ward
from cgw.report import Report
from cgw.spectrum import levels, weyl_alpha, weyl_D

R = Report(__file__, "Functional renormalisation group")
T6 = {"0.25": ("0.951", "-3.559", "-0.469", "0.402", "-0.078", "1.029", "-3.671"), "0.5": ("0.905", "-3.234", "-0.439", "0.433", "-0.149", "1.051", "-3.231"),
      "1": ("0.832", "-2.694", "-0.377", "0.491", "-0.267", "1.074", "-2.247"), "1.5": ("0.816", "-2.596", "-0.302", "0.517", "-0.322", "1.035", "-1.198"), "1.75": (None, None, "-0.243", "0.487", "-0.289", "0.968", "-0.629")}
for s_, r in T6.items():
    s = mp.mpf(s_); xA = x_ward(s); m, g, BN = naive_fp(s, [xA[0] - .05, xA[1] + .05]); th = theta(BN, [m, g], mp.mpf(10) ** -15)
    for n, v, p in zip(("mu*", "g*", "eta*", "theta1", "theta2"), (m, g, etaW(m, g, s), *th), r[2:]): R.num(f"Table 9, T1, s={s_}, {n}", v, p)
    if r[0]:
        BA = lambda m, g: (lambda e: [bm(m, g, e, s), bg(m, g, e, s)])(etaA(m, g, s)); th = theta(BA, list(xA), mp.mpf(10) ** -8)
        R.num(f"Table 9, Ward, s={s_}, theta1", th[0], r[0]); R.num(f"Table 9, Ward, s={s_}, theta2", th[1], r[1])
R.num("s_c", mp.findroot(lambda s: ward_coeffs(*x_ward(s), s)[1], 1.7), "1.71418")
def zden(s):
    m, g = x_ward(s); return 1 - g / (6 * (1 + m) ** 2) - g * s * Is(m, s) / 6
v = [zden(mp.mpf(k) / 40) for k in range(1, 80)]
R.true("1-eps1-eps2 decreases from 3/4 to 1/2 on 0<s<2", all(a > b for a, b in zip(v, v[1:])) and .5 < v[-1] < .54 and .745 < v[0] < .75, f"{float(v[0]):.4f} .. {float(v[-1]):.4f}")
m, g, e = mp.mpf("-.243"), mp.mpf(".487"), mp.mpf(1) / 4; tg = [mp.mpf(10) ** -k for k in (2, 3, 4)]
for t, r in zip(tg, ("1.887", "2.170", "2.273")):
    while e > t: e = max(e / 2, t); m, g, _ = naive_fp(2 - e, [m, g])
    R.num(f"g*/sqrt(2-s) at 2-s={float(t):.0e}", g / mp.sqrt(e), r)
s = mp.mpf(1); th = theta(lambda m, g: [bm(m, g, 0, s), bg(m, g, 0, s)], list(x_ward(s)), mp.mpf(10) ** -15)
R.num("Prop. 10.9 (ii): exponent", th[0], "0.823"); R.num("Prop. 10.9 (ii): exponent", th[1], "-1.823")
for s, r in ((1.1, ("-0.8823", "0.0367")), (1.25, ("-0.6873", "0.2017")), (1.5, ("-0.3883", "0.4359")), (1.6, ("-0.2873", "0.4378")), (1.75, ("-0.1581", "0.3362")), (1.9, ("-0.0551", "0.1476"))):
    x = brentq(lambda x: sum((k + 1) * x ** k / (k + 1 - s) for k in range(1, 4000)) - 1 / (s - 1), 1e-9, .99); mu = lpa(s)[0]
    R.num(f"Table 10, s={s}: mu* from (10.10)", -x, r[0]); R.num(f"Table 10, s={s}: g*", 3 * x * (1 - x) ** 2, r[1]); R.true("   integration of (10.9) agrees", abs(mu + x) < 5e-5, f"{mu + x:.1e}")
def trunc(s, K, br):
    mu = brentq(lambda mu: lpa_coeffs(mu, s, K + 1)[K], *br); c = lpa_coeffs(mu, s, K); h = 1e-7; J = np.zeros((K, K))
    for j in range(K):
        a, b = c.copy(), c.copy(); a[j] += h; b[j] -= h; J[:, j] = (lpa_betas(a, s, K) - lpa_betas(b, s, K)) / (2 * h)
    return mu, np.sort(-np.linalg.eigvals(J).real)[::-1]
mu, th = trunc(1.5, 10, (-.45, -.33)); R.num("truncation n_tr=10, s=3/2: mu*", mu, "-0.38836")
for v, r in zip(th, ("0.5000", "-0.4999", "-1.504")): R.num("   exponent", v, r)
mu, th = trunc(1.75, 6, (-.17, -.14))
for v, r in zip(th, ("0.75", "-0.25", "-1.25")): R.num("truncation n_tr=6, s=7/4: exponent", v, r)
for s in (.5, 1.):
    for K in (3, 5, 7):
        g_ = np.linspace(-.999, -1e-4, 6000); v = np.array([lpa_coeffs(x, s, K + 1)[K] for x in g_]); n = np.count_nonzero(v[1:] * v[:-1] < 0)
        R.true(f"s={s}: truncation n_tr={K} selects n_tr-1 points", n == K - 1, str(n))
# exponential regulator rho = b y/(e^y-1): Ward closure at the point of minimal sensitivity in b
from scipy.optimize import minimize_scalar
from cgw.regulator import Exponential
def ward_exp(b, s):
    q = Exponential(b, s); f0 = lambda m: m + (2 - s) / (2 * q.thresholds(m)[2]) * q.thresholds(m)[0]
    m = brentq(f0, -.95 * b, 0); return q.fixed_point(q.eta_ward, [(m, 3 * (2 - s) / (2 * q.thresholds(m)[2]))])
for s, r, lit in ((1., "0.843", .832), (.5, "0.917", .905), (.25, "0.958", .951)):
    o = minimize_scalar(lambda b: ward_exp(b, s)[3][0], bounds=(2, 5), method="bounded", options=dict(xatol=1e-3))
    R.num(f"exponential regulator, Ward, s={s}: theta1 at minimal sensitivity (b={o.x:.2f})", o.fun, r)
    R.true("   within 1.5 % of the Litim value", abs(o.fun / lit - 1) < .015, f"{o.fun / lit - 1:.2%}")
for b, r in ((1., "-1.03"), (4., "-0.17")):
    q = Exponential(b, 1.); R.num(f"exponential regulator, (10.12), s=1, b={b}: eta*", q.fixed_point(q.eta_projection, [(-.35 * b, g) for g in (.6, 1.2, 1.7)])[2], r)
# Remark 10.11: exact spectrum
e = levels(.5, 200, 30., 4000); Ls = np.geomspace(10, 1000, 4001)
for D in (2, 4):
    E = e if D == 2 else np.sort((e[:, None] + e).ravel()); E = E[E <= e[-1] + e[0]]; Ls_ = Ls[2 * Ls < E[-1]]; s = D / 4
    q = np.searchsorted(E, 2 * Ls_ - E[0], side="right") / (weyl_D(.5, D) * (2 * Ls_) ** s) - 1
    R.true(f"Remark 10.11, D={D}: threshold/Weyl within 3.4 % for Lambda>=10, 2 % for >=30", abs(q).max() < .034 and abs(q[Ls_ >= 30]).max() < .02, f"{abs(q).max():.2%} {abs(q[Ls_ >= 30]).max():.2%}")
    lam = (E + E[0]) / 2; av = [(1 / (weyl_D(.5, D) * (2 * lam[(lam > l) & (lam <= 10 * l)]) ** s)).sum() / (s * np.log(10)) - 1 for l in (10, 30, 100)]
    R.true("   boundary term averaged over a decade within 1 %", max(map(abs, av)) < .01, " ".join(f"{x:.2%}" for x in av))
R.done()
