"""Table 11 and Remark 10.14: T3 flow on the critical line."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.optimize import fsolve
from cgw.report import Report
from cgw.t3 import flow

R = Report(__file__, "T3 flow, s = 2")
st = {"v": np.array([0.03, .001, -.0001])}


def at_mu(m, h=1e-3):
    v, _, ok, _ = fsolve(lambda v: flow(m, v[1], v[2], v[0], h=h)[:3], st["v"], xtol=1e-11, full_output=True); st["v"] = v; return v


def expo(m, v, h=1e-3):
    x = np.array([m, v[1], v[2], v[0]]); J = np.zeros((4, 4)); d = 1e-5; f = lambda x: np.append(flow(x[0], x[1], x[2], x[3], h=h)[:3], 0)
    for j in range(4): a, b = x.copy(), x.copy(); a[j] += d; b[j] -= d; J[:, j] = (f(a) - f(b)) / (2 * d)
    return np.sort(-np.linalg.eigvals(J).real)[::-1]


ms = -np.linspace(.01, .70, 70); br = np.array([[m, *at_mu(m), flow(m, *st["v"][1:], st["v"][0], h=1e-3)[3]] for m in ms])
T8 = {.1: ("-0.0348", "0.0040", "-0.0003", "-0.0349", "0.1000", "0.963", "-1.000", "-1.114"), .3: ("-0.1166", "0.0109", "-0.0029", "-0.1192", "0.2996", "0.853", "-0.998", "-1.458"), .6: ("-0.3697", "0.0141", "-0.0213", "-0.4497", "0.5811", "0.189", "-0.986", "-3.484")}
for gh, r in T8.items():
    k = np.argmin(abs(br[:40, 1] - gh)); x = fsolve(lambda v: flow(*v, gh, h=1e-3)[:3], br[k, [0, 2, 3]], xtol=1e-11); e = flow(*x, gh, h=1e-3)[3]; th = expo(x[0], [gh, x[1], x[2]])
    for n, v, p in zip(("mu", "c", "nu", "eta", "g", "theta_mu", "theta_3", "theta_4"), (*x, e, gh * (1 - 4 * x[0] * x[2]), th[0], th[2], th[3]), r): R.num(f"Table 11, ghat={gh}, {n}", v, p)
    R.true("   marginal exponent", abs(th[1]) < 1e-6, f"{th[1]:.0e}")
for h in (1e-3, 2e-3, 4e-3):
    st["v"] = br[40, 1:4]; g_ = np.linspace(-.4135, -.4070, 14); p = np.polyfit(g_ + .41, [at_mu(m, h)[0] for m in g_], 3); rt = np.roots(np.polyder(p)); m = rt[np.argmin(abs(rt))].real - .41; v = at_mu(m, h)
    R.num(f"fold, step {h}: ghat_max", v[0], "0.605584", tol=1.1e-6); 
    if h == 1e-3:
        e = flow(m, v[1], v[2], v[0], h=h)[3]; th = expo(m, v)
        for n, x, r in (("mu*", m, "-0.41035"), ("eta*", e, "-0.5232"), ("c", v[1], "0.0126"), ("nu", v[2], "-0.0254"), ("g*", v[0] * (1 - 4 * m * v[2]), "0.5804")): R.num(f"fold: {n}", x, r, tol=3e-5 if n == "mu*" else None)
        R.true("fold: mass exponent vanishes", min(abs(th[:2])) < 2e-3 and abs(th[0]) < 2e-3, str(th.round(4))); R.num("fold: theta_3", th[2], "-0.989"); R.num("fold: theta_4", th[3], "-4.052")
k = np.argmax(br[:, 4] < -1); R.num("mu* below which eta* < -1", np.interp(1, -br[k - 1:k + 1, 4], br[k - 1:k + 1, 0]), "-0.59")
R.done()
