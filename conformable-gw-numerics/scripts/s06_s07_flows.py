"""Table 5 and the flows of Sections 6 and 7; Remark 7.9."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scipy.integrate import quad, solve_ivp
from cgw.flows import bL, bO, c_of, muc
from cgw.report import Report
from cgw.spectrum import planar_ho

R = Report(__file__, "Flows below and on the critical line")
T5 = {.75: (("5.5e-3", "1.69"), ("9.8e-3", "1.00")), .5: (("2.2e-2", "1.58"), ("4.0e-2", "0.71")), .25: (("6.2e-2", "0.99"), ("1.1e-1", "0.36")), .1: (("1.3e-1", "0.44"), ("2.3e-1", "0.15"))}
for a, rows in T5.items():
    for w0, (r1, r2) in zip((.1, .5), rows):
        m, G = muc(a, w0); C = (.01 - a) / (1 - a * w0 ** 2) - a * np.log(w0 ** 2 / (1 - a * w0 ** 2))
        Gw = lambda w: a + (1 - a * w * w) * (C + a * np.log(w * w / (1 - a * w * w)))
        tc = quad(lambda w: 2 * a / ((1 - a * w * w) * w * Gw(w)), w0, 1, limit=300, epsabs=1e-12)[0]
        R.num(f"Table 5, alpha={a}, w0={w0}: mu_c/mu_0", m, r1); R.num(f"Table 5, alpha={a}, w0={w0}: G(mu_c)", G, r2)
        R.true("   integration = closed forms (6.3)-(6.4)", abs(np.exp(-tc / (2 - a)) / m - 1) < 1e-7 and abs(Gw(1.) - G) < 1e-7, f"{np.exp(-tc / (2 - a)) / m - 1:.0e} {Gw(1.) - G:.0e}")
for w0, r in ((.1, ("1.5771", "0.0217")), (.5, ("0.7065", "0.0403"))):
    m, G = muc(.5, w0); R.num(f"alpha=1/2, w0={w0}: G", G, r[0]); R.num(f"alpha=1/2, w0={w0}: mu_c/mu_0", m, r[1])
for a, r in ((.1, "0.13"), (.02, "0.31"), (.01, "0.42")): R.num(f"mu_c/mu_0, alpha={a}, w0=0.1", muc(a, .1, tmax=60.)[0], r)
rel, dG, rel3 = [], [], []
for a in (.5, .25):
    for w0 in (.1, .5):
        for mu0 in (1e2, 1e3, 1e4):
            x, y = muc(a, w0), muc(a, w0, cfun=lambda t: c_of(a, mu0 * np.exp(-t / (2 - a)))); q = abs(y[0] / x[0] - 1); rel.append(q); dG.append(abs(y[1] - x[1]))
            if mu0 >= 1e3: rel3.append(q)
R.true("replacing alpha by c(mu): mu_c changes by < 1.3 %, G by < 0.04, < 0.3 % for mu0 >= 1e3", max(rel) < .013 and max(dG) < .04 and max(rel3) < .003, f"{max(rel):.2%} {max(dG):.3f} {max(rel3):.2%}")
# stability at the fixed point (1,1), alpha = 1
f = lambda G, w: np.array([G - w * w * G * G, (1 - w * w) * w * G / 2]); h = 1e-6
J = np.array([(f(1 + h, 1) - f(1 - h, 1)) / (2 * h), (f(1, 1 + h) - f(1, 1 - h)) / (2 * h)]).T
R.true("stability matrix ((-1,-2),(0,-1))", np.allclose(J, [[-1, -2], [0, -1]], atol=1e-8), str(J.round(6).tolist()))
# critical line, (4,1)
for L, r in ((100, "-1.942"), (200, "-1.970"), (400, "-1.985"), (800, "-1.993"), (1600, "-1.996")):
    n1, n2 = np.meshgrid(np.arange(L), np.arange(L), indexing="ij"); u = np.where(n1 + n2 + 1 <= L, 1 / ((n1 + n2 + 1) / 2 + 1), 0.); k = np.arange(L - 1)
    R.num(f"A - z2 at (4,1), cut-off {L}", (((k + 1) / 2)[:, None] * (u[:-1] ** 2 * u[1:] + u[1:] ** 2 * u[:-1])).sum() - (u ** 2).sum(), r)
u0, l0 = .36, .3; v0 = 1 + 6 * u0 + u0 ** 2
R.num("tau_c at (8,1/2), closed form", (2 * u0 + v0 * (.25 * np.log(v0) - .5 * np.log(1 - u0))) / (4 * l0), "2.02778")
sol = solve_ivp(lambda t, y: [-2 * y[1] * max(y[0], 1e-300) ** .5 * bO(.5, max(y[0], 1e-300) ** .5), -y[1] ** 2 * bL(.5, max(y[0], 0) ** .5)], (0, 50), [u0, l0], events=type("E", (), {"terminal": True, "__call__": lambda s, t, y: y[0] - 1e-9})(), rtol=1e-12, atol=1e-15, method="DOP853")
R.num("tau_c at (8,1/2), integration", sol.t_events[0][0], "2.02777", tol=1.5e-5)
sol = solve_ivp(lambda t, y: [-y[1] * bO(1, y[0]), -y[1] ** 2 * bL(1, y[0])], (0, 20000), [.5, 1.], t_eval=[0, 100, 2000, 20000], rtol=1e-11, atol=1e-14, method="DOP853")
R.true("alpha=1: lambda/Omega^2 constant", np.ptp(sol.y[1] / sol.y[0] ** 2) < 1e-6, f"{np.ptp(sol.y[1] / sol.y[0] ** 2):.0e}")
R.true("alpha=1: 8 a' C tau Omega^2 -> 1", abs(32 * 20000 * sol.y[0][-1] ** 2 - 1) < 2e-3, f"{32 * 20000 * sol.y[0][-1] ** 2:.5f}")
# Remark 7.9: lowest eigenvalue of Delta/4 on the first N planar levels
from scipy.sparse.linalg import LinearOperator, lobpcg
for a, ref in ((.75, ("0.0478", "0.0305", "0.0193", "0.0138")), (.4, ("0.00770", "0.00762", "0.00758", "0.00757")), (1/3, ("0.001777", "0.001774", "0.001773", "0.001773"))):
    for N, r in zip((15, 30, 60, 100), ref):
        E, X, Y = planar_ho(a, N, 600 if a > .45 else 560); D = .5 * (E[:, None] + E); f = lambda v: (D * v.reshape(N, N) - .5 * (X @ v.reshape(N, N) @ X - Y @ v.reshape(N, N) @ Y)).ravel()
        if N <= 30: w = np.linalg.eigvalsh(np.array([f(v) for v in np.eye(N * N)]))[0]
        else:
            g = np.random.default_rng(0); d = np.stack([np.diag(np.exp(-E / E[-1] * (k + 1) * 3)).ravel() + 1e-3 * g.standard_normal(N * N) * np.exp(-D.ravel() / E[-1] * 8) for k in range(6)], 1)
            w = lobpcg(LinearOperator((N * N, N * N), matvec=f, dtype=float), d, M=LinearOperator((N * N, N * N), matvec=lambda v: v.ravel() / (D.ravel() + 1e-3), dtype=float), largest=False, tol=1e-9, maxiter=600)[0].min()
        R.num(f"Remark 7.9, alpha={a:.3f}, N={N}", w, r)
R.done()
