"""Tables 5 and 12: coefficient c of omega^2, exact at order omega^2."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cgw.coefficient import c_corrected, gamma_alpha, product_basis
from cgw.report import Report
from cgw.spectrum import planar, planar_ho, weyl_alpha, weyl_D

R = Report(__file__, "Tables 5 and 12")
CFG = {1/4: [(250, 26., 500), (250, 30., 700), (300, 30., 800)], 1/3: [(250, 30., 1400), (350, 40., 2000)],
       1/2: [(250, 30., 1400), (350, 40., 2000), (500, 45., 2800)], 3/4: [(500, 45., 2800), (700, 55., 3600)]}
REF = {3/4: ("0.6830", "0.7322", "0.7455", "1.92e-2"), 1/2: ("0.4887", "0.5000", "0.5015", "2.46e-2"),
       1/3: ("0.3381", "0.3380", "0.3367", "1.58e-2"), 1/4: ("0.2532", "0.2529", "0.2523", "8.26e-3")}
for a, cfgs in CFG.items():
    res = []
    for j, (n, L, ng) in enumerate(cfgs):
        e, X = planar(a, n, L, ng); Ec = e[-1] + .5 * (e[-1] - e[-2])
        if j == 0: R.num(f"gamma_alpha, alpha={a:.3f}", gamma_alpha(a, e, X), REF[a][3])
        res.append([c_corrected(e, X, mu, 0, 1, 2, weyl_alpha(a), a, Ec) for mu in (4., 16., 64.)])
    for m, mu in enumerate((4, 16, 64)):
        v = [r[m]["cCorr"] for r in res]
        R.num(f"Table 5, D=2, alpha={a:.3f}, mu={mu}", np.mean(v), REF[a][m], tol=2e-4)  # uncertainty stated in the caption
        R.true("   spread over the grids <= 4e-4", np.ptp(v) <= 4e-4, f"{np.ptp(v):.1e}")
    g = gamma_alpha(a, *planar(a, 40, cfgs[0][1], cfgs[0][2])) * 64 ** -a
    rest = res[-1][2]["rest"]
    if a == 1/4: R.num("status of Prop. 6.8: c-lead at mu=64, alpha=1/4", rest, "0.00287"); R.num("   gamma mu^-alpha", g, "0.00292")
    if a == 1/3: R.num("status of Prop. 6.8: c-lead at mu=64, alpha=1/3", rest, "0.00375"); R.num("   gamma mu^-alpha", g, "0.00396")
    if a == 1/2:
        R.num("status of Prop. 6.8: c-lead at mu=64, alpha=1/2", rest, "0.00161")
        R.num("   gamma mu^-alpha - 0.42 E1/mu", g - .42 * planar(a, 40, 30., 1400)[0][1] / 64, "0.00161")
    if a == 3/4:
        for (n, L, ng) in cfgs:
            e, X = planar(a, n, L, ng); Ec = e[-1] + .5 * (e[-1] - e[-2])
            for mu, r1, r2 in zip((4, 8, 16, 32, 64), ("0.74975", "0.74991", "0.74997", "0.74999", "0.75000"), ("-0.0668", "-0.0349", "-0.0178", "-0.0089", "-0.0044")):
                c = c_corrected(e, X, float(mu), 0, 1, 2, weyl_alpha(a), a, Ec)
                R.num(f"Appendix A, alpha=3/4, {n} levels, leading part, mu={mu}", c["leadCorr"], r1, tol=1.5e-5)
                R.num(f"Appendix A, alpha=3/4, {n} levels, c-lead, mu={mu}", c["rest"], r2, tol=1.5e-4)
# independent discretisation
for a in (3/4, 1/2, 1/3):
    e, X1, Y = planar_ho(a, 150, 700); X = (X1.astype(complex), 1j * Y)
    f, Z = planar(a, 150, 30. if a < .7 else 34., 1400)
    d = [c_corrected(u, v, 16., 0, 1, 2, weyl_alpha(a), a, u[-1])["c"] for u, v in ((e, X), (f, Z))]
    R.true(f"c from the oscillator basis = c from the grid, alpha={a:.3f}", abs(d[0] - d[1]) < 1e-5, f"{d[0]:.7f} {d[1]:.7f}")
# D = 4
D4 = {1/4: ((1000, 2000), ("0.2523", "0.2529", "0.2529")), 1/3: ((1000, 2000), ("0.3339", "0.3369", "0.3378")), 1/2: ((1000, 2000, 3000), None)}
T11 = {1000: ("0.4527", "0.4760", "0.4880", "0.4930", "0.4941"), 2000: ("0.4539", "0.4774", "0.4898", "0.4955", "0.4974"), 3000: ("0.4542", "0.4778", "0.4904", "0.4963", "0.4984")}
for a, (nDs, ref) in D4.items():
    e, X = planar(a, 160, *((40., 2000) if a > .3 else (30., 800)))
    for nD in nDs:
        E, Xs, n0, n1 = product_basis(e, X, nD)
        for i, mu in enumerate((1., 2., 4., 8., 16.) if a == .5 else (1., 2., 4.)):
            r = c_corrected(E, Xs, mu, n0, n1, 4, weyl_D(a, 4), 2 * a, E[-1])
            if a == .5:
                R.num(f"Table 12, N_D={nD}, mu={mu:.0f}", r["cCorr"], T11[nD][i])
                if nD == 3000:
                    R.num(f"Table 12, leading part, mu={mu:.0f}", r["leadCorr"], ("0.4968", "0.4983", "0.4992", "0.4996", "0.4999")[i])
                    R.num(f"Table 12, c-lead, mu={mu:.0f}", r["rest"], ("-0.0425", "-0.0206", "-0.0088", "-0.0034", "-0.0014")[i])
                    R.num(f"Table 12, uncorrected, mu={mu:.0f}", r["c"], ("0.451", "0.472", "0.479", "0.474", "0.456")[i])
            elif nD == nDs[-1]:
                R.num(f"Table 5, D=4, alpha={a:.3f}, mu={mu:.0f}", r["cCorr"], ref[i], tol=1e-3)
                R.info(f"printed digits: {r['cCorr']:.4f}")
# Prop. 6.8: semiclassical c_12 = i/(6 mu^2) against the exact trace
for a, cf in ((.5, (350, 30., 1400)), (.25, (300, 30., 800))):
    e, X = planar(a, *cf); h = 1 / (e / 2 + 64.); q = (np.einsum("nm,mn,n,m->", X[0], X[1], h ** 2, h) / 1j * 6 * 64 ** 2).real
    R.true(f"c_12 at mu=64 within 1 %, alpha={a}", abs(q - 1) < .01, f"ratio {q:.4f}")
R.done()
