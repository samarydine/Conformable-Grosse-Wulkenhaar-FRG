"""Weyl law (Section 2.1), Remark 2.2 and Table 2."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from math import gamma
import numpy as np
from cgw.report import Report
from cgw.spectrum import levels, planar, planar_ho, weyl_alpha, weyl_D

R = Report(__file__, "Weyl law and Table 2")
for k, ref in enumerate(("0.0436478", "0.2228603", "0.5825120")):
    R.num(f"level E_{k}, alpha=1/2 (AOS-I)", levels(0.5, 3, 26., 1400)[k], ref)
for a, name, refs in ((0.75, "3/4", ("0.0022", "0.0002", "0.0001")), (2 / 3, "2/3", ("0.0039", "0.0004", "0.0001"))):
    for L, ng in ((26., 1400), (34., 2000)):
        e = levels(a, 301, L, ng)
        for n, r in zip((10, 100, 300), refs):
            R.num(f"c_alpha E_n^alpha-(n+1/2), alpha={name}, n={n}, grid {ng}", weyl_alpha(a) * e[n] ** a - (n + .5), r)
for a, n, r in ((1 / 2, 3, "3.3"), (1 / 3, 7, "7.0"), (1 / 4, 12, "11.9"), (1 / 5, 18, "18.0")):
    e = planar_ho(a, 60, 560)[0]
    R.true(f"levels below 1, alpha={a:.3f}", np.count_nonzero(e < 1) == n, f"{np.count_nonzero(e < 1)}   article {n}")
    R.num(f"c_alpha, alpha={a:.3f}", weyl_alpha(a), r)
for D, a, c, C in ((2, 1/4, "11.85", "15.66"), (2, 1/3, "6.96", "10.60"), (2, 1/2, "3.34", "7.42"), (2, 3/4, "1.64", "9.17"),
                   (4, 1/4, "130.2", "289.3"), (4, 1/3, "42.8", "164.2"), (6, 1/4, "1349", "7560")):
    s = D * a / 2
    R.num(f"Table 2: c_D ({D},{a:.3f})", weyl_D(a, D), c)
    R.num(f"Table 2: C ({D},{a:.3f})", weyl_D(a, D) * 2 ** s * gamma(1 + s) * gamma(1 - s), C)
R.num("c_D (6,1/6)", weyl_D(1 / 6, 6), "1.49e4")
# Remark 3.4: T_0 at mu = 10, D = 2, exact levels + Weyl tail against Proposition 3.3, item 1
from scipy.integrate import quad
for a, ref, cfg in ((0.25, "-0.12", (300, 30., 800)), (0.5, "-0.05", (500, 45., 2800))):
    e = levels(a, *cfg); k = weyl_alpha(a); mu = 10.; Ec = (e[-1] ** a + .5 / k) ** (1 / a)   # half a level above the last one
    # propagator (E_0 + E_b)/2 + mu; item 1 is evaluated at mu_0 = mu + E_0/2
    m0 = mu + e[0] / 2
    T = (1 / (e / 2 + m0)).sum() + quad(lambda y: k / (y ** (1 / a) / 2 + m0), Ec ** a, np.inf, limit=300)[0]
    R.num(f"tadpole at mu=10 against item 1, in %, alpha={a}", 100 * (T / (k * 2 ** a * gamma(1 + a) * gamma(1 - a) * m0 ** (a - 1)) - 1), ref)
# cross-check of the two discretisations
for a in (0.75, 0.5, 1 / 3):
    e, X = planar(a, 40, 30., 1800 if a > .4 else 1400); eh, Xh, Yh = planar_ho(a, 40, 560)
    R.true(f"grid against oscillator basis, alpha={a:.3f}", np.abs(e / eh - 1).max() < 1e-5 and np.abs(np.abs(X[0]) - np.abs(Xh)).max() < 1e-4 * np.abs(Xh).max(),
           f"levels {np.abs(e / eh - 1).max():.1e}, |X1| {np.abs(np.abs(X[0]) - np.abs(Xh)).max():.1e}")
R.done()
