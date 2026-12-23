"""Closed planar equation (4.2) and Ward relation (4.3), D = 2 (Section 4, Appendix E)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cgw.gw4 import compare
from cgw.planar_equation import R_ratio, solve
from cgw.report import Report

fine = "quick" not in sys.argv      # h = 0.025 takes about 4 min
R = Report(__file__, "Planar equation and Ward relation")
U = []
for alpha in (0.75, 0.5, 0.25):
    asym = 0
    for lam in (0.2, 1.0):
        for m2 in (0., .1, .5, 1., 2., 4.):
            E, G, err = solve(alpha, m2, lam=lam)
            U.append(R_ratio(E, G)); asym = max(asym, np.abs(G - G.T).max() / np.abs(G).max())
    R.true(f"symmetry of the solution, alpha={alpha}", asym < (1e-7 if alpha == .25 else 2e-13), f"{asym:.1e}")
R.true("range of Upsilon (article: 1 < Upsilon <= 1.12)", min(U) > 1 and max(U) < 1.125, f"{min(U):.5f} .. {max(U):.4f}")
for a, r in ((0.75, ("0.21", "0.11", "0.06")), (0.5, ("0.25", "0.13", "0.06")), (0.25, ("0.24", "0.12"))):
    w = {}
    for h, ref in zip((0.1, 0.05, 0.025), r if fine else r[:2]):
        w[h] = compare(a, 1.0, h)
        R.num(f"(4.3) against one-loop vertex, alpha={a}, h={h}", max(x[3] for x in w[h]), ref)
    if 0.025 in w:
        ext = max(abs((2 * y[1] - x[1]) / (2 * y[2] - x[2]) - 1) for x, y in zip(w[0.05], w[0.025]))
        R.num(f"Richardson, in %, alpha={a}", 100 * ext, {0.75: "1.9", 0.5: "1.2"}[a])
R.done()
