"""Section 6.2 and Appendix A: the semiclassical limit of Lemma 6.4, the heat trace (2.7) and the bound (6.9) on c_12.

r(T) = Tr(e^{-TH/4} X1 e^{-TH/4} X1) / Tr(e^{-TH/2} X1^2) must tend to 1 as T -> 0, for every alpha."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from math import gamma
import numpy as np
from cgw.report import Report
from cgw.spectrum import planar, weyl_alpha

R = Report(__file__, "Semiclassical limit")
CFG = {1.: (250, 28., 1000), .75: (400, 45., 2000), 2/3: (350, 36., 1600), .5: (250, 30., 1400), 1/3: (200, 30., 1400)}
PRINTED = {1.: ("0.980", "0.9988", "0.9998"), 2/3: ("0.971", "0.9953", "0.9991"), 1/3: ("0.967", "0.9863", "0.9938")}
for a, cfg in CFG.items():
    e, (X1, X2) = planar(a, *cfg); M = np.abs(X1) ** 2; prev = 0.
    for k, T in enumerate((.8, .2, .06)):
        w = np.exp(-T * e / 4); r = (w @ M @ w) / np.sum(np.exp(-T * e / 2) * e)
        R.true(f"r({T}) increases towards 1, alpha={a:.3f}", prev < r < 1, f"{r:.5f}")
        if a in PRINTED: R.num(f"r({T}), alpha={a:.3f}", r, PRINTED[a][k])
        prev = r
    heat = np.sum(np.exp(-.1 * e)) * .1 ** a / (weyl_alpha(a) * gamma(1 + a))
    R.true(f"heat trace (2.7) at tau=0.1 within 0.3 %, alpha={a:.3f}", abs(heat - 1) < 3e-3, f"{heat:.5f}")
    mu = 8.; u = 1 / (e / 2 + mu)
    c12 = abs(np.sum((u ** 2)[:, None] * X1 * u[None] * X2.T))
    D = .5 * np.sum(M * (u[:, None] + u[None]) * (u[:, None] - u[None]) ** 2); S = np.sum(M * (u ** 3)[:, None])
    R.true(f"|c_12| at mu=8 in [2.57e-3, 2.60e-3], alpha={a:.3f}", 2.565e-3 <= c12 <= 2.605e-3, f"{c12:.4e}")
    R.true(f"bound (6.9), between 2.8e-3 and 3.5e-3, alpha={a:.3f}", c12 <= .5 * np.sqrt(D * S) and 2.75e-3 <= .5 * np.sqrt(D * S) <= 3.55e-3, f"{.5 * np.sqrt(D * S):.4e}")
R.done()
