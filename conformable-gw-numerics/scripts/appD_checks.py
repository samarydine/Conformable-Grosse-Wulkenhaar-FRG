"""Appendix D: power counting on graphs, tadpole (Table 9), jumps (Table 10)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fractions import Fraction as Fr
import numpy as np
from cgw.report import Report
from cgw.spectrum import planar_ho, weyl_alpha

R = Report(__file__, "Appendix D")


def pairings(h):
    if not h: yield [], []; return
    a, r = h[0], h[1:]
    for p, e in pairings(r): yield p, [a] + e
    for i, b in enumerate(r):
        for p, e in pairings(r[:i] + r[i + 1:]): yield [(a, b)] + p, e


S = [Fr(x) for x in ("1/4", "1/2", "1", "4/3", "3/2", "5/3", "2")]; tot = 0; ok = True; div = {s: set() for s in S}
for n in (1, 2, 3):
    H = list(range(4 * n))
    for P, ext in pairings(H):
        if not P or not ext: continue
        par = list(range(n))
        def f(x):
            while par[x] != x: x = par[x]
            return x
        for a, b in P: par[f(a // 4)] = f(b // 4)
        if len({f(v) for v in range(n)}) > 1: continue
        inv = {h: h for h in ext}
        for a, b in P: inv[a], inv[b] = b, a
        seen, F, B = set(), 0, 0
        for h in H:
            if h in seen: continue
            F += 1; br = False; x = h
            while x not in seen: seen.add(x); br |= x in ext; y = inv[x]; x = (y // 4) * 4 + (y + 1) % 4
            B += br
        N, L = len(ext), len(P); g2 = 2 - (n - L + F); b = g2 + B - 1; tot += 1; ok &= g2 >= 0 and g2 % 2 == 0 and N + 2 * b <= 2 * n + 2
        for s in S:
            sd = s * (F - B) - L; ok &= sd == s * (1 - b) + (s - 2) * n - (s - 1) * Fr(N, 2) and sd <= 2 - Fr(N, 2) - s * b
            if sd >= 0: div[s].add((n, N, b)); ok &= b == 0 and (N == 2 and n * (2 - s) <= 1 or s == 2 and N == 4)
R.true("Lemma D.6 and (D.7) on all contractions", ok, ""); R.true("number of contractions", tot == 110302, f"{tot}   article 110302")
T9 = {(1., 2): (("51.018", "-13.293", "4.6062"), ("237.56", "-23.664", "4.9577"), ("1000.0", "-34.569", "5.0499"), ("4066.5", "-45.613", "5.0732"), ("16349", "-56.691", "5.0791")),
      (.5, 4): (("3886.0", "-227.79", "15.842"), ("18163", "-373.95", "16.724"), ("76575", "-524.69", "16.952"), ("311542", "-676.61", "17.009"), ("1252720", "-828.81", "17.024"))}
from numpy.polynomial.legendre import leggauss
for (a, d), rows in T9.items():
    E = planar_ho(a, 60, 700)[0]; n = np.arange(60, 400000); aa = 2 * np.pi * weyl_alpha(a) / 2 ** a; E = np.concatenate([E, .5 * (2 * np.pi * (n + .5) / aa) ** (1 / a)]); X = 4 * (E[1] - E[0]); x0, w0 = leggauss(20)
    for L, r in zip((16, 64, 256, 1024, 4096), rows):
        ed = np.linspace(-np.log(L), np.log(80), 41); v = np.zeros(3)
        for u, z in zip(ed[:-1], ed[1:]):
            t = np.exp((u + z) / 2 + (z - u) / 2 * x0); W = w0 * (z - u) / 2 * t * np.exp(-t) * np.array([np.exp(-q / 2 * E).sum() for q in t]) ** d; y = t * X / 2
            v += [W.sum(), (W * np.expm1(-y)).sum(), (W * (np.expm1(-y) + y)).sum()]
        for nm, q, p in zip(("T(0)", "T(x)-T(0)", "subtracted"), v, r): R.num(f"Table 9, D={2 * d}, cut-off {L}, {nm}", q, p)
for a, r in ((1., ("1.000", "1.000")), (.75, ("1.350", "1.380")), (2/3, ("1.473", "1.506")), (.5, ("1.643", "1.663")), (.4, ("1.680", "1.687")), (1/3, ("1.771", "1.771"))):
    for N, n0, p in ((60, 500 if a > .45 else 600, r[0]), (120, 700 if a > .45 else 600, r[1])):
        E, X, Y = planar_ho(a, N, n0); m = N // 3
        R.num(f"Table 10, alpha={a:.3f}, {N} levels", max(np.abs(np.outer(X[:, i], X[j]) - np.outer(Y[:, i], Y[j])).sum() / (E[i] + E[j]) for i in range(m) for j in range(m)), p)
if "quick" not in sys.argv:
    top = 0
    for a in (2/3, .5):
        N = 54; E, X, Y = planar_ho(a, N); lo = np.flatnonzero(E < E[-1] / 2)
        for w in (.3, .7):
            K = -w / 2 * (np.einsum("ca,bd->cdab", X, X) - np.einsum("ca,bd->cdab", Y, Y)).reshape(N * N, -1); K[np.arange(N * N), np.arange(N * N)] += .5 * (E[:, None] + E).ravel(); l, V = np.linalg.eigh(K)
            for t in (1., .5, .25, .125, .0625, .03125): top = max(top, np.abs((V * np.exp(-t * l)) @ V.T).sum(0).reshape(N, N)[np.ix_(lo, lo)].max())
    R.true("sum over the jumps of |exp(-tK)| at most 1.00", top < 1.005, f"{top:.4f}")
R.done()
