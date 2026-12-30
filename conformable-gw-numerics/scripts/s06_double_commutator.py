"""Table 4, Section 6.3 and Remark 6.7 (alpha near 1/N)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cgw.coefficient import c_corrected
from cgw.report import Report
from cgw.spectrum import planar, weyl_alpha

R = Report(__file__, "Double commutator")


def dc(a, cfg, n0s):
    e, (X1, X2) = planar(a, *cfg); S = X2 @ X2; C = S @ X1 - X1 @ S; Q = X1 @ C - C @ X1; hi, lo = [], []
    for n in n0s:
        w = (1 + e[:n]) ** (a - 1); A = w[:, None] * Q[:n, :n] * w; v = np.linalg.eigvalsh(.5 * (A + A.conj().T)); hi.append(v[-1]); lo.append(v[0])
    return hi, min(lo), Q, e, (X1, X2)


for a, ref in ((1., ("2.000", "2.000", "2.000", "2.000", "2.000")), (.75, (None, None, "2.488", None, None)), (.5, ("2.841", "2.955", "2.979", "2.988", "2.992")),
               (1/3, ("2.984", "3.253", "3.301", "3.317", "3.323")), (.25, ("2.843", "3.378", "3.462", "3.485", "3.494"))):
    hi, lo, *_ = dc(a, (420, 30., 1800), (40, 80, 120, 160, 200))
    for n, h, r in zip((40, 80, 120, 160, 200), hi, ref):
        if r: R.num(f"Table 4, alpha={a:.3f}, n<{n}", h, r)
    R.true(f"smallest eigenvalue >= -0.0165, alpha={a:.3f}", lo > -.0165, f"{lo:.4f}")
# Section 6.3: Q = (3/16) p q^2 p - 3/32 at alpha = 1/2, in the first 30 levels
for ng, ref in ((1400, "4e-4"), (2400, "2.3e-4")):
    from cgw.spectrum import odd_pow
    L = 30.; dq = 2 * L / ng; q = -L + dq * np.arange(ng); p = 2 * np.pi * np.fft.fftfreq(ng, d=dq); F = np.fft.fft(np.eye(ng), axis=0) / np.sqrt(ng)
    Pm = (F.conj().T * p) @ F; X1 = np.diag(q * abs(q) / 4); S = (F.conj().T * (p ** 4 / 16)) @ F; H = .5 * (X1 @ X1 + S).real; e, U = np.linalg.eigh(.5 * (H + H.T)); U = U[:, :30]
    C = S @ X1 - X1 @ S; D = X1 @ C - C @ X1 - (3 / 16 * Pm @ np.diag(q ** 2) @ Pm - 3 / 32 * np.eye(ng))
    R.info(f"Section 6.3, {ng} points: max deviation {np.abs(U.T @ D @ U).max():.2e}   article {ref}")
    R.true(f"Section 6.3 formula on the grid, {ng} points", np.abs(U.T @ D @ U).max() < 1.3 * float(ref), "")
# Remark 6.7 and Appendix A, "Near alpha = 1/N"
E3, E5 = ("3.367", "3.347", "3.327", "3.307", "3.287"), ("3.671", "3.643", "3.616", "3.590", "3.566")
for N, ref, gdc, gc in ((3, E3, (420, 30., 1800), (250, 30., 1400)), (5, E5, (420, 30., 1000), (300, 28., 520))):
    for k, d in enumerate((-.02, -.01, 0., .01, .02)):
        a = 1 / N + d; R.num(f"constant of Table 4, alpha=1/{N}{d:+.2f}, n<240", dc(a, gdc, (240,))[0][0], ref[k])
        e, X = planar(a, *gc); Ec = e[-1] + .5 * (e[-1] - e[-2]); r = [c_corrected(e, X, mu, 0, 1, 2, weyl_alpha(a), a, Ec) for mu in (16., 64., 256.)]
        R.true("   A/z2-alpha at mu=16 in [-1.1e-3,-7e-4], at 256 in [-4e-4,-1e-4]", -1.15e-3 <= r[0]["leadCorr"] - a <= -6.5e-4 and -4.5e-4 <= r[2]["leadCorr"] - a <= -.5e-4, f"{r[0]['leadCorr'] - a:.1e} {r[2]['leadCorr'] - a:.1e}")
        c = [x["cCorr"] - a for x in r]
        if N == 3: R.true("   c-alpha in 0.0045-0.0047, 0.0033-0.0034, 0.0023", .00445 <= c[0] <= .00475 and .00325 <= c[1] <= .00345 and .00225 <= c[2] <= .00235, " ".join(f"{x:.5f}" for x in c))
        elif abs(d) == .02: R.num("   c-alpha at mu=64", c[1], "0.0000" if d < 0 else "0.0015", tol=2e-4)
R.done()
