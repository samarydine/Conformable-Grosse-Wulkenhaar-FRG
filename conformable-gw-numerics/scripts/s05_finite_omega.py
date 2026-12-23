"""Table 3, second column: c at finite omega by conjugate gradient (about 10 min)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cgw.coefficient import c_corrected
from cgw.finite_omega import c_finite, make_ops, tadpole
from cgw.report import Report
from cgw.spectrum import planar, weyl_alpha

R = Report(__file__, "Table 3, finite omega")
e, X = planar(0.5, 24, 30., 1400); ap, Dm = make_ops(e, X, 4., .9)
G = np.linalg.inv(ap(np.eye(576).reshape(576, 24, 24)).reshape(576, 576)); d = np.diag(G).reshape(24, 24)
err = max(max(abs(t[2] - d[n].sum()), abs(t[3] - d[:, n].sum())) for n in (0, 1) for t in [tadpole(e, X, 4., .9, n, both=True)])
R.true("conjugate gradient against dense inversion (article 1e-15)", err < 1e-13, f"{err:.1e}")
for a, cfg, mus, lo, hi in ((1/4, (200, 28., 600), (16., 64.), "0.252", "0.253"), (1/3, (200, 30., 1400), (4., 16., 64.), "0.337", "0.340"),
                            (1/2, (200, 30., 1400), (4., 16., 64.), "0.490", "0.503"), (3/4, (200, 45., 2800), (4., 16., 64.), "0.687", "0.748")):
    e, X = planar(a, *cfg); Ec = e[-1] + .5 * (e[-1] - e[-2]); al, raw = [], []
    for mu in mus:
        r = c_corrected(e, X, mu, 0, 1, 2, weyl_alpha(a), a, Ec); cs = [c for c, _ in c_finite(e, X, mu, (.3, .6, .9))]
        raw += cs; cor = [c + r["cCorr"] - r["c"] for c in cs]; al += cor
        R.info(f"alpha={a:.3f} mu={mu:.0f}: " + " ".join(f"{c:.4f}" for c in cor) + f"   spread {np.ptp(cor):.4f}")
        if mu == 4 and a > .4: R.num(f"spread at mu=4, alpha={a}", np.ptp(cor), {.5: "0.012", .75: "0.044"}[a])
        if mu == 64: R.true("spread at mu=64 <= 3e-3", np.ptp(cor) <= 3.2e-3, f"{np.ptp(cor):.1e}")
        if mu == mus[0]:
            c0 = c_finite(e, X, mu, (.05,))[0][0]; R.true("omega -> 0 agrees with the exact order (article 2e-4)", abs(c0 - r["c"]) < 2.1e-4, f"{c0 - r['c']:.1e}")
    R.num(f"minimum of c, alpha={a:.3f}", min(al), lo); R.num(f"maximum of c, alpha={a:.3f}", max(al), hi)
    if a == .75: R.num("without the tail, min", min(raw), "0.649"); R.num("without the tail, max", max(raw), "0.727")
R.done()
