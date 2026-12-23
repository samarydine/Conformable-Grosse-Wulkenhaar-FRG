"""Figures 1-3 of the article, written to figures/."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from cgw.flows import bL, bO
from cgw.report import ROOT

OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
RED = (122 / 255, 28 / 255, 42 / 255)
plt.rcParams.update({"font.size": 11, "mathtext.fontset": "stix", "font.family": "STIXGeneral"})
CASES = ((1, "(4,1)"), (2 / 3, "(6,2/3)"), (1 / 2, "(8,1/2)"))


def save(fig, name): fig.tight_layout(); fig.savefig(os.path.join(OUT, name)); print("written", name)


# Figure 1: reduced flow, infrared orientation
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, a, lab in zip(axs, (1, .5, .25), ("1", "1/2", "1/4")):
    O, G = np.meshgrid(np.linspace(.03, 1, 40), np.linspace(0, 2.6, 40)); w = (1 - O**2) / (1 + O**2)
    ax.streamplot(O, G, -(1 - a * w**2) * w * G / (2 * a) / ((1 + w)**2 * O), G - w**2 * G**2, color="0.65", density=.8, linewidth=.6, arrowsize=.7)
    for w0 in (.1, .5):
        ev = lambda t, y: y[1] - 1; ev.terminal = True
        S = solve_ivp(lambda t, y: [y[0] - y[1]**2 * y[0]**2, (1 - a * y[1]**2) * y[1] * y[0] / (2 * a)], (0, 60), [.01, w0], events=ev, max_step=.02, rtol=1e-9)
        ax.plot(np.sqrt(np.clip((1 - S.y[1]) / (1 + S.y[1]), 0, None)), S.y[0], color=RED, lw=1.8)
        if a < 1: ax.plot([0], [S.y[0][-1]], "o", color=RED, ms=6, clip_on=False, zorder=5)
    x = np.linspace(0, .75, 200); ax.plot(x, ((1 + x**2) / (1 - x**2))**2, "k:", lw=1.2)
    if a == 1: ax.plot([0], [1], "k*", ms=13, clip_on=False, zorder=6)
    ax.set(xlim=(0, 1), ylim=(0, 2.6), xlabel=r"$\Omega$", ylabel="$G$", title=rf"$\alpha={lab}$")
save(fig, "flow.pdf")
# Figure 2: flow on the critical line, ultraviolet orientation
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (a, lab) in zip(axs, CASES):
    O, l = np.meshgrid(np.linspace(.04, 1, 40), np.linspace(.001, 2, 40))
    ax.streamplot(O, l, l * bO(a, O), l**2 * bL(a, O), color="0.65", density=.8, linewidth=.6, arrowsize=.7)
    for ic in ((.1, .2), (.3, .15), (.5, .3)):
        ev = lambda t, y: y[0] - .9999; ev.terminal = True
        S = solve_ivp(lambda t, y: [y[1] * bO(a, y[0]), y[1]**2 * bL(a, y[0])], (0, 400), ic, events=ev, max_step=.05, rtol=1e-9)
        ax.plot(*S.y, color=RED, lw=1.8); 
        if S.y[1][-1] < 2: ax.plot([1], [S.y[1][-1]], ">", color=RED, ms=7, clip_on=False, zorder=5)
    ax.set(xlim=(0, 1), ylim=(0, 2), xlabel=r"$\Omega$", ylabel=r"$a'\lambda_{\rm GW}$", title=rf"$(D,\alpha)={lab}$")
save(fig, "critical-flow.pdf")
# Figure 3: the beta-functions
fig, (p, r) = plt.subplots(1, 2, figsize=(10, 3.6)); x = np.linspace(.01, .999, 500); y = np.linspace(0, 1, 400)
for (a, lab), ls in zip(CASES, ("-", "--", ":")): p.semilogy(x, bO(a, x), ls, color=RED, label=rf"$(D,\alpha)={lab}$"); r.plot(y, bL(a, y), ls, color=RED)
p.set(xlim=(0, 1), ylim=(.03, 60), xlabel=r"$\Omega$", ylabel=r"$\beta_\Omega/(a'\lambda_{\rm GW})$"); p.legend(); r.set(xlim=(0, 1), xlabel=r"$\Omega$", ylabel=r"$\beta_{\lambda_{\rm GW}}/(a'\lambda_{\rm GW}^2)$")
save(fig, "critical.pdf")
