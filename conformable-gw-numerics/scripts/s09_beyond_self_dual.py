"""Section 9: line as an average (Lemma 9.2), one face (Lemma 9.3), constructive bound (9.5)-(9.6), one-loop local part (Prop. 9.5),
imaginary part of the traces (9.27, Table 7), brackets in phase space (Lemmas 9.8 and 9.9).

Small matrices (12 planar levels, D = 2). The averages are Monte Carlo means with a fixed seed: agreement within 4 standard errors."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from cgw.report import Report
from cgw.spectrum import planar

R = Report(__file__, "Beyond one loop for every Omega > 0")
rng = np.random.default_rng(1); N, mu, I = 12, 1., np.eye(12)
for al in (.5, 1/3, .75):
    E, (X1, X2) = planar(al, N, 20., 500)
    J = .5 * (np.kron(X1, X1.T) + np.kron(X2, X2.T)); K0 = .5 * (np.kron(np.diag(E), I) + np.kron(I, np.diag(E)))
    for w in (.5, -.7):
        tag = f"alpha={al:.3f}, omega={w}"
        c, Kp, T, dt, M = np.sqrt(abs(w) / 2), K0 - abs(w) * J, .5, .0025, 1500
        W = np.broadcast_to(np.eye(N, dtype=complex), (M, N, N)).copy(); drift = -.5 * np.diag(E) - .5 * c * c * (X1 @ X1 + X2 @ X2)
        for _ in range(int(round(T / dt))):
            b = rng.normal(size=(M, 2)) * np.sqrt(dt); G = c * (b[:, 0, None, None] * X1 + b[:, 1, None, None] * X2) + drift * dt
            W = W + G @ W + .5 * G @ (G @ W) + G @ (G @ (G @ W)) / 6
        x = np.abs(np.einsum("mii->m", W)) ** 2; ex = np.exp(-T * np.linalg.eigvalsh(Kp)).sum(); er = x.std() / M ** .5
        R.true(f"E|Tr U|^2 = Tr exp(-T K_+), {tag}", abs(x.mean() - ex) < 4 * er, f"{x.mean():.3f} +- {er:.3f}, exact {ex:.3f}")
        R.true(f"   and at most the bound (9.7), {tag}", ex <= np.exp(-.5 * (1 - abs(w)) * T * E).sum() ** 2, "")
        G = np.linalg.inv(K0 - w * J + mu * np.eye(N * N)); G = .5 * (G + G.conj().T); S = np.sum(1 / (E + mu))
        l, V = np.linalg.eigh(G); B = 20000; H = rng.normal(size=(B, N, N)) + 1j * rng.normal(size=(B, N, N)); H = (H + np.conj(np.swapaxes(H, 1, 2))) / 2
        P = (H.reshape(B, -1) @ ((V * np.sqrt(l)) @ V.conj().T).T).reshape(B, N, N); P2 = P @ P
        v = np.real(np.einsum("mij,mji->m", P2, P2)); v -= v.mean(); g = .5 / v.std(); lz = np.log(np.mean(np.exp(-g * v)))
        R.true(f"variance bound (9.5), {tag}", v.var() <= 312 * S ** 4 / (1 - abs(w)) ** 4, f"{v.var():.3g} <= {312 * S ** 4 / (1 - abs(w)) ** 4:.3g}")
        R.true(f"0 <= log E exp(-gV) <= 2 g^2 Var V (9.6), {tag}", 0 <= lz <= 2 * g * g * v.var(), f"{lz:.4f} <= {2 * g * g * v.var():.4f}")
        u = 1 / (E / 2 + mu); Y = np.einsum("abcb->ac", G.reshape(N, N, N, N)) - u.sum() * I; A = np.sum(np.abs(X1) ** 2 * (u ** 2)[:, None] * u[None])
        up = np.linalg.eigvalsh(Y - 2 * w * w * A / (1 - abs(w)) * np.diag(E)).max(); lo = np.linalg.eigvalsh(Y + .5 * np.sum(u ** 2) * np.diag(E)).min()
        R.true(f"Proposition 9.5, {tag}", up <= 1e-12 and lo >= -1e-12, f"upper {up:.1e}, lower {lo:.1e}")
# Table 7: 10^3 T^(-2 alpha) E|Im Tr U_T|^2 / E|Tr U_T|^2 from (9.27), 42 levels, |omega| = 1/2
from cgw.spectrum import odd_pow
TT = (2, 1, .5, .25)
TAB = {1: (4.94, 5.14, 5.18, 4.75), .75: (3.56, 3.64, 3.68, 3.66), 2/3: (2.83, 2.90, 2.93, 2.94), .5: (1.38, 1.43, 1.45, 1.46), 1/3: (.40, .41, .42, .43)}


def ratio(al, n, w=.5):
    E, (X1, X2) = planar(al, n, 20., 500); k0 = np.diag(.5 * np.add.outer(E, E).ravel()); A, B = np.real(np.kron(X1, X1.T)), np.real(np.kron(X2, X2.T))
    lp, lm = np.linalg.eigvalsh(k0 - w / 2 * (A + B)), np.linalg.eigvalsh(k0 - w / 2 * (A - B))
    return np.array([1e3 * T ** (-2 * al) * .5 * (1 - np.exp(-T * lm).sum() / np.exp(-T * lp).sum()) for T in TT])


for al, ref in TAB.items():
    a, b = ratio(al, 42), ratio(al, 30)
    for T, x, y in zip(TT, a, ref):
        R.num(f"Table 7, alpha={al:.3f}, T={T}", x, f"{y:.2f}")
    R.true(f"Table 7, alpha={al:.3f}, 30 against 42 levels, T >= 1/2", max(abs(b / a - 1)[:3]) < .02, f"{max(abs(b / a - 1)[:3]):.1e}")

# Brackets (9.12) in the truncated oscillator basis, |omega| = 1/2: integral over one coherent-state variable
from math import lgamma


def brackets(al, n, w=.5, n0=500, ts=(.3, .1, .03, .01)):
    o = np.sqrt(np.arange(1, n0) / 2); x, V = np.linalg.eigh(np.diag(o, 1) + np.diag(o, -1)); ph = 1j ** (np.arange(n0) % 4)
    X = (V * odd_pow(al, x)) @ V.T; P = (V * odd_pow(al, x) ** 2) @ V.T; Y = (ph[:, None] * X * ph.conj()[None])[:n, :n]; X = X[:n, :n]
    H = .5 * (P + (ph[:, None] * P * ph.conj()[None]).real)[:n, :n]; E1 = np.eye(n)
    l, V = np.linalg.eigh(.5 * (np.kron(H, E1) + np.kron(E1, H.T)) - w / 2 * np.real(np.kron(X, X.T) + np.kron(Y, Y.T)))
    lf = np.array([lgamma(k + 1) for k in range(n)])
    coh = lambda z: np.exp(-abs(z) ** 2 / 4)[:, None] * (z[:, None] / 2 ** .5) ** np.arange(n) / np.exp(lf / 2)
    s = np.arange(-6, 6.01, .5); q, p = np.meshgrid(s, s); z0 = np.array([0, 1, 2, 3, 2 + 2j, 3j, 1 + 3j], complex); C, A = coh((q + 1j * p).ravel()), coh(z0)
    sq = lambda M: np.einsum("zi,zj->zij", M, M.conj()).reshape(len(M), -1) @ V
    PC, PA, (h, Q), ov, e, cell = sq(C), sq(A), np.linalg.eigh(H), C.conj() @ A.T, 1 + .5 * (odd_pow(al, z0.real) ** 2 + odd_pow(al, z0.imag) ** 2), .25 / (2 * np.pi)
    out = []
    for t in ts:
        a = np.real((PC.conj() * np.exp(-t * l)) @ PA.T); b = a - 2 * np.real((C.conj() @ ((Q * np.exp(-t * h / 2)) @ Q.T) @ A.T) * ov.conj()) + abs(ov) ** 2
        u, v = (np.sqrt(np.clip(y, 0, None)).sum(0) * cell for y in (a, b)); out.append((u.max(), u.max(), (v / np.sqrt(t * e)).max()))
    out = np.array(out); return out[:, 0].min(), out[:, 1].max(), out[:, 2].max()


for al in (1, 2/3, .5):
    a, b, c = brackets(al, 42)
    R.true(f"brackets, alpha={al:.3f}: 1.98 <= integral of [U_t] <= 2.01", a >= 1.98 and b <= 2.0101, f"{a:.3f} .. {b:.3f}")
    R.true(f"brackets, alpha={al:.3f}: integral of [U_t - 1] <= 1.45 (t e)^(1/2)", c <= 1.45, f"{c:.3f}")
R.done()
