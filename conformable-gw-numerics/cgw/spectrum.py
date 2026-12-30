"""Planar spectrum of the conformable oscillator and Weyl constants (Sections 2.1-2.3).

H_alpha = (1/2)(X1^2 + X2^2), X1 = sgn(q)|alpha q|^(1/alpha), X2 = sgn(p)|alpha p|^(1/alpha), theta = 1.
Two independent discretisations:
  planar     periodic grid, X2 through the unitary discrete Fourier transform (used for the tables);
  planar_ho  truncated harmonic-oscillator basis (used as a cross-check).
"""
import numpy as np
from math import gamma, pi


def odd_pow(alpha, x):
    return np.sign(x) * np.abs(alpha * x) ** (1.0 / alpha)


def planar(alpha, nlev, L, ng, coords=True):
    """Lowest nlev levels e_n and the matrices (X1, X2) in the eigenbasis (real symmetric)."""
    dq = 2.0 * L / ng
    q = -L + dq * np.arange(ng)
    p = 2 * pi * np.fft.fftfreq(ng, d=dq)
    F = np.fft.fft(np.eye(ng), axis=0) / np.sqrt(ng)          # unitary DFT
    X1g = odd_pow(alpha, q)                                     # diagonal
    X2g = (F.conj().T * odd_pow(alpha, p)) @ F                  # F^+ diag F
    # X2 is anti-symmetric imaginary + real part; H is real symmetric
    T = (F.conj().T * odd_pow(alpha, p) ** 2) @ F
    H = 0.5 * (np.diag(X1g ** 2) + T.real)
    H = 0.5 * (H + H.T)
    if not coords:
        return np.linalg.eigvalsh(H)[:nlev], None
    e, U = np.linalg.eigh(H)
    e, U = e[:nlev], U[:, :nlev]
    X1 = U.T @ (X1g[:, None] * U)
    X2 = U.conj().T @ X2g @ U
    return e, (X1, X2)


def levels(alpha, nlev, L, ng):
    return planar(alpha, nlev, L, ng, coords=False)[0]


def weyl_alpha(a):
    """Weyl constant: N(e) ~ weyl_alpha e^alpha (Proposition 2.1 of the article)."""
    return 2 ** a * (4 * gamma(1 + a / 2) ** 2 / (a ** 2 * gamma(1 + a))) / (2 * pi)


def weyl_D(a, dim):
    return (weyl_alpha(a) * gamma(1 + a)) ** (dim / 2) / gamma(1 + dim * a / 2)


def planar_ho(alpha, nlev, n0=500):
    """Levels and (X1, Y) with X2 = iY, in a basis of n0 oscillator states; functions of q by diagonalisation."""
    o = np.sqrt(np.arange(1, n0) / 2)
    w, V = np.linalg.eigh(np.diag(o, 1) + np.diag(o, -1))
    X = (V * odd_pow(alpha, w)) @ V.T
    pot = (V * odd_pow(alpha, w) ** 2) @ V.T
    ph = 1j ** (np.arange(n0) % 4)                      # Fourier transform in this basis
    P2 = (ph[:, None] * pot * ph.conj()[None]).real
    Xp = ph[:, None] * X * ph.conj()[None]
    m = n0 * 3 // 5                                     # drop the states spoiled by the truncation
    E, U = np.linalg.eigh(0.5 * (pot + P2)[:m, :m])
    U = U[:, :nlev]
    return E[:nlev], U.T @ X[:m, :m] @ U, (U.T @ Xp[:m, :m] @ U).imag
