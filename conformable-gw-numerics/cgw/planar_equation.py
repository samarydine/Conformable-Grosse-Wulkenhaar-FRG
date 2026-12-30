"""Closed planar equation (eq:sd, Proposition planar), D = 2, dense version (Section 4, Appendix A):
E_n = ((n + 1/2) h)^(1/alpha) + m^2/2,  lambda sum_p -> lambda h sum_p,  h = 0.1, N = 200,
  H_ab G_ab = 1 - lambda h sum_{p != a} [ G_ab G_ap - (G_pb - G_ab)/(E_p - E_a) ].
For a fixed tadpole t_a = h sum_p G_ap each column G_{.b} solves a linear system; the tadpole
is iterated to a fixed point.  Checks: symmetry of G (the equation is not manifestly symmetric),
and Upsilon = lambda_eff/(lambda Z^2) = 1 - Gamma_00 d_x d_y Gamma_00 / Z^2 (eq:noren, Corollary nofp),
with Gamma = 1/G fitted near (E_0, E_0)."""
import numpy as np


def solve(alpha, m2, lam=0.2, h=0.1, N=200, tol=1e-13, maxit=400):
    E = ((np.arange(N) + 0.5) * h) ** (1 / alpha) + m2 / 2
    dE = E[None, :] - E[:, None]                       # dE[a, p] = E_p - E_a
    K = np.zeros((N, N)); off = ~np.eye(N, dtype=bool); K[off] = 1 / dE[off]
    one = np.ones(N)
    rowK = lam * h * K.sum(1)

    def tadpole(t):
        A0 = np.diag(E + lam * t + rowK) - lam * h * K
        G = np.empty((N, N))
        for c in range(0, N, 40):                      # blocks of 40 columns: bounded memory
            Eb = E[c:c + 40]
            M = np.repeat(A0[None], len(Eb), 0)
            M[:, range(N), range(N)] += Eb[:, None]
            G[:, c:c + 40] = np.linalg.solve(M, np.broadcast_to(one, (len(Eb), N))[..., None])[..., 0].T
        return h * G.sum(1), G

    # fixed point t = T(t), Anderson mixing (memory 6)
    t = np.zeros(N); Fs, Ts = [], []
    for it in range(maxit):
        tn, G = tadpole(t)
        f = tn - t; err = np.abs(f).max()
        if err < tol:
            break
        Fs.append(f); Ts.append(tn); Fs, Ts = Fs[-6:], Ts[-6:]
        if len(Fs) > 1:
            dF = np.array([Fs[i + 1] - Fs[i] for i in range(len(Fs) - 1)]).T
            dT = np.array([Ts[i + 1] - Ts[i] for i in range(len(Ts) - 1)]).T
            gam = np.linalg.lstsq(dF, f, rcond=None)[0]
            t = tn - dT @ gam
        else:
            t = tn
    return E, G, err


def R_ratio(E, G, k=4):
    """Fit Gamma(x,y) = m + Z(x+y) + nu xy + (symmetric cubic) on the k x k corner."""
    Gam = 1 / G; x = E[:k] - E[0]
    X, Y = [v.ravel() for v in np.meshgrid(x, x, indexing="ij")]
    A = np.stack([np.ones_like(X), X + Y, X * Y, X ** 2 + Y ** 2, X * Y * (X + Y), X ** 3 + Y ** 3], 1)
    m, Z, nu = np.linalg.lstsq(A, Gam[:k, :k].ravel(), rcond=None)[0][:3]
    return 1 - m * nu / Z ** 2
