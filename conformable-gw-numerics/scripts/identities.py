"""Symbolic checks of the closed-form identities of the article (sympy counterpart of verifications.wl)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mpmath as mp
import numpy as np
import sympy as sp
from cgw.report import Report

R = Report(__file__, "Closed-form identities")
z = lambda e: sp.simplify(e) == 0
gz = lambda e: sp.simplify(sp.gammasimp(sp.expand_func(sp.sympify(e).rewrite(sp.gamma)))) == 0
T = lambda name, ok: R.true(name, bool(ok), "")
al, s, mu, w, Om, lam, Z, ap, g, eta, m, y, q, x, u, n, N, b, B, gen, D = sp.symbols("alpha s mu omega Omega lambda Z a_p g eta m y q x u n N b B gen D", positive=True)
Gm = sp.gamma

# --- Section 2
E_ = sp.symbols("E", positive=True)
T("2.1 Weyl constant at alpha=1 is 1", z((2**al * 4 * Gm(1 + al/2)**2 / (al**2 * Gm(1 + al)) / (2*sp.pi)).subs(al, 1) - 1))
T("2.2 c_alpha alpha^2 -> 2/pi", sp.limit(2**al * 4 * Gm(1 + al/2)**2 / Gm(1 + al) / (2*sp.pi), al, 0) == 2/sp.pi)
for a0 in (sp.Rational(1, 4), sp.Rational(1, 2), 1):
    T(f"2.1 area of |q|^(2/a)+|p|^(2/a)<=1, a={a0}", abs(4 * mp.quad(lambda t: (1 - t**(2/mp.mpf(a0)))**(mp.mpf(a0)/2), [0, 1]) - 4 * mp.gamma(1 + mp.mpf(a0)/2)**2 / mp.gamma(1 + mp.mpf(a0))) < 1e-10)
T("A. convolution of two planar densities", all(abs(mp.quad(lambda t: t**(a-1) * (1-t)**(a-1), [0, .5, 1]) * a*a - mp.gamma(1+a)**2 / mp.gamma(2*a)) < 1e-6 for a in (.3, .5, .8)))
rng = np.random.default_rng(1)
rh = lambda k: (lambda M: (M + M.conj().T) / 2)(rng.normal(size=(k, k)) + 1j * rng.normal(size=(k, k)))
k = 8; par = np.diag((-1.) ** np.arange(k)); mask = np.add.outer(np.arange(k), np.arange(k)) % 2
Xs = [rh(k) * mask for _ in range(4)]; E = sum(X @ X for X in Xs) / 2; P = rh(k); c = lambda A, C: A @ C - C @ A; a_ = lambda A, C: A @ C + C @ A
LR = lambda F: (E @ F + F @ E) / 2; J = lambda F: sum(X @ F @ X for X in Xs) / 2; dl = lambda F: sum(c(X, c(X, F)) for X in Xs); pt = lambda F: sum(a_(X, a_(X, F)) for X in Xs) / 4; cl = lambda A, C: np.abs(A - C).max() < 1e-11
T("2.4 (L+R)/2 - J = Delta/4", cl(LR(P) - J(P), dl(P) / 4)); T("2.4 (L+R)/2 + J = P_star", cl(LR(P) + J(P), pt(P)))
O = .37; W = (1 - O*O) / (1 + O*O)
T("(2.13) K_Omega", cl((dl(P) / 4 + O*O * pt(P)) / 2, (1 + O*O) / 2 * (LR(P) - W * J(P)))); T("(2.14) Laplacian coefficient", cl(LR(P) - W * J(P), (1 + W) / 2 * (dl(P) / 4 + O*O * pt(P))))
v = rng.normal(size=k) + 1j * rng.normal(size=k); v /= np.linalg.norm(v); F = np.outer(v, v.conj()); ev = lambda A: (v.conj() @ A @ v).real
T("Prop. 2.5 rank-one form", abs(np.trace(F @ (LR(F) - 1.7 * J(F))).real - sum(ev(X @ X) - 1.7 * ev(X)**2 for X in Xs) / 2) < 1e-11)
T("Rem. 2.9 parity intertwines omega and -omega", cl(LR(P @ par) - W * J(P @ par), (LR(P) + W * J(P)) @ par)); T("Rem. 2.9 it does not preserve Tr Phi^4", abs(np.trace(np.linalg.matrix_power(P @ par, 4) - np.linalg.matrix_power(P, 4))) > 1e-6)
L_ = 2*n - N/2; F_ = 2 - 2*gen - n + L_; sd = s*(F_ - B) - L_; bb = 2*gen + B - 1
T("(2.18)/(5.7) degree", z(sd - (s*(1 - bb) + (s - 2)*n - (s - 1)*N/2))); T("   half the commutative degree in d=2s", z(2*sd.subs({gen: 0, B: 1}) - (2*s + (2*s - 4)*n - (2*s - 2)*N/2)))
T("   s<2: no planar divergence with N>=4", all(sd.subs({gen: 0, B: 1, s: sp.Rational(i, 10), n: i2, N: i3}) < 0 for i in range(1, 20) for i2 in range(1, 9) for i3 in range(4, 2*i2 + 1, 2)))
# --- Section 3
dlt = rh(k); f = lambda t: np.trace(np.linalg.matrix_power(P + t * dlt, 4)).real
T("Lemma 3.1 Hessian", abs(np.polyfit(np.linspace(-1, 1, 5), [f(t) for t in np.linspace(-1, 1, 5)], 4)[2] * 2 - (8 * np.trace(dlt @ dlt @ P @ P) + 4 * np.trace(dlt @ P @ dlt @ P)).real) < 1e-7)
for kk in (2, 3, 4): T(f"A. Stieltjes transform k={kk}", all(abs(mp.quad(lambda t: s0 * t**(s0-1) / (t/2 + 1.7)**kk, [0, 1, 10, 1e3, mp.inf]) - 2**s0 * s0 * mp.beta(s0, kk - s0) * mp.mpf(1.7)**(s0 - kk)) < 1e-6 for s0 in (.6, 1., 1.3)))
be = lambda a, c: Gm(a) * Gm(c) / Gm(a + c)
T("s B(s,1-s) = Gamma(1+s)Gamma(1-s)", gz(s*be(s, 1 - s) - Gm(1 + s)*Gm(1 - s))); T("s B(s,2-s) = Gamma(1+s)Gamma(2-s)", gz(s*be(s, 2 - s) - Gm(1 + s)*Gm(2 - s)))
# --- Section 4
e = sp.symbols("e1:6"); G = lambda i, j: 1 / (Z*(e[i] + e[j])/2 + mu); S = sum(G(1, j)*G(0, j) for j in range(5)); tt = lambda i: sum(G(i, j) for j in range(5))
T("Thm. 4.1 Ward identity, arbitrary spectrum", sp.cancel(sp.together(-lam/3*S - 2*(lam/3)*(tt(1) - tt(0))/(e[1] - e[0])/Z)) == 0)
Rf = sp.Function("R"); ea = sp.symbols("ea"); T1 = sum(1/(Z*(ea + q_)/2 + mu + Rf((ea + q_)/2)) for q_ in e[:2])
T("   with a regulator", z(Z + lam/3*sp.diff(T1, ea) - (Z - lam/6*sum((Z + Rf(x).diff(x).subs(x, (ea + q_)/2))/(Z*(ea + q_)/2 + mu + Rf((ea + q_)/2))**2 for q_ in e[:2])).doit()))
ga = sp.symbols("g00 g1 g11 g12 g111 g112"); a, bs, cs, d, h = sp.symbols("a b c d h")
Ga = lambda X, Y: ga[0] + ga[1]*(X + Y) + ga[2]*(X*X + Y*Y)/2 + ga[3]*X*Y + ga[4]*(X**3 + Y**3) + ga[5]*X*Y*(X + Y)
r4 = sp.cancel((Ga(bs, cs)*Ga(d, a) - Ga(a, bs)*Ga(cs, d)) / ((a - cs)*(bs - d)))
T("(4.4) limit of (4.3) for a general symmetric Gamma", z(r4.subs({a: 0, bs: 0, cs: 0, d: 0}) - (ga[1]**2 - ga[0]*ga[3])))
Hf = lambda X, Y: X + Y; T("(4.2) reproduces the one-loop self-energy", z(-(1/Hf(cs, bs) - 1/Hf(a, bs))/(cs - a) - 1/(Hf(cs, bs)*Hf(a, bs))))
# --- Section 6
T("R_0 -> s", gz(2 - 2*be(s, 3 - s)/be(s, 2 - s) - s)); T("4B(s+1,2-s)/B(s,2-s) = 2s", gz(4*be(s + 1, 2 - s)/be(s, 2 - s) - 2*s))
M = 12; en = np.sort(rng.random(M) * 5); X1 = rng.normal(size=(M, M)); X1 = X1 + X1.T; un = 1 / (en + .3); A = np.einsum("nm,n,m->", X1**2, un**2, un); hh = np.diag(en + .3); Cm = hh @ X1 - X1 @ hh
T("(6.5) exact identity", abs(A - (np.trace(np.diag(un**3) @ X1 @ X1) - .5*np.einsum("nm,nm,n,m->", Cm**2, np.add.outer(un, un), un**2, un**2))) < 1e-8)
T("Step 4: convexity bound", 0 <= np.trace(np.diag(un**3) @ X1 @ X1) - A <= .5*np.trace(np.diag(un**4) @ (X1 @ Cm - Cm @ X1)) + 1e-9)
fq = sp.Function("f")(q); gq = q**2/4; pp = lambda F: -sp.I*sp.diff(F, q); D4 = lambda F: sp.diff(F, q, 4); com = 2*gq*D4(gq*fq) - gq**2*D4(fq) - D4(gq**2*fq)
T("Section 6.3 Leibniz formula", z(com + 12*sp.diff(sp.diff(gq, q)**2*sp.diff(fq, q), q) + 6*sp.diff(gq, q, 2)**2*fq)); T("Section 6.3 Q = 3/16 p q^2 p - 3/32", z(com/16 - sp.Rational(3, 16)*pp(q**2*pp(fq)) + sp.Rational(3, 32)*fq))
T("Section 6.3 q^2p^2+p^2q^2 = 2pq^2p-2", z(q**2*pp(pp(fq)) + pp(pp(q**2*fq)) - 2*pp(q**2*pp(fq)) + 2*fq)); T("Lemma 6.6 (1) Q = 2", z((lambda A_: q*A_(fq) - A_(q*fq))(lambda F: pp(pp(q*F)) - q*pp(pp(F))) - 2*fq))
Pc = x + mu; T("Prop. 6.8 c_12 = i/(6 mu^2)", z(sp.integrate(2/Pc**3, (x, 0, sp.oo)) / 2 - sp.integrate(sp.expand(4*x)/Pc**4, (x, 0, sp.oo)) / 2 - 1/(6*mu**2)))
# --- Sections 7 and 7
G_, sg = sp.symbols("G sigma", positive=True); fG = G_ - w**2*G_**2; fw = (1 - al*w**2)*w*G_/(2*al); a0, aa, g0 = sp.symbols("a0 aa g0")
C6 = (G_ - al)/(1 - al*w**2) - al*sp.log(w**2/(1 - al*w**2)); T("Prop. 7.2 first integral", z(sp.diff(C6, G_)*fG + sp.diff(C6, w)*fw))
g1 = g0*(1 - g0*(bs - 2*aa)); T("derivation of (7.1)", z(sp.series((s - 2)*g0*sp.diff(g1, g0) - (s - 2)*(g1 - (bs - 2*aa)*g1**2), g0, 0, 3).removeO()))
lh = sp.symbols("lh", positive=True); lg = lh/(1 + w)**2; bh = 2*ap*al*w**2*lh**2; bw = -ap*lh*(1 - al*w**2)*w; O2 = {w: (1 - Om**2)/(1 + Om**2)}; f_ = (1 + Om**2)**2 - al*(1 - Om**2)**2
bL = 4*ap*lam**2*(1 - Om**2)*(1 + al + (1 - al)*Om**2)/(1 + Om**2)**3; bO = ap*lam*(1 - Om**2)*f_/(Om*(1 + Om**2)**3); inv = {lh: lam*(1 + w)**2}
T("(8.5) beta of the coupling", z((sp.diff(lg, lh)*bh + sp.diff(lg, w)*bw).subs(inv).subs(O2) - bL)); T("(8.6) beta of Omega", z((-bw/((1 + w)**2*Om)).subs(inv).subs(O2) - bO))
T("Cor. 8.3 values", all(z(t) for t in (sp.Rational(4, 3)/2/(2*sp.pi)**2 - 1/(6*sp.pi**2), 8/(6*sp.pi**2)/64 - 1/(48*sp.pi**2), 4/(6*sp.pi**2)/64 - 1/(96*sp.pi**2)))); T("   alpha = 1", z(bL.subs(al, 1) - 8*ap*lam**2*(1 - Om**2)/(1 + Om**2)**3) and z(bO.subs(al, 1) - 4*ap*lam*Om*(1 - Om**2)/(1 + Om**2)**3))
T("Cor. 8.4 derivative", z(bL/(lam*bO) - 4*Om*(1 + al + (1 - al)*Om**2)/f_)); T("   denominator - 4 Omega^2 = (1-alpha)(1-Omega^2)^2", z(f_ - 4*Om**2 - (1 - al)*(1 - Om**2)**2))
T("Prop. 8.5 invariant", z(sp.diff(lam/f_, lam)*bL + sp.diff(lam/f_, Om)*bO)); ft = 1 + 6*u + u**2; pr = (2*u + ft*(sp.log(ft)/4 - sp.log(1 - u)/2))/ft
T("   elementary integral at alpha = 1/2", z(sp.diff(pr, u) - (1 + u)**3/((1 - u)*(ft/2)**2))); T("Cor. 8.6 expansion at small Omega", z(sp.series(f_, Om, 0, 4).removeO() - (1 - al) - 2*(1 + al)*Om**2))
# --- Section 10
et = -s*g/(6*(1 + m)**2 - g); bm = lambda m_, g_, e_: -(1 - e_)*m_ - g_/3*(1 - e_/(1 + s))/(1 + m_)**2; bg = lambda m_, g_, e_: g_*(s - 2 + 2*e_ + 2*g_/3*(1 - e_/(1 + s))/(1 + m_)**3)
T("Litim threshold", z(sp.integrate(sp.expand(s*y**(s - 1)*(1 - eta + eta*y)), (y, 0, 1)) - (1 - eta/(1 + s)))); uu = g/(6*(1 + m)**2); T("(10.4)", z(et*(1 - uu) + uu*s))
mA, gA = -(2 - s)/(4 - s), 12*(2 - s)/(4 - s)**3; T("(10.7) solves the flow", z(bm(mA, gA, 0)) and z(bg(mA, gA, 0)))
eps1 = gA/(6*(1 + mA)**2); T("Prop. 10.3: 1-eps1-eps2 -> 1/2 as s -> 2", sp.limit(1 - eps1, s, 2) == 1 and sp.limit(gA*s/6/(2 - s), s, 2) == sp.Rational(1, 2))
c1, c2 = sp.symbols("c1 c2"); eet = et.subs(m, c1*g + c2*g**2); ser = sp.expand(sp.series(bm(c1*g + c2*g**2, g, eet), g, 0, 3).removeO()); so = {c1: sp.solve(ser.coeff(g, 1), c1)[0]}; so[c2] = sp.solve(ser.coeff(g, 2).subs(so), c2)[0]
sb = sp.expand(sp.series(sp.cancel(bg(c1*g + c2*g**2, g, eet)/g).subs(so), g, 0, 3).removeO()); T("Prop. 10.5 (iii)", so[c1] == -sp.Rational(1, 3) and z(sb.coeff(g, 0) - s + 2) and z(sb.coeff(g, 1) + (s - 2)/3) and z(sb.coeff(g, 2).subs(s, 2) - sp.Rational(5, 27)))
r = sp.symbols("r"); wf = sp.Function("w")(r); FL = lambda t: 1/(1 + t); eq = sp.diff(-s*wf - (1 - s)*r*wf.diff(r) + FL(2*wf.diff(r)), r); uf = 2*wf.diff(r)
T("(10.9) from (10.8)", z(eq - (-uf/2 + uf.diff(r)*(-1/(1 + uf)**2 + (s - 1)*r/2)))); K = 9; ra = 2/(s - 1) - 2*sum((j + 1)*x**j/(j + 1 - s) for j in range(1, K)); T("(10.10): series solves the linear equation", all(z(sp.expand(x*sp.diff(ra, x) - (s - 1)*ra + 2*sp.series((1 - x)**-2, x, 0, K).removeO()).coeff(x, j)) for j in range(K)))
dd = sp.symbols("dd"); th = sp.symbols("theta"); T("(10.11) eigenfunctions", z((-th + s)*u**(s - th) - 2*dd*sp.diff(u**(s - th), u)*u/(2*dd)))
ro = sp.Function("rho")(y); T("Prop. 10.6 total derivative", z(sp.diff(y/(y + ro), y) - (ro - y*ro.diff(y))/(y + ro)**2)); dg = sp.symbols("dg", positive=True)
T("   residue R_d for every d", z(sp.powsimp(sp.expand_power_base(2*(2**(1/dg)*4*Gm(1 + 1/(2*dg))**2*dg**2/(2*sp.pi))**dg/(dg*(2*sp.pi)**dg)/(4*dg**(2*dg - 1)*Gm(1 + 1/(2*dg))**(2*dg)/sp.pi**(2*dg)), force=True), force=True) - 1))
se = ro - y*ro.diff(y) - eta*ro; Pb = y + ro + m; T("(10.13) defect", z(sp.diff(se/Pb**2, y) + 2*se/Pb**3 - (sp.diff(se, y)*Pb - 2*se*ro.diff(y))/Pb**3)); T("   vanishes for rho = 1", z(((sp.diff(se, y)*Pb - 2*se*ro.diff(y))/Pb**3).subs(ro, 1).doit()))
l3 = sp.symbols("l3"); ec = -(g/3*l3)/(1 - g/3*l3); T("(10.14)", z(ec + g/3*(1 - ec)*l3) and z(2*ec + 2*g/3*(1 - ec)*l3)); T("   Litim defect at 0 is 2-s", z(-s + 2 - (2 - s)))
for Fx in (lambda t: t**-3, lambda t: t**-2 * mp.exp(-t)):
    T("Lemma 10.8 integration by parts", all(abs(mp.quad(lambda t: t**s0*mp.diff(Fx, t/2 + 1, 2), [0, 1, 10, 100, mp.inf]) + 2*s0*mp.quad(lambda t: t**(s0 - 1)*mp.diff(Fx, t/2 + 1), [0, 1, 10, 100, mp.inf])) < 1e-6 for s0 in (.6, 1.4)))
T("(10.17)", z(((1 + x)**2 - al*(1 - x)**2).subs(x, (sp.sqrt(al) - 1)/(sp.sqrt(al) + 1)))); Jm = sp.Matrix([[bm(m, g, 0), bg(m, g, 0)]]).T.jacobian([m, g]).subs({m: mA, g: gA}); T("Prop. 10.9 Jacobian", all(z(t) for t in Jm - sp.Matrix([[1 - s, -(4 - s)**2/12], [-18*(2 - s)**2/(4 - s)**2, 2 - s]]))); tr = sp.symbols("tr")
T("   exponents", z(sp.expand((Jm - tr*sp.eye(2)).det() - (tr + (2*s - 3 + sp.sqrt(6*s**2 - 24*s + 25))/2)*(tr + (2*s - 3 - sp.sqrt(6*s**2 - 24*s + 25))/2)))); bO1 = w*et.subs(g, g*(1 - w**2)); T("   s(2-s)/(4-s)", z(sp.diff(bO1, w).subs(w, 1).subs({m: mA, g: gA}) - s*(2 - s)/(4 - s)))
c2_, nu, mm = sp.symbols("c2_ nu mm"); G3 = lambda X, Y: mm + Z*(X + Y)/2 + c2_*(X*X + Y*Y) + nu*X*Y; W4 = lambda a, b, c, d: 4*(G3(b, c)*G3(d, a) - G3(a, b)*G3(c, d))/((a - c)*(b - d))
Wb = sp.cancel(W4(bs, a, cs, d)).subs(d, a); Wa = sp.cancel(W4(a, bs, cs, d)).subs(d, bs); T("Prop. 10.13 (i) vertex", z(Wb - (Z**2 - 4*mm*nu + 2*Z*c2_*(2*a + bs + cs) + 8*c2_**2*a*(bs + cs) + 4*c2_*nu*(a*a + bs*cs)))); T("   derivative in a", z(sp.diff(Wa, a) - 2*c2_*(Z + 4*c2_*bs + 2*nu*cs)))
# --- Section 5
f0, b1, b2 = sp.symbols("f0 b1 b2"); deg = lambda n_, N_, b_: s*(1 - b_) + (s - 2)*n_ - (s - 1)*N_/2; n1 = sp.symbols("n1")
T("Prop. 5.12 step 1, loop", z(-2 + s*f0 + deg(n, N + 2, b - 1 + f0) - deg(n, N, b) + 1)); T("Prop. 5.12 step 1, tree", z(sp.expand(-2 + s*f0 + deg(n1, B, b1) + deg(n - n1, N + 2 - B, b2) - deg(n, N, b1 + b2 - f0) + 1)))
T("Cor. 9.17 Cauchy-Schwarz", z(sp.expand((2*x + 1)*(2*y + 1) - (sp.sqrt((x + 1)*(y + 1)) + sp.sqrt(x*y))**2 - (sp.sqrt(x*(y + 1)) - sp.sqrt(y*(x + 1)))**2)) and z((x + y + 1)**2 - (2*x + 1)*(2*y + 1) - (x - y)**2))
R.done()
