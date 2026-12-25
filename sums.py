# The three Euler-type constants R0 = sum_{k>=1} g0c(k), R1 = sum g1(k), R1p = sum g1'(k),
# split by powers of gamma and ln2 and identified as rational multiples of zeta values.
import sympy as sp, mpmath as mp
mp.mp.dps = 40
k, H, T2, T3, gE, L2 = sp.symbols('k H T2 T3 gamma L2')   # H = psi(k)+gamma, T2 = psi'(k), T3 = psi''(k)
ps = H - gE
e0 = 1/k + 2*L2 + 2*ps
g0c = (-(L2/2)*T2 - ps*T2/2)/(4*k) + e0**2/(32*k**2)
g1  = -T2/(16*k) + e0/(16*k**2)
g1p = -T3/(16*k) + T2/(16*k**2) + (-1/k**2 + 2*T2)/(16*k**2) - e0/(8*k**3)
def split(expr):
    P = sp.Poly(sp.expand(expr), gE, L2)
    return {m: c for m, c in zip(P.monoms(), P.coeffs())}
def num(c):
    f = sp.lambdify((k, H, T2, T3), c, 'mpmath')
    return mp.nsum(lambda kk: f(kk, mp.digamma(kk) + mp.euler, mp.psi(1, kk), mp.psi(2, kk)), [1, mp.inf], method='e')
basis = {0: [1], 1: [], 2: [mp.zeta(2)], 3: [mp.zeta(3)], 4: [mp.zeta(4)]}
out = {}
for name, ex, wt in (('R1', g1, 3), ('R0', g0c, 4), ('R1p', g1p, 4)):
    tot = 0
    for (a, b), c in split(ex).items():
        v = num(c); W = wt - a - b
        if W == 1 or abs(v) < mp.mpf(10)**-30:
            q = sp.Integer(0) if abs(v) < mp.mpf(10)**-30 else None
        else:
            r = v/basis[W][0] if W > 0 else v
            q = sp.nsimplify(float(r), rational=True, tolerance=1e-12)
            assert abs(r - mp.mpf(q.p)/q.q) < mp.mpf(10)**-28, (name, a, b, r)
        zsym = {0: 1, 2: sp.Symbol('z2'), 3: sp.Symbol('z3'), 4: sp.Symbol('z4')}.get(W, None)
        print(f"  {name}: gamma^{a} L2^{b}: {mp.nstr(v, 25)}  = {q} * {zsym}")
        tot += q*zsym*gE**a*L2**b
    out[name] = sp.expand(tot); print(name, '=', sp.factor_terms(out[name]))
import pickle; pickle.dump(out, open('sums.pkl', 'wb'))
