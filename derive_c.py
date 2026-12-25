# Frame xi = eps*ln(s/s_c), s_c = 2e^{-gamma}: xi_c = 0, xi_c' = eps, so ln c = -(pi^2/48) eps + kappa eps^2 + ...
# A(w)-A(w+1) = -ln(1 - eps(A'+E)/(4w)),  E = psi(1+w)+psi(1-w)+2gamma.
# A1 = (zeta2 - Psi(w)Psi(1-w))/4,  Psi = psi + gamma.
# A2: rhs = S*(Psi/(16w) + 1/(32w^2)) + g0 + c*g1,  F = -S Psi^2/32 + Sum[g0] + c Sum[g1],  kappa = -F(0).
import sympy as sp, mpmath as mp
w = sp.Symbol('w'); K = 8
z = {n: sp.Symbol(f'z{n}') for n in range(2, K+4)}
def trunc(e, lo=-8, hi=K-3):
    e = sp.expand(e); return sum(e.coeff(w, n)*w**n for n in range(lo, hi+1))
Psi  = -1/w + sum((-1)**(k+1)*z[k+1]*w**k for k in range(1, K+1))
psi1 = trunc(sp.diff(Psi, w)); psi2 = trunc(sp.diff(psi1, w))
cc   = 1/w - 2*sum(z[2*k]*w**(2*k-1) for k in range(1, (K+2)//2+1))
SS   = trunc(cc**2 + 6*z[2])
e    = 2*Psi + 1/w
g0   = trunc(-Psi*psi1/(8*w) + trunc(e**2 - 6*z[2])/(32*w**2))
g1   = trunc((e - w*psi1)/(16*w**2))
R0, R1, R1p = sp.symbols('R0 R1 R1p')
F = trunc(-SS*trunc(Psi**2)/32 + g0 + R0 + trunc(cc*(g1 + R1 + R1p*w)))
lau = {m: sp.factor(F.coeff(w, m)) for m in range(-6, 1)}
print('Laurent coefficients of F at 0:', lau)
# Euler sums in this frame (Psi(k) = H_{k-1}); numerics at 30 digits
mp.mp.dps = 30
P  = lambda k: mp.digamma(k) + mp.euler
p1 = lambda k: mp.psi(1, k); p2 = lambda k: mp.psi(2, k)
ee = lambda k: 2*P(k) + 1/mp.mpf(k)
G0  = lambda k: -P(k)*p1(k)/(8*k) + (ee(k)**2 - mp.pi**2)/(32*k**2)
G1  = lambda k: (ee(k) - k*p1(k))/(16*k**2)
G1p = lambda k: (2*p1(k) - 1/mp.mpf(k)**2)/(16*k**2) - ee(k)/(8*k**3) - p2(k)/(16*k) + p1(k)/(16*k**2)
vals = {n: mp.nsum(f, [1, mp.inf], method='e') for n, f in (('R0', G0), ('R1', G1), ('R1p', G1p))}
print('R0/zeta4 =', mp.nstr(vals['R0']/mp.zeta(4), 25), ' expect -7/32 =', -7/32)
print('R1/zeta3 =', mp.nstr(vals['R1']/mp.zeta(3), 25), ' expect 1/16 =', 1/16)
print('R1p/zeta4=', mp.nstr(vals['R1p']/mp.zeta(4), 25), ' expect 15/64 =', 15/64)
F0 = lau[0].subs({R0: sp.Rational(-7, 32)*z[4], R1p: sp.Rational(15, 64)*z[4], z[2]: sp.sqrt(sp.Rational(5, 2)*z[4])})
print('F(0) =', sp.simplify(F0), ' -> kappa = -F(0) =', sp.simplify(-F0))
