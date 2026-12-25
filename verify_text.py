# Transcribes every displayed claim of Section 5.7 as printed and checks it numerically.
import mpmath as mp
mp.mp.dps = 30
pi, gE = mp.pi, mp.euler; sc = 2*mp.exp(-gE); z = mp.zeta
Psi = lambda w: mp.digamma(w) + gE; p1 = lambda w: mp.psi(1, w); p2 = lambda w: mp.psi(2, w)
chi = lambda w: pi*mp.cot(pi*w); S = lambda w: pi**2/mp.sin(pi*w)**2
M0 = lambda u: 2**(u-1)*mp.gamma(u/2)/mp.gamma(1-u/2)
E = lambda w: mp.digamma(1+w) + mp.digamma(1-w) + 2*gE
A1 = lambda w: (z(2) - Psi(w)*Psi(1-w))/4
g0 = lambda w: ((2*Psi(w) + 1/w)**2 - pi**2)/(32*w**2) - Psi(w)*p1(w)/(8*w)
g1 = lambda w: (2*Psi(w) + 1/w - w*p1(w))/(16*w**2)
ok = lambda name, err, tol=1e-20: print(f"{'OK ' if abs(err) < tol else 'BAD'} {name}: {mp.nstr(abs(err), 3)}")
w = mp.mpc('0.37', '0.61'); u = 2*w
ok("M0(u+2) = -u^2 M0(u)", M0(u+2) + u**2*M0(u))
ok("E = d/dw ln(2w M0(2w)) - 2 ln s_c", mp.diff(lambda v: mp.log(2*v*M0(2*v)), w) - 2*mp.log(sc) - E(w), 1e-15)
ok("A1(w)-A1(w+1) = E/(4w)", A1(w) - A1(w+1) - E(w)/(4*w))
t = mp.mpf('1e-6'); ok("Psi(w)Psi(1-w) = z2 + z3 w + O(w^2)", (Psi(t)*Psi(1-t) - z(2) - z(3)*t)/t**2 - (Psi(2*t)*Psi(1-2*t) - z(2) - 2*z(3)*t)/(4*t**2), 1e-3)
for s in (mp.mpf(10)**4, mp.mpf(10)**6):
    ww = mp.mpc(0, -s/2); print("   Psi(w)Psi(1-w) - ln^2(s/sc) - pi^2/4 at s=%g:" % s, mp.nstr(Psi(ww)*Psi(1-ww) - mp.log(s/sc)**2 - pi**2/4, 3))
rhs = mp.diff(A1, w)/(4*w) + E(w)**2/(32*w**2)
ok("rhs = S(Psi/16w + 1/32w^2) + g0 + chi g1", rhs - (S(w)*(Psi(w)/(16*w) + 1/(32*w**2)) + g0(w) + chi(w)*g1(w)), 1e-25)
ok("chi' = -S", mp.diff(chi, w) + S(w), 1e-20); ok("Psi(1-w) = Psi(w)+chi", Psi(1-w) - Psi(w) - chi(w))
h = lambda v: -Psi(v)**2/32
ok("-Psi^2/32 solves Delta h = Psi/16w + 1/32w^2", h(w) - h(w+1) - Psi(w)/(16*w) - 1/(32*w**2))
R0 = mp.nsum(g0, [1, mp.inf], method='e'); R1 = mp.nsum(g1, [1, mp.inf], method='e')
R1p = mp.nsum(lambda k: mp.diff(g1, k), [1, mp.inf], method='e')
z21, z31, z22, z211 = z(3), z(4)/4, 3*z(4)/4, z(4)
ok("R1 = z(2,1)/16", R1 - z21/16, 1e-18)
ok("R0 = [4z(2,1,1)+4z(2,2)+z4-pi^2 z2]/32", R0 - (4*z211 + 4*z22 + z(4) - pi**2*z(2))/32, 1e-18)
ok("R1' = 3/16 z(2,2) - 1/8 z(3,1) + 1/8 z4", R1p - (3*z22/16 - z31/8 + z(4)/8), 1e-15)
ok("R0 = -7/32 z4", R0 + 7*z(4)/32, 1e-18); ok("R1' = 15/64 z4", R1p - 15*z(4)/64, 1e-15)
# MZVs themselves by direct nested summation (checks the 'classical evaluations' as used)
H = lambda k: mp.digamma(k) + gE   # H_{k-1}
ok("z(2,1) = z3", mp.nsum(lambda k: H(k)/k**2, [1, mp.inf], method='e') - z(3), 1e-18)
ok("z(3,1) = z4/4", mp.nsum(lambda k: H(k)/k**3, [1, mp.inf], method='e') - z(4)/4, 1e-18)
ok("z(2,2) = 3z4/4", mp.nsum(lambda k: (z(2) - p1(k))/k**2, [1, mp.inf], method='e') - 3*z(4)/4, 1e-18)
ok("z(2,1,1) = z4", mp.nsum(lambda k: (H(k)**2 - (z(2) - p1(k)))/(2*k**2), [1, mp.inf], method='e') - z(4), 1e-18)
# Laurent data of F at 0, numerically: F(w) = -S Psi^2/32 + Sum g0 + chi Sum g1
def Sig(f, v, N=40):
    return mp.fsum(f(v + n) for n in range(N)) + mp.nsum(lambda k: f(v + k), [N, mp.inf], method='e')
F = lambda v: -S(v)*Psi(v)**2/32 + Sig(g0, v) + chi(v)*Sig(g1, v)
r = mp.mpf('1e-3'); vals = [F(r*mp.expj(2*pi*j/12)) for j in range(12)]
coef = lambda m: mp.fsum(vals[j]*mp.expj(-2*pi*j*m/12) for j in range(12))/12/r**m   # Cauchy coefficients
for m in (-4, -3, -2, -1):
    ok(f"[w^{m}] F = 0", coef(m), 1e-12)
ok("F(0) = zeta(4)/8", coef(0) - z(4)/8, 1e-12)
ok("kappa = -(-7/32+15/64+7/64) z4 = -z4/8", -(-mp.mpf(7)/32 + mp.mpf(15)/64 + mp.mpf(7)/64)*z(4) + z(4)/8)
print("kappa =", mp.nstr(-z(4)/8, 15), " -pi^4/720 =", mp.nstr(-pi**4/720, 15))
