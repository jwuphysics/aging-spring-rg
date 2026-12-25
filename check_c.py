import mpmath as mp, re
mp.mp.dps = 20
pi = mp.pi; z2, z4 = mp.zeta(2), mp.zeta(4)
Psi = lambda w: mp.digamma(w) + mp.euler
p1 = lambda w: mp.psi(1, w)
cot = lambda w: pi*mp.cot(pi*w); Sf = lambda w: pi**2/mp.sin(pi*w)**2
E  = lambda w: mp.digamma(1+w) + mp.digamma(1-w) + 2*mp.euler
A1 = lambda w: (z2 - Psi(w)*Psi(1-w))/4
ee = lambda w: 2*Psi(w) + 1/w
g0 = lambda w: -Psi(w)*p1(w)/(8*w) + (ee(w)**2 - pi**2)/(32*w**2)
g1 = lambda w: (ee(w) - w*p1(w))/(16*w**2)
def Sig(f, w, N=60):
    s = mp.fsum(f(w + n) for n in range(N)); a = w + N
    return s + mp.quad(lambda t: f(a + t), [0, 50, 500, mp.inf]) + f(a)/2 - mp.diff(f, a, 1)/12 + mp.diff(f, a, 3)/720
F  = lambda w: -Sf(w)*Psi(w)**2/32 + Sig(g0, w) + cot(w)*Sig(g1, w)
A2 = lambda w: F(w) - z4/8
M0 = lambda u: 2**(u-1)*mp.gamma(u/2)/mp.gamma(1-u/2)
for line in open('ode_c.out'):
    u, M1n, M2n = map(float, re.findall(r'[-+]?\d*\.\d+', line))
    w = mp.mpf(u)/2
    print(f"u={u}: M0*B1={mp.nstr(M0(u)*A1(w), 12)} (ODE {M1n})  M0*B2={mp.nstr(M0(u)*(A2(w) + A1(w)**2/2), 12)} (ODE {M2n})")
w = mp.mpc(0.3, 0.7)
print("difference-equation residual:", mp.nstr(abs(A2(w) - A2(w+1) - mp.diff(A1, w)/(4*w) - E(w)**2/(32*w**2)), 4))
print("A2 at w=1e-3 i:", mp.nstr(A2(mp.mpc(0, 1e-3)), 6), "   at w=-1e-3:", mp.nstr(A2(mp.mpf(-1e-3)), 6))
s = mp.mpf(10)**6; ln = mp.log(s/(2*mp.exp(-mp.euler)))
print("A1(-is/2) + ln^2(s/s_c)/4 at s=1e6:", mp.nstr(A1(mp.mpc(0, -s/2)) + ln**2/4, 12), " (expect -pi^2/48 =", mp.nstr(-pi**2/48, 12), ")")
