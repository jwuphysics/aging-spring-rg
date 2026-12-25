# Check the constructed A1, A2 against (a) the ODE Mellin transforms at u=-1,-1.5,
# (b) the difference equation at a complex point, (c) the limit at +i infinity.
import mpmath as mp
mp.mp.dps = 20
gE, L2, pi = mp.euler, mp.log(2), mp.pi
z2, z3, z4 = mp.zeta(2), mp.zeta(3), mp.zeta(4)
ell = L2 - gE
psi  = lambda w: mp.digamma(w)
psi1 = lambda w: mp.psi(1, w)
cot  = lambda w: pi*mp.cot(pi*w)
Sfun = lambda w: pi**2/mp.sin(pi*w)**2
beta1 = L2/2 - gE/4; alpha1 = -gE*L2/2 + gE**2/4 + z2/4
A1 = lambda w: -(L2/2)*psi(w) - psi(w)**2/4 - cot(w)*psi(w)/4 - beta1*cot(w) + alpha1
E  = lambda w: 1/w + 2*L2 + psi(w) + psi(1-w)
h  = lambda w: -psi(w)**2/32 - psi1(w)/32 - beta1*psi(w)/4
e0 = lambda w: 1/w + 2*L2 + 2*psi(w)
g0c = lambda w: (-(L2/2)*psi1(w) - psi(w)*psi1(w)/2)/(4*w) + e0(w)**2/(32*w**2)
g1  = lambda w: -psi1(w)/(16*w) + e0(w)/(16*w**2)
def Sig(f, w, N=60):
    s = mp.fsum(f(w + n) for n in range(N)); a = w + N
    tail = mp.quad(lambda t: f(a + t), [0, 50, 500, mp.inf]) + f(a)/2 \
           - mp.diff(f, a, 1)/12 + mp.diff(f, a, 3)/720 - mp.diff(f, a, 5)/30240
    return s + tail
# Laurent data of F^p at w=0 (from derive.py with the identified sums)
Fm2 = L2**2/8 - L2*gE/8 + gE**2/32
Fm1 = z2*ell/8
R0  = (z2*ell**2 + z3*ell + 2*z4)/8
R1p = (-16*z3*ell + 15*z4)/64
F0  = L2*gE*z2/4 + L2*z3/8 + R0 + R1p - 3*gE**2*z2/16 - gE*z3/8 - 11*z2**2/32 + z4/2
alpha2 = -F0 + 2*z2*Fm2
def Fp(w): return Sfun(w)*h(w) + Sig(g0c, w) + cot(w)*Sig(g1, w) + cot(w)**2*psi1(w)/32
def A2(w): return Fp(w) - Fm2*Sfun(w) - Fm1*cot(w) + alpha2
M0 = lambda u: 2**(u-1)*mp.gamma(u/2)/mp.gamma(1-u/2)
ode = {-1.0: (-0.281500951970, -0.468735659828), -1.5: (-0.782083196106, -1.922919630698)}
for u, (M1n, M2n) in ode.items():
    w = mp.mpf(u)/2
    B1 = A1(w); B2 = A2(w) + A1(w)**2/2
    print(f"u={u}: M0*B1 = {mp.nstr(M0(u)*B1, 13)} (ODE {M1n});  M0*B2 = {mp.nstr(M0(u)*B2, 13)} (ODE {M2n})")
w = mp.mpc(0.3, 0.7)
lhs = A2(w) - A2(w+1); rhs = mp.diff(A1, w)/(4*w) + E(w)**2/(32*w**2)
print("difference eq. residual at 0.3+0.7i:", mp.nstr(abs(lhs - rhs), 5))
print("A2 near 0:", [mp.nstr(A2(mp.mpc(0, 1)*t), 8) for t in (1e-3, 1e-5)])
target = pi**2*ell**2/48 + 1j*pi**3*ell/48 - pi**4/720
for Y in (100, 1000, 10000):
    print(f"A2(i*{Y}) - target = {mp.nstr(A2(mp.mpc(0, Y)) - target, 6)}")
