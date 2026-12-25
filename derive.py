# Second-order solution of the Mellin difference equation for xi = eps*ln s, and the constant at +i inf.
# Notation (w = u/2):  A = ln B,  B = M/M0,  A(w) - A(w+1) = -ln(1 - eps/(4w) (A' + E)),
#   E = 1/w + 2 ln2 + psi(w) + psi(1-w) = 1/w + 2ln2 + 2psi + c,   c = pi cot(pi w),  S = pi^2/sin^2 = pi^2 + c^2.
import sympy as sp
w = sp.Symbol('w')
gE, L2 = sp.symbols('gamma L2')            # Euler's constant, ln 2 (kept symbolic)
K = 7
z = {n: sp.Symbol(f'z{n}') for n in range(2, K+4)}   # zeta(n)
def trunc(e, lo=-8, hi=K-2):
    e = sp.expand(e)
    return sum(e.coeff(w, n)*w**n for n in range(lo, hi+1))
psi  = -1/w - gE + sum((-1)**(k+1)*z[k+1]*w**k for k in range(1, K+1))
psi1 = trunc(sp.diff(psi, w)); psi2 = trunc(sp.diff(psi1, w))
cc   = 1/w - 2*sum(z[2*k]*w**(2*k-1) for k in range(1, (K+2)//2+1))
SS   = trunc(cc**2 + 6*z[2])
beta1 = L2/2 - gE/4
h    = trunc(-psi**2/32 - psi1/32 - beta1*psi/4)
e0   = 1/w + 2*L2 + 2*psi
g0c  = trunc((-(L2/2)*psi1 - psi*psi1/2)/(4*w) + trunc(e0**2)/(32*w**2))
g1   = trunc(-psi1/(16*w) + e0/(16*w**2))
# symbols for the three Euler-type constants R0 = sum_{k>=1} g0c(k), R1 = sum g1(k), R1p = sum g1'(k)
R0, R1, R1p = sp.symbols('R0 R1 R1p')
Floc = trunc(SS*h + g0c + cc*g1 + trunc(cc**2)*psi1/32 + R0 + trunc(cc*(R1 + R1p*w)))
F = {m: sp.expand(Floc.coeff(w, m)) for m in range(-6, 1)}
for m in range(-6, 1): print(m, F[m])
A2inf = sp.I*sp.pi*F[-1] - F[0] + 2*z[2]*F[-2] + 2*z[4]*F[-4]
# first order, same formula, for comparison: F1 = -(L2/2)psi - psi^2/4 - c psi/4, plus F1(+i inf) asymptotics
F1 = trunc(-(L2/2)*psi - psi**2/4 - cc*psi/4)
print('A1 data:', [sp.expand(F1.coeff(w, m)) for m in (-2, -1, 0)])
import pickle; pickle.dump((A2inf, F), open('A2inf.pkl', 'wb'))
print('A2(+i inf) =', sp.collect(sp.expand(A2inf), [R0, R1, R1p]))
