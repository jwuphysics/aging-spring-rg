# Independent check: Mellin transforms M_n(u)=int_0^inf s^(u-1) x_n(s) ds of the perturbative
# solutions of x''+((1+eps*ln s)/s)x'+x=0, x(0)=1, x = J0 + eps x1 + eps^2 x2 + ...
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0, j1
s0, S = 1e-3, 4000.0
ELL = np.log(2) - np.euler_gamma
def rhs(s, y, u):
    x1, p1, x2, p2, I1, I2 = y
    L = np.log(s) - ELL
    src1 = (L/s)*j1(s)              # -(ln s/s) x0',  x0' = -J1
    src2 = -(L/s)*p1
    return [p1, -p1/s - x1 + src1, p2, -p2/s - x2 + src2, s**(u-1)*x1, s**(u-1)*x2]
def run(u):
    L0 = np.log(s0) - ELL
    x1 = s0**2/8*(L0-1); p1 = s0/4*L0 - s0/8
    x2 = s0**2*(-L0**2/16 + 5*L0/32 - 1/8); p2 = s0*(-L0**2/8 + 3*L0/16 - 3/32)
    # int_0^s0 s^(u-1) s^2 P(L) ds, P polynomial in L: do it numerically on a log grid
    t = np.linspace(-60, np.log(s0), 200001); ss = np.exp(t)
    tt = t - ELL; f1 = ss**(u+2)*(tt-1)/8; f2 = ss**(u+2)*(-tt**2/16 + 5*tt/32 - 1/8)
    I10 = np.trapezoid(f1, t); I20 = np.trapezoid(f2, t)
    sol = solve_ivp(rhs, [s0, S], [x1, p1, x2, p2, I10, I20], args=(u,), method='DOP853',
                    rtol=1e-13, atol=1e-16)
    x1, p1, x2, p2, I1, I2 = sol.y[:, -1]
    g = S**(u-1); gp = (u-1)*S**(u-2)
    I1 += g*p1 - gp*x1; I2 += g*p2 - gp*x2     # oscillatory tail by parts
    return I1, I2
for u in (-1.0, -1.5):
    I1, I2 = run(u)
    print(f"u={u}:  M1={I1:.12f}  M2={I2:.12f}")
