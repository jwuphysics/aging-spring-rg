Scripts for Section 5.7 (four-loop coefficient kappa = -zeta(4)/8). Python 3 with numpy, scipy, sympy, mpmath.

Frame xi = eps*ln(s/s_c) (as in the paper):
  derive_c.py      Laurent data of the particular solution F at w=0; Euler sums R0, R1, R1'; kappa = -F(0).
  ode_mellin_c.py  Mellin transforms at u=-1, -3/2 of the first two Born terms, by integrating the ODE.
                   Run:  python3 ode_mellin_c.py > ode_c.out
  check_c.py       Compares M0*(1 + eps A1 + eps^2 (A2 + A1^2/2)) with ode_c.out; difference-equation residual.
  verify_text.py   Checks every displayed formula of Section 5.7 as printed (about 4 minutes).

Frame xi = eps*ln s (cross-check; reproduces the xi_c^2 and xi_c xi_c' terms of eq. (3)):
  derive.py, sums.py (about 8 minutes), ode_mellin.py, check_A2.py
