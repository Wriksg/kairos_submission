"""
Isolated correctness check for the Rockafellar-Uryasev CVaR linearization,
BEFORE wiring it into the full two-stage MILP. Hand-checkable by construction:
2 equiprobable scenarios with losses far apart, so CVaR_0.95 has an exact,
known answer we can verify against -- not just "the solver returned a number".

With p=[0.5, 0.5] and alpha=0.95, the worst 5% tail is entirely within
scenario 2 (the single worst outcome), so CVaR_0.95 must equal exactly
L_2 = 100.0, not the mean (55.0) and not L_1 (10.0).
"""
import numpy as np
from scipy.optimize import linprog

# Known losses, equal probability
L = np.array([10.0, 100.0])
p = np.array([0.5, 0.5])
alpha = 0.95

# Rockafellar-Uryasev: min_eta [ eta + (1/(1-alpha)) * sum_omega p_omega * z_omega ]
# subject to: z_omega >= L_omega - eta, z_omega >= 0
#
# Variables: [eta, z_1, z_2]
# Minimize:  eta + (1/(1-alpha)) * (p_1*z_1 + p_2*z_2)
c = np.array([1.0, p[0] / (1 - alpha), p[1] / (1 - alpha)])

# Constraints as linprog "<=" form:
# -z_1 - eta <= -L_1   (i.e. z_1 + eta >= L_1  ->  -z_1 -eta <= -L_1)
# -z_2 - eta <= -L_2
A_ub = np.array([
    [-1.0, -1.0,  0.0],   # -eta - z1 <= -L1
    [-1.0,  0.0, -1.0],   # -eta - z2 <= -L2
])
b_ub = np.array([-L[0], -L[1]])

bounds = [(None, None), (0.0, None), (0.0, None)]  # eta free, z >= 0

res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

eta_star = res.x[0]
z_star = res.x[1:]
cvar = eta_star + (1.0 / (1 - alpha)) * np.sum(p * z_star)

print("eta (VaR_0.95):", eta_star)
print("z:", z_star)
print("CVaR_0.95 computed:", cvar)
print("Expected exact answer: 100.0")
print("MATCH:", abs(cvar - 100.0) < 1e-6)
