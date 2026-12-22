"""Isolated correctness test for Rockafellar-Uryasev CVaR linearization."""
import numpy as np
from scipy.optimize import linprog

# Two equiprobable scenarios with widely separated losses.
L = np.array([10.0, 100.0])
p = np.array([0.5, 0.5])
alpha = 0.95

# Variables: [eta, z_1, z_2]
c = np.array([1.0, p[0] / (1 - alpha), p[1] / (1 - alpha)])

# z_omega >= L_omega - eta
A_ub = np.array([
    [-1.0, -1.0,  0.0],
    [-1.0,  0.0, -1.0],
])
b_ub = np.array([-L[0], -L[1]])

bounds = [(None, None), (0.0, None), (0.0, None)]

res = linprog(
    c,
    A_ub=A_ub,
    b_ub=b_ub,
    bounds=bounds,
    method="highs",
)

assert res.success, f"CVaR LP failed: {res.message}"

eta_star = res.x[0]
z_star = res.x[1:]
cvar = eta_star + (1.0 / (1 - alpha)) * np.sum(p * z_star)

assert np.isfinite(eta_star), "VaR must be finite"
assert np.all(z_star >= -1e-8), "CVaR excess variables must be nonnegative"
assert abs(cvar - 100.0) < 1e-6, (
    f"Expected CVaR 100.0, got {cvar}"
)

print("eta (VaR_0.95):", eta_star)
print("z:", z_star)
print("CVaR_0.95 computed:", cvar)
print("Expected exact answer: 100.0")
print("PASS: CVaR linearization verified")
