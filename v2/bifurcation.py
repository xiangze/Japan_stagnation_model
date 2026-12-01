"""Steady states, learning dynamics and basins of the EM block (with QE channels).

Reduced system (steady-state AS of Eggertsson-Mehrotra eq.24-25, AD eq.26-27 in the
detrended form used in jp_model_v2):
  AS:  Y = 1                                    if Pi >= 1
       Y = [(1 - gam/Pi)/(1 - gam)]^(alpha/(1-alpha))   if Pi < 1
  AD:  Y = d/G + k G d Pi^e / (1+i) ,   1+i = max(1-tau, (1+r^f) Pi* (Pi/Pi*)^phi)  (QE lowers ELB)
  learning: x' = theta ln Pi* + (1-theta)[x + lam (ln T(e^x) - x)],  x = ln Pi^e
  where T(Pi^e) is the temporary-equilibrium inflation solving AS = AD.
"""
import numpy as np
from scipy.optimize import brentq

ALPHA, G, PHI, PISTAR = 0.67, 1.005, 1.5, 1.02
K = (1 + 0.967) / 0.967


def d_of_rf(rf):          # invert 1+rf = K G d / (1 - d/G)
    a = (1 + rf) / (K * G)
    return a / (1 + a / G)


def AS(Pi, gam):
    if Pi >= 1: return 1.0
    v = (1 - gam / Pi) / (1 - gam)
    return max(v, 0.0) ** (ALPHA / (1 - ALPHA))


def T(Pie, rf, gam, tau):
    d = d_of_rf(rf)
    def AD(Pi):
        onei = max(1.0 - tau, (1 + rf) * PISTAR * (Pi / PISTAR) ** PHI)   # QE lowers the ELB
        return d / G + K * G * d * Pie / onei
    f = lambda Pi: AS(Pi, gam) - AD(Pi)
    lo, hi = gam * 1.0001, 1.25
    if f(hi) < 0: return hi
    if f(lo) > 0: return lo
    # AS is vertical at Pi>=1: handle kink by scanning
    grid = np.linspace(lo, hi, 400)
    vals = [f(g) for g in grid]
    for j in range(len(grid) - 1):
        if vals[j] <= 0 <= vals[j + 1]:
            return brentq(f, grid[j], grid[j + 1])
    return hi


def step(x, rf, gam, tau, lam, theta):
    Tx = np.log(T(np.exp(x), rf, gam, tau))
    return theta * np.log(PISTAR) + (1 - theta) * (x + lam * (Tx - x))


def fixed_points(rf, gam, tau, lam, theta, grid=np.linspace(np.log(0.95), np.log(1.06), 500)):
    h = np.array([step(x, rf, gam, tau, lam, theta) - x for x in grid])
    fps = []
    dx = grid[1] - grid[0]
    typical = np.median(np.abs(np.diff(h)))
    for j in range(len(grid) - 1):
        if h[j] == 0 or h[j] * h[j + 1] < 0:
            x0 = grid[j] - h[j] * (grid[j + 1] - grid[j]) / (h[j + 1] - h[j])
            jump = abs(h[j + 1] - h[j]) > 20 * typical + 1e-6
            if jump:                       # map is discontinuous here (Taylor kink meets vertical AS)
                fps.append((x0, h[j] < 0 < h[j + 1] and False))   # repelling threshold
                continue
            eps = 1e-4
            der = (step(x0 + eps, rf, gam, tau, lam, theta) - step(x0 - eps, rf, gam, tau, lam, theta)) / (2 * eps)
            fps.append((x0, abs(der) < 1))
    return fps


def attractor(x0, rf, gam, tau, lam, theta, n=300):
    x = x0
    for _ in range(n):
        x = step(x, rf, gam, tau, lam, theta)
    return x
