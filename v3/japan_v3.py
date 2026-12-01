"""Japan model v3: endogenous yen (interest parity + PPP error correction) and a wage
equation with indexation to past inflation plus a labour-tightness indicator.

Inputs (exogenous): Brent in USD, US & Japan policy rates (FRED annual averages),
US CPI inflation, labour tightness L_t (unemployment gap / job-openings ratio / Tankan DI),
VAT & mobile-fee adjustments.
Observed: CPI pi, shunto w, Tankan 5y expectation E, yen change de.

  de_t  = beta*D(i*_t - i_t) - kq*(q_{t-1} - qbar) + r_t,      r_t = rr*r_{t-1} + sd_e*eps
  q_t   = q_{t-1} + de_t + piUS_t - pi_t                        (log real yen, %)
  s_t   = D ln Brent_USD_t + de_t                               (oil in yen)
  pi_t  = x_t + ko*s_t + kf*de_t + mu*(w_t - om_t) + adj_t + e
  w_t   = om_t + phpi*(pi_{t-1} - adj_{t-1} - x_{t-1}) + phL*L_t + e
  om'   = om + lw(w - om) + tw(cw + x - om)
  x'    = x + lam(pi - adj - x) + chi(w - om) + th_{N/E}(pi* - x)
  E_t   = x_{t+1} + b + e
Wage variants: 'U' L = 3.5 - u ; 'J' L = job-openings ratio - 1 ; 'D' L = -DI/10 ; 'N' no indexation, L = U
"""
import numpy as np
import pandas as pd
from math import lgamma, log, inf
import japan_model as J0

YRS = J0.YRS
br = pd.read_csv('brent.csv'); br['Y'] = br.Date.str[:4].astype(int)
BR = 100 * np.log(br.set_index('Y')['Price']).diff().reindex(YRS).values.copy()
inf_ = pd.read_csv('infl.csv')
PIUS = inf_[inf_['Country Code'] == 'USA'].set_index('Year')['Inflation'].reindex(YRS).values.copy()
PIUS[np.isnan(PIUS)] = 2.7                          # 2025 US CPI (approx., not in WB file)
FF = np.array([5.69, 3.52, 3.02, 4.20, 5.84, 5.30, 5.46, 5.35, 4.97, 6.24, 3.89, 1.67, 1.13, 1.35,
               3.21, 4.96, 5.02, 1.93, 0.16, 0.18, 0.10, 0.14, 0.11, 0.09, 0.13, 0.40, 1.00, 1.83,
               2.16, 0.38, 0.08, 1.68, 5.02, 5.14, 4.21])                    # FRED FEDFUNDS
JR = np.array([7.53, 4.66, 3.06, 2.20, 1.21, 0.47, 0.48, 0.37, 0.06, 0.11, 0.06, 0.00, 0.00, 0.00,
               0.00, 0.12, 0.47, 0.46, 0.11, 0.09, 0.08, 0.08, 0.07, 0.07, 0.07, -0.03, -0.05,
               -0.06, -0.05, -0.04, -0.02, -0.03, -0.03, 0.12, 0.47])          # FRED IRSTCI01JPM156N
JOR = np.array([1.40, 1.08, 0.76, 0.64, 0.63, 0.70, 0.72, 0.53, 0.48, 0.59, 0.59, 0.54, 0.64, 0.83,
                0.95, 1.06, 1.04, 0.88, 0.47, 0.52, 0.65, 0.80, 0.93, 1.09, 1.20, 1.36, 1.50, 1.61,
                1.60, 1.18, 1.13, 1.28, 1.31, 1.25, 1.22])   # 2020-25 JILPT; earlier from memory
DI = np.full(len(YRS), np.nan)                     # Tankan employment DI, all sizes/industries, Dec
for y, v in {1991: -36, 1992: -7, 1993: 12, 1994: 11, 1995: 12, 1996: 5, 1997: 5, 1998: 23,
             1999: 18, 2000: 9, 2001: 21, 2002: 14, 2003: 8, 2004: 0, 2005: -4, 2006: -10,
             2014: -15, 2015: -19, 2016: -21, 2017: -31, 2018: -35, 2019: -31, 2020: -10,
             2021: -21, 2022: -31, 2023: -35, 2024: -36, 2025: -38}.items():
    DI[YRS == y] = v
ok = ~np.isnan(DI)
cf = np.polyfit(JOR[ok], DI[ok], 1)                 # impute 2007-13 from job-openings ratio
DI_IMP = np.isnan(DI)
DI[DI_IMP] = np.polyval(cf, JOR[DI_IMP])
LAB = {'U': 3.5 - J0.U, 'N': 3.5 - J0.U, 'J': JOR - 1.0, 'D': -DI / 10.0}
JPY = J0.jpy.reindex(YRS).values.copy()
DE = 100 * np.r_[np.nan, np.diff(np.log(JPY))]
DI_FF = np.r_[np.nan, np.diff(FF - JR)]
PI, W, E, ADJ, ELB, PIS = J0.PI, J0.W, J0.E, J0.ADJ, J0.ELB, J0.PIS
T0 = J0.T0
# real exchange rate level (log %, relative), built from data
Q = np.zeros(len(YRS))
for t in range(1, len(YRS)):
    Q[t] = Q[t - 1] + DE[t] + PIUS[t] - PI[t]

NAMES = {v: ['lam', 'thN', 'thE', 'ko', 'kf', 'b', 'mu', 'chi', 'lw', 'tw', 'cw', 'phL',
             'beta', 'kq', 'qbar', 'rr', 'ls_pi', 'ls_w', 'ls_E', 'ls_e'] + ([] if v == 'N' else ['phpi'])
         for v in 'UNJD'}


def _lb(v, a, b):
    if not 0 < v < 1: return -inf
    return (a - 1) * log(v) + (b - 1) * log(1 - v) - (lgamma(a) + lgamma(b) - lgamma(a + b))


def _ln(v, m, s): return -0.5 * ((v - m) / s) ** 2


PRIOR = {'lam': (_lb, 2, 3), 'thN': (_lb, 2, 5), 'thE': (_lb, 1, 5), 'ko': (_ln, 0.01, 0.01),
         'kf': (_ln, 0.03, 0.03), 'b': (_ln, 0, 0.5), 'mu': (_ln, 0.3, 0.3), 'chi': (_ln, 0.1, 0.1),
         'lw': (_lb, 2, 3), 'tw': (_lb, 2, 5), 'cw': (_ln, 1.8, 0.5), 'phL': (_ln, 0.3, 0.3),
         'phpi': (_ln, 0.3, 0.3), 'beta': (_ln, 3.0, 3.0), 'kq': (_lb, 1, 9), 'qbar': (_ln, 0, 30),
         'rr': (_lb, 2, 2)}
for k in ['ls_pi', 'ls_w', 'ls_E', 'ls_e']:
    PRIOR[k] = (_ln, np.log(0.5) if k != 'ls_e' else np.log(8), 1.0)
INIT = {'lam': 0.35, 'thN': 0.4, 'thE': 0.1, 'ko': 0.008, 'kf': 0.015, 'b': -0.1, 'mu': 0.5,
        'chi': 0.1, 'lw': 0.7, 'tw': 0.3, 'cw': 1.8, 'phL': 0.2, 'phpi': 0.3, 'beta': 3.0,
        'kq': 0.1, 'qbar': 0.0, 'rr': 0.3, 'ls_pi': np.log(0.6), 'ls_w': np.log(0.3),
        'ls_E': np.log(0.2), 'ls_e': np.log(8)}


def logprior(th, var):
    lp = 0.0
    for n, v in zip(NAMES[var], th):
        f, a, b = PRIOR[n]
        lp += f(v, a, b)
        if lp == -inf: return -inf
    return lp


def x_step(p, t, x, om, pit, wt):
    th = p['thE'] if ELB[t] else p['thN']
    xn = x + p['lam'] * (pit - ADJ[t] - x) + p['chi'] * (wt - om) + th * (PIS[t] - x)
    omn = om + p['lw'] * (wt - om) + p['tw'] * (p['cw'] + x - om)
    return xn, omn


def run(th, var, cut, rng=None, H=0):
    """Deterministic filter through data to `cut` (returns loglik); if H>0 also simulate."""
    p = dict(zip(NAMES[var], th)); p.setdefault('phpi', 0.0)
    sp, sw, sE, se = (np.exp(p[k]) for k in ['ls_pi', 'ls_w', 'ls_E', 'ls_e'])
    L = LAB[var]
    x = np.mean(PI[T0 - 2:T0 + 1] - ADJ[T0 - 2:T0 + 1]); om = W[T0 - 1]
    xprev = x; r = 0.0; q = Q[T0 - 1]
    ll = 0.0; tc = list(YRS).index(cut)
    for t in range(T0, tc + 1):
        # exchange rate
        mde = p['beta'] * DI_FF[t] - p['kq'] * (q - p['qbar']) + p['rr'] * r
        ll += -0.5 * ((DE[t] - mde) / se) ** 2 - np.log(se)
        r = DE[t] - (p['beta'] * DI_FF[t] - p['kq'] * (q - p['qbar']))
        s = BR[t] + DE[t]
        # wage
        mw = om + p['phpi'] * (PI[t - 1] - ADJ[t - 1] - xprev) + p['phL'] * L[t]
        ll += -0.5 * ((W[t] - mw) / sw) ** 2 - np.log(sw)
        mpi = x + p['ko'] * s + p['kf'] * DE[t] + p['mu'] * (W[t] - om) + ADJ[t]
        ll += -0.5 * ((PI[t] - mpi) / sp) ** 2 - np.log(sp)
        xn, omn = x_step(p, t, x, om, PI[t], W[t])
        if not np.isnan(E[t]):
            ll += -0.5 * ((E[t] - xn - p['b']) / sE) ** 2 - np.log(sE)
        q = q + DE[t] + PIUS[t] - PI[t]
        xprev, x, om = x, xn, omn
    if H == 0:
        return ll
    out = np.full((H, 5), np.nan)                  # pi, w, E, de, x
    pi_prev = PI[tc]
    for h in range(H):
        t = tc + 1 + h
        if t >= len(YRS): break
        de = p['beta'] * DI_FF[t] - p['kq'] * (q - p['qbar']) + p['rr'] * r + se * np.sqrt(1 - 0) * rng.standard_normal()
        r = de - (p['beta'] * DI_FF[t] - p['kq'] * (q - p['qbar']))
        s = BR[t] + de
        wt = om + p['phpi'] * (pi_prev - ADJ[t - 1] - xprev) + p['phL'] * L[t] + sw * rng.standard_normal()
        pit = x + p['ko'] * s + p['kf'] * de + p['mu'] * (wt - om) + ADJ[t] + sp * rng.standard_normal()
        xn, omn = x_step(p, t, x, om, pit, wt)
        Et = xn + p['b'] + sE * rng.standard_normal()
        out[h] = [pit, wt, Et, de, xn]
        q = q + de + PIUS[t] - pit
        xprev, x, om, pi_prev = x, xn, omn, pit
    return ll, out


def logpost(th, var, cut):
    lp = logprior(th, var)
    if lp == -inf: return -inf
    ll = run(th, var, cut)
    return lp + ll if np.isfinite(ll) else -inf
