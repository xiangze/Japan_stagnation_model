"""Japan annual model 1993-2025 with firms' expectations (Tankan), wages (shunto) and demography.

Observations
  pi_t  CPI inflation (World Bank), adjusted for VAT hikes / 2021 mobile-fee cut (approx.)
  w_t   spring wage settlement, major firms (MHLW 主要企業春季賃上げ率, incl. regular raise)
  e_t   Tankan firms' 5-year-ahead general-price expectation, Dec survey (2014-2025)
  u_t   unemployment rate
Exogenous inputs: s_t = %chg oil in yen, f_t = %chg JPY/USD, ELB_t, n_t = working-age pop growth
States: x_t price anchor, om_t wage anchor
  pi_t = x_t + ko s_t + kf f_t + mu (w_t - om_t) + dp n_t + adj_t + e
  w_t  = om_t + phu (ubar - u_t) + dw n_t + e
  u_t  = cu + rho u_{t-1} + du n_t + e
  e_t  = x_{t+1} + b + e
  om_{t+1} = om_t + lw (w_t - om_t) + tw (cw + x_t - om_t)       [variant B: wage inertia]
           = cw + x_{t+1}                                        [variant C: no inertia]
  x_{t+1}  = x_t + lam (pi_t - adj_t - x_t) + chi (w_t - om_t) + pull
     M1 pull = th_N (pi* - x) if not ELB else th_E (pi* - x)
     M2 pull = th_L (piL - x) if ELB and x < pis else th_N (pi* - x)
Variant A drops the wage block (mu = chi = 0, w not used).
"""
import numpy as np
from math import lgamma, log, inf
import pandas as pd
from panel import build

pi_all, sh_all, elb_all, _ = build()
fx = pd.read_csv('fx.csv'); fx['Y'] = fx.Date.str[:4].astype(int)
jpy = fx[fx.Country == 'Japan'].set_index('Y')['Value']

YRS = np.arange(1991, 2026)
PI = pi_all['JPN'].reindex(YRS).values
S = sh_all['JPN'].reindex(YRS).fillna(0).values
F = (100 * np.log(jpy).diff()).reindex(YRS).fillna(0).values
ELB = elb_all['JPN'].reindex(YRS).values
PIS = np.where(YRS < 2013, 1.0, 2.0)
ADJ = np.zeros(len(YRS))
for y, v in {1997: 1.1, 1998: 0.4, 2014: 1.5, 2015: 0.5, 2021: -0.75, 2022: -0.25}.items():
    ADJ[YRS == y] = v
W = np.array([5.65, 4.95, 3.89, 3.13, 2.83, 2.86, 2.90, 2.66, 2.21, 2.06, 2.01, 1.66, 1.63, 1.67,
              1.71, 1.79, 1.87, 1.99, 1.83, 1.82, 1.83, 1.78, 1.80, 2.19, 2.38, 2.14, 2.11, 2.26,
              2.18, 2.00, 1.86, 2.20, 3.60, 5.33, 5.52])                       # 1991-2025
U = np.array([2.1, 2.2, 2.5, 2.9, 3.2, 3.4, 3.4, 4.1, 4.7, 4.7, 5.0, 5.4, 5.3, 4.7, 4.4, 4.1, 3.9,
              4.0, 5.1, 5.1, 4.6, 4.3, 4.0, 3.6, 3.4, 3.1, 2.8, 2.4, 2.4, 2.8, 2.8, 2.6, 2.6, 2.5,
              2.5])
E = np.full(len(YRS), np.nan)
for y, v in zip(range(2014, 2026), [1.7, 1.4, 1.1, 1.1, 1.2, 1.1, 0.9, 1.3, 2.0, 2.1, 2.2, 2.4]):
    E[YRS == y] = v
NWA = np.interp(YRS, [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2025],
                [85.9, 87.3, 86.2, 84.1, 81.7, 77.3, 75.1, 73.5])
N = 100 * np.r_[np.nan, np.diff(np.log(NWA))]
N[0] = N[1]
T0 = list(YRS).index(1993)

BASE = ['lam', 'thN', 'ko', 'kf', 'dp', 'cu', 'rho', 'du', 'b',
        'ls_pi', 'ls_u', 'ls_e']
PULL = {1: ['thE'], 2: ['thL', 'pis', 'piL']}
WAGE = {'A': [], 'B': ['mu', 'chi', 'lw', 'tw', 'cw', 'phu', 'ubar', 'dw', 'ls_w'],
        'C': ['mu', 'chi', 'cw', 'phu', 'ubar', 'dw', 'ls_w']}


def names(model, var):
    return BASE + PULL[model] + WAGE[var]


def _lb(v, a, b):
    if not 0 < v < 1: return -inf
    return (a - 1) * log(v) + (b - 1) * log(1 - v) - (lgamma(a) + lgamma(b) - lgamma(a + b))


def _ln(v, m, s): return -0.5 * ((v - m) / s) ** 2


PRIOR = {'lam': lambda v: _lb(v, 2, 3), 'thN': lambda v: _lb(v, 2, 5), 'thE': lambda v: _lb(v, 1, 5),
         'thL': lambda v: _lb(v, 2, 5), 'pis': lambda v: 0.0 if -0.5 < v < 2.0 else -inf,
         'piL': lambda v: _ln(v, 0, 0.5), 'ko': lambda v: _ln(v, 0.01, 0.01),
         'kf': lambda v: _ln(v, 0.05, 0.05), 'dp': lambda v: _ln(v, 0, 0.5),
         'cu': lambda v: _ln(v, 0.5, 1.0), 'rho': lambda v: _lb(v, 8, 2), 'du': lambda v: _ln(v, 0, 1.0),
         'b': lambda v: _ln(v, 0, 0.5), 'mu': lambda v: _ln(v, 0.3, 0.3), 'chi': lambda v: _ln(v, 0.1, 0.1),
         'lw': lambda v: _lb(v, 2, 3), 'tw': lambda v: _lb(v, 2, 5), 'cw': lambda v: _ln(v, 1.8, 0.5),
         'phu': lambda v: _ln(v, 0.3, 0.3), 'ubar': lambda v: _ln(v, 3.5, 1.0),
         'dw': lambda v: _ln(v, 0, 0.5)}
for k in ['ls_pi', 'ls_u', 'ls_e', 'ls_w']:
    PRIOR[k] = lambda v: _ln(v, np.log(0.5), 1.0)


def step(p, t, x, om, pit, wt, model, var):
    """advance anchors from t to t+1 given realised (or simulated) pi_t, w_t."""
    gap = (wt - om) if var != 'A' else 0.0
    base = x + p['lam'] * (pit - ADJ[t] - x) + p.get('chi', 0.0) * gap
    if model == 1:
        th = p['thE'] if ELB[t] else p['thN']
        xn = base + th * (PIS[t] - x)
    else:
        if ELB[t] and x < p['pis']:
            xn = base + p['thL'] * (p['piL'] - x)
        else:
            xn = base + p['thN'] * (PIS[t] - x)
    if var == 'B':
        omn = om + p['lw'] * (wt - om) + p['tw'] * (p['cw'] + x - om)
    elif var == 'C':
        omn = p['cw'] + xn
    else:
        omn = 0.0
    return xn, omn


def means(p, t, x, om, ut, var):
    mw = om + p['phu'] * (p['ubar'] - ut) + p['dw'] * N[t] if var != 'A' else np.nan
    return mw


def loglik(th, model, var, cut):
    p = dict(zip(names(model, var), th))
    sp, su, se = np.exp(p['ls_pi']), np.exp(p['ls_u']), np.exp(p['ls_e'])
    sw = np.exp(p['ls_w']) if var != 'A' else 1.0
    x = np.mean(PI[T0 - 2:T0 + 1] - ADJ[T0 - 2:T0 + 1])
    om = W[T0 - 1] if var == 'B' else (p.get('cw', 0) + x)
    ll = 0.0
    tc = list(YRS).index(cut)
    for t in range(T0, tc + 1):
        # unemployment
        mu_u = p['cu'] + p['rho'] * U[t - 1] + p['du'] * N[t]
        ll += -0.5 * ((U[t] - mu_u) / su) ** 2 - np.log(su)
        if var != 'A':
            mw = means(p, t, x, om, U[t], var)
            ll += -0.5 * ((W[t] - mw) / sw) ** 2 - np.log(sw)
            gap = W[t] - om
        else:
            gap = 0.0
        mpi = x + p['ko'] * S[t] + p['kf'] * F[t] + p.get('mu', 0) * gap + p['dp'] * N[t] + ADJ[t]
        ll += -0.5 * ((PI[t] - mpi) / sp) ** 2 - np.log(sp)
        xn, omn = step(p, t, x, om, PI[t], W[t], model, var)
        if not np.isnan(E[t]):
            ll += -0.5 * ((E[t] - xn - p['b']) / se) ** 2 - np.log(se)
        x, om = xn, omn
    return ll


def logpost(th, model, var, cut):
    lp = 0.0
    for n, v in zip(names(model, var), th):
        lp += PRIOR[n](v)
        if lp == -inf: return -inf
    if model == 2 and not (-0.5 < th[names(model, var).index('pis')] < 2.0): return -inf
    ll = loglik(th, model, var, cut)
    return lp + ll if np.isfinite(ll) else -inf


INIT = {'lam': 0.35, 'thN': 0.4, 'thE': 0.1, 'thL': 0.3, 'pis': 0.9, 'piL': 0.0, 'ko': 0.01,
        'kf': 0.03, 'dp': 0.0, 'cu': 0.3, 'rho': 0.9, 'du': 0.0, 'b': 0.5, 'mu': 0.2, 'chi': 0.1,
        'lw': 0.4, 'tw': 0.2, 'cw': 1.8, 'phu': 0.3, 'ubar': 3.5, 'dw': 0.0,
        'ls_pi': np.log(0.6), 'ls_u': np.log(0.3), 'ls_e': np.log(0.2), 'ls_w': np.log(0.3)}


def simulate(th, model, var, cut, rng, H=6):
    """filter through data up to cut, then simulate cut+1..cut+H with exogenous inputs only."""
    p = dict(zip(names(model, var), th))
    sp, su, se = np.exp(p['ls_pi']), np.exp(p['ls_u']), np.exp(p['ls_e'])
    sw = np.exp(p['ls_w']) if var != 'A' else 1.0
    x = np.mean(PI[T0 - 2:T0 + 1] - ADJ[T0 - 2:T0 + 1])
    om = W[T0 - 1] if var == 'B' else (p.get('cw', 0) + x)
    tc = list(YRS).index(cut)
    for t in range(T0, tc + 1):
        x, om = step(p, t, x, om, PI[t], W[t], model, var)
    out = np.full((H, 5), np.nan)            # pi, w, u, e, x
    ut = U[tc]
    for h in range(H):
        t = tc + 1 + h
        if t >= len(YRS): break
        ut = p['cu'] + p['rho'] * ut + p['du'] * N[t] + su * rng.standard_normal()
        if var != 'A':
            wt = means(p, t, x, om, ut, var) + sw * rng.standard_normal(); gap = wt - om
        else:
            wt = np.nan; gap = 0.0
        pit = (x + p['ko'] * S[t] + p['kf'] * F[t] + p.get('mu', 0) * gap + p['dp'] * N[t]
               + ADJ[t] + sp * rng.standard_normal())
        xn, omn = step(p, t, x, om, pit, wt if var != 'A' else 0.0, model, var)
        et = xn + p['b'] + se * rng.standard_normal()
        out[h] = [pit, wt, ut, et, xn]
        x, om = xn, omn
    return out


def filter_states(th, model, var):
    """anchor path using all observed data (for plotting full-sample estimates)."""
    p = dict(zip(names(model, var), th))
    x = np.mean(PI[T0 - 2:T0 + 1] - ADJ[T0 - 2:T0 + 1])
    om = W[T0 - 1] if var == 'B' else (p.get('cw', 0) + x)
    xs, oms = [], []
    for t in range(T0, len(YRS)):
        x, om = step(p, t, x, om, PI[t], W[t], model, var)
        xs.append(x); oms.append(om)
    return np.array(xs), np.array(oms)
