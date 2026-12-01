"""Bayesian estimation of jp_model_v2 by adaptive random-walk Metropolis.
Likelihood: Gaussian AR(1) measurement errors (rho=0.7) on annual CPI inflation,
unemployment and non-regular share (1990-2025) + the 1998-2019 growth of GDP per
working-age adult. Usage: python3 estimate.py SEED NITER OUTFILE
"""
import sys
import numpy as np
from scipy import stats
import jp_model_v2 as M

NAMES = ['lam', 'gam', 'psi', 'phi_age', 'phi_z', 'glob', 'tau', 'theta', 'snorm']
PRIORS = {
    'lam': stats.beta(2, 5),
    'gam': stats.beta(30, 2.5),
    'psi': stats.beta(2, 2),
    'phi_age': stats.truncnorm(-0.2 / 0.15, np.inf, loc=0.2, scale=0.15),
    'phi_z': stats.gamma(4, scale=0.15),
    'glob': stats.norm(-0.003, 0.003),
    'tau': stats.truncnorm(-0.008 / 0.005, np.inf, loc=0.008, scale=0.005),
    'theta': stats.beta(1.5, 10),
    'snorm': stats.beta(5, 5),
}
BOUNDS = {'gam': (0.5, 0.995), 'lam': (0.01, 0.99), 'psi': (0.01, 0.99), 'theta': (0.0, 0.9), 'snorm': (0.0, 0.95)}
SIG = dict(cpi=0.9, u=0.6, nonreg=2.5)
RHO = 0.7
SIG_G = 0.25


def ar1_ll(e, s, r=RHO):
    ll = stats.norm.logpdf(e[0], 0, s)
    ll += stats.norm.logpdf(e[1:] - r * e[:-1], 0, s * np.sqrt(1 - r * r)).sum()
    return ll


def log_prior(th):
    lp = 0.0
    for n, v in zip(NAMES, th):
        lo, hi = BOUNDS.get(n, (-np.inf, np.inf))
        if not (lo < v < hi): return -np.inf
        lp += PRIORS[n].logpdf(v)
    return lp


def log_lik(th):
    try:
        o = M.simulate(dict(zip(NAMES, th)))
    except Exception:
        return -np.inf
    m = M.moments(o)
    ll = sum(ar1_ll(m[k] - M.OBS[k], SIG[k]) for k in SIG)
    ll += stats.norm.logpdf(m['ywa_g_98_19'] - M.OBS['ywa_g_98_19'], 0, SIG_G)
    return ll if np.isfinite(ll) else -np.inf


def log_post(th):
    lp = log_prior(th)
    return lp + log_lik(th) if np.isfinite(lp) else -np.inf


def run(seed, niter, init=None, C0=None):
    rng = np.random.default_rng(seed)
    x = np.array([0.30, 0.94, 0.45, 0.15, 0.6, -0.0035, 0.008, 0.10, 0.5]) if init is None else init.copy()
    x = x * (1 + 0.05 * rng.standard_normal(len(x)))
    scale0 = np.array([0.05, 0.01, 0.08, 0.05, 0.1, 0.001, 0.002, 0.03, 0.05])
    lpx = log_post(x)
    while not np.isfinite(lpx):
        x = x * (1 + 0.02 * rng.standard_normal(len(x))); lpx = log_post(x)
    chain = np.zeros((niter, len(x))); lps = np.zeros(niter); acc = 0
    d = len(x); sd = 2.38 ** 2 / d
    for it in range(niter):
        if it < 400 and C0 is None:
            prop = x + scale0 * rng.standard_normal(d) * 0.5
        elif it < 400:
            prop = rng.multivariate_normal(x, C0 * sd)
        else:
            C = np.cov(chain[max(0, it - 4000):it].T) * sd + 1e-10 * np.eye(d)
            prop = rng.multivariate_normal(x, C)
        lpp = log_post(prop)
        if np.log(rng.random()) < lpp - lpx:
            x, lpx = prop, lpp; acc += 1
        chain[it], lps[it] = x, lpx
        if it % 250 == 0:
            print(seed, it, round(acc / (it + 1), 3), round(lpx, 2), flush=True)
    return chain, lps, acc / niter


if __name__ == '__main__':
    seed, niter, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    init = C0 = None
    if len(sys.argv) > 4:
        prev = np.vstack([np.load(f)['chain'][1500:] for f in sys.argv[4].split(',')])
        rng0 = np.random.default_rng(seed + 100)
        init = prev[rng0.integers(len(prev))]; C0 = np.cov(prev.T)
    ch, lp, ar = run(seed, niter, init, C0)
    np.savez(out, chain=ch, lp=lp, acc=ar, names=NAMES)
    print('done', out, ar)
