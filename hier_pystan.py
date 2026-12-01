"""Fit the hierarchical model with PyStan 3 (NUTS) and compare with emcee."""
import time
import numpy as np
import stan
from hier_common import PI, SH, ELB, PS, X0, T0, TC, nC

# Stan loop: t=1 is year 1995 (initial update, no likelihood), t>=2 are 1996..2019
sl = slice(T0, TC + 1)
P = PI[sl].copy(); obs = (~np.isnan(P)).astype(int); P[np.isnan(P)] = 0.0
data = dict(T=P.shape[0], C=nC, pi=P, obs=obs, s=SH[sl], s_lag=SH[T0 - 1:TC],
            elb=ELB[sl].astype(int), pistar=PS[sl], x0=X0)
code = open('hier.stan').read()
t0 = time.time()
post = stan.build(code, data=data, random_seed=1)
tb = time.time() - t0
t0 = time.time()
fit = post.sample(num_chains=4, num_warmup=1000, num_samples=1000)
ts = time.time() - t0
df = fit.to_frame()
names = ['mu_k', 'tau_k', 'mu_l', 'tau_l', 'mu_t', 'tau_t', 'mu_s', 'tau_s', 'k2', 'thE']
np.savez('hier_stan.npz', **{n: df[n].values for n in names},
         kap=np.array([df[f'kap.{c+1}'].values for c in range(nC)]),
         lam=np.array([df[f'lam.{c+1}'].values for c in range(nC)]),
         thN=np.array([df[f'thN.{c+1}'].values for c in range(nC)]),
         div=df['divergent__'].values, tb=tb, ts=ts)


def rhat_ess(v, nch=4):
    x = v.reshape(nch, -1); n = x.shape[1]
    h = np.concatenate([x[:, :n // 2], x[:, n // 2:]]); m, n2 = h.shape
    W = h.var(1, ddof=1).mean(); B = n2 * h.mean(1).var(ddof=1)
    return np.sqrt(((n2 - 1) / n2 * W + B / n2) / W)


print(f'PyStan: build {tb:.0f}s, sampling {ts:.0f}s, divergences {int(df["divergent__"].sum())}')
for n in names:
    v = df[n].values
    print(f'  {n:6s} {np.median(v): .3f} [{np.percentile(v,5): .3f}, {np.percentile(v,95): .3f}]  Rhat {rhat_ess(v):.3f}')
