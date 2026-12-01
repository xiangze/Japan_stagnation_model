import sys
import numpy as np
import emcee
import japan_v3 as M

var, cut = sys.argv[1], int(sys.argv[2])
nstep = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
nm = M.NAMES[var]
rng = np.random.default_rng(ord(var) + cut)
x0 = np.array([M.INIT[n] for n in nm])
nw = 2 * len(nm) + 4
P0 = x0 + 0.01 * rng.standard_normal((nw, len(nm)))
s = emcee.EnsembleSampler(nw, len(nm), M.logpost, args=(var, cut))
s.run_mcmc(P0, nstep, progress=False)
ch = s.get_chain(discard=nstep // 2, thin=10, flat=True)
lp = s.get_log_prob(discard=nstep // 2, thin=10, flat=True)
tau = np.nanmax(s.get_autocorr_time(discard=nstep // 2, quiet=True))
sims = np.zeros(1)
if cut < 2025:
    idx = rng.choice(len(ch), 3000)
    sims = np.array([M.run(ch[i], var, cut, rng, H=6)[1] for i in idx])
np.savez(f'v3_{var}_{cut}.npz', ch=ch, lp=lp, names=nm, sims=sims)
print(f'{var} cut{cut}: maxlp {lp.max():.1f} tau {tau:.0f} acc {s.acceptance_fraction.mean():.2f}')
for n, c in zip(nm, ch.T):
    print(f'  {n:6s} {np.median(c): .3f} [{np.percentile(c, 5): .3f}, {np.percentile(c, 95): .3f}]')
