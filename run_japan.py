import sys
import numpy as np
import emcee
import japan_model as J

model, var, cut = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
nstep = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
nm = J.names(model, var)
rng = np.random.default_rng(model * 10 + ord(var))
x0 = np.array([J.INIT[n] for n in nm])
nw = max(40, 2 * len(nm) + 2)
P0 = x0 + 0.01 * rng.standard_normal((nw, len(nm)))
s = emcee.EnsembleSampler(nw, len(nm), J.logpost, args=(model, var, cut))
s.run_mcmc(P0, nstep, progress=False)
ch = s.get_chain(discard=nstep // 2, thin=10, flat=True)
lp = s.get_log_prob(discard=nstep // 2, thin=10, flat=True)
try: tau = np.nanmax(s.get_autocorr_time(discard=nstep // 2, quiet=True))
except Exception: tau = np.nan
sims = None
if cut < 2025:
    idx = rng.choice(len(ch), 3000)
    sims = np.array([J.simulate(ch[i], model, var, cut, rng) for i in idx])
np.savez(f'jp_M{model}{var}_{cut}.npz', ch=ch, lp=lp, names=nm, sims=sims if sims is not None else np.zeros(1))
print(f'M{model}{var} cut{cut}: maxlp {lp.max():.1f} tau {tau:.0f} acc {s.acceptance_fraction.mean():.2f}')
for n, c in zip(nm, ch.T):
    print(f'  {n:6s} {np.median(c): .3f} [{np.percentile(c, 5): .3f}, {np.percentile(c, 95): .3f}]')
