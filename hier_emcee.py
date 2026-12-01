"""Country-hierarchical single-attractor anchor model, sampled with emcee.

  pi_ct = x_ct + kap_c s_ct + k2 s_c,t-1 + sig_c e
  x_c,t+1 = x_ct + lam_c (pi_ct - x_ct) + th_c,N/E (pi*_ct - x_ct)
Hierarchy (non-centred):  kap_c = mu_k + tau_k z_kc ;  logit lam_c = mu_l + tau_l z_lc ;
  logit thN_c = mu_t + tau_t z_tc ;  log sig_c = mu_s + tau_s z_sc ;  thE common.
"""
import sys, time
import numpy as np
import emcee
from hier_common import PI, SH, ELB, PS, X0, T0, TC, nC

NH = ['mu_k', 'ltau_k', 'mu_l', 'ltau_l', 'mu_t', 'ltau_t', 'mu_s', 'ltau_s', 'k2', 'lthE']
D = len(NH) + 4 * nC


def unpack(th):
    h = dict(zip(NH, th[:len(NH)]))
    z = th[len(NH):].reshape(4, nC)
    kap = h['mu_k'] + np.exp(h['ltau_k']) * z[0]
    lam = 1 / (1 + np.exp(-(h['mu_l'] + np.exp(h['ltau_l']) * z[1])))
    thN = 1 / (1 + np.exp(-(h['mu_t'] + np.exp(h['ltau_t']) * z[2])))
    sig = np.exp(h['mu_s'] + np.exp(h['ltau_s']) * z[3])
    thE = 1 / (1 + np.exp(-h['lthE']))
    return h, z, kap, lam, thN, sig, thE


def logpost(th):
    h, z, kap, lam, thN, sig, thE = unpack(th)
    lp = -0.5 * (z ** 2).sum()
    lp += -0.5 * ((h['mu_k'] - 0.02) / 0.02) ** 2 - 0.5 * (h['mu_l'] / 1.5) ** 2 \
          - 0.5 * ((h['mu_t'] + 1) / 1.5) ** 2 - 0.5 * (h['mu_s'] / 1.0) ** 2 \
          - 0.5 * ((h['k2'] - 0.01) / 0.02) ** 2 - 0.5 * ((h['lthE'] + 2) / 1.5) ** 2
    # half-normal priors on tau (in log space incl. Jacobian)
    for k, sc in [('ltau_k', 0.02), ('ltau_l', 1.0), ('ltau_t', 1.0), ('ltau_s', 0.5)]:
        tau = np.exp(h[k]); lp += -0.5 * (tau / sc) ** 2 + h[k]
    x = X0 + lam * (PI[T0] - X0) + np.where(ELB[T0] == 1, thE, thN) * (PS[T0] - X0)
    ll = 0.0
    for t in range(T0 + 1, TC + 1):
        mu = x + kap * SH[t] + h['k2'] * SH[t - 1]
        ok = ~np.isnan(PI[t])
        zz = (PI[t][ok] - mu[ok]) / sig[ok]
        ll += (-0.5 * zz * zz - np.log(sig[ok])).sum()
        obs = np.where(ok, PI[t], mu)
        x = x + lam * (obs - x) + np.where(ELB[t] == 1, thE, thN) * (PS[t] - x)
    return lp + ll


if __name__ == '__main__':
    nstep = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    rng = np.random.default_rng(0)
    x0 = np.r_[0.02, np.log(0.01), -0.5, np.log(0.5), -1.0, np.log(0.5), 0.0, np.log(0.3), 0.01, -2.0,
               np.zeros(4 * nC)]
    nw = 2 * D + 2
    P0 = x0 + 0.05 * rng.standard_normal((nw, D))
    t0 = time.time()
    s = emcee.EnsembleSampler(nw, D, logpost)
    s.run_mcmc(P0, nstep, progress=False)
    el = time.time() - t0
    tau = s.get_autocorr_time(discard=nstep // 2, quiet=True)
    ch = s.get_chain(discard=nstep // 2)                       # (steps, walkers, D)
    # split-Rhat across two halves of the walker ensemble
    a, b = ch[:, :nw // 2].reshape(-1, D), ch[:, nw // 2:].reshape(-1, D)
    n = len(a); W = 0.5 * (a.var(0) + b.var(0)); Bv = n * np.var([a.mean(0), b.mean(0)], axis=0, ddof=1)
    rhat = np.sqrt(((n - 1) / n * W + Bv / n) / W)
    flat = ch.reshape(-1, D)[::10]
    np.savez('hier_emcee.npz', chain=flat, tau=tau, rhat=rhat, names=NH, secs=el, nw=nw, nstep=nstep)
    print(f'emcee: D={D} walkers={nw} steps={nstep} time {el:.0f}s  acc {s.acceptance_fraction.mean():.2f}')
    print(f'autocorr tau: median {np.median(tau):.0f}, max {np.max(tau):.0f};  N/50 = {nstep/50:.0f}')
    print(f'split-Rhat: max {np.max(rhat):.3f}, share >1.05: {(rhat > 1.05).mean():.2f}')
    for j, nmh in enumerate(NH):
        print(f'  {nmh:7s} {np.median(flat[:, j]): .3f} [{np.percentile(flat[:, j], 5): .3f}, {np.percentile(flat[:, j], 95): .3f}] Rhat {rhat[j]:.3f}')
