import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from panel import C
import hier_emcee as H
e = np.load('hier_emcee.npz'); s = np.load('hier_stan.npz')
ch = e['chain']
kap_e = np.array([H.unpack(t)[2] for t in ch[::5]])
fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
y = np.arange(len(C))
for off, (k, col, lab) in enumerate([(kap_e.T, 'C0', 'emcee'), (s['kap'], 'C3', 'PyStan NUTS')]):
    md = np.median(k, 1); lo, hi = np.percentile(k, [5, 95], 1)
    ax[0].errorbar(md, y + 0.15 * (off * 2 - 1), xerr=[md - lo, hi - md], fmt='o', color=col, ms=4, label=lab, capsize=2)
ax[0].set_yticks(y); ax[0].set_yticklabels(C); ax[0].invert_yaxis()
ax[0].axvline(np.median(s['mu_k']), color='k', ls=':', lw=.8)
ax[0].set_title('Oil pass-through kappa_c (pp per 1% oil, local currency)\nCAN, NOR, AUS = oil exporters', fontsize=9); ax[0].legend(fontsize=8)
tau_e = np.exp(ch[:, 1]); 
ax[1].hist(tau_e, bins=60, density=True, alpha=.5, label='emcee'); ax[1].hist(s['tau_k'], bins=60, density=True, alpha=.5, color='C3', label='Stan')
ax[1].set_title('Between-country s.d. of kappa (tau_k)', fontsize=9); ax[1].legend(fontsize=8)
# funnel: z_k[JPN] vs log tau_k
zj = ch[:, 10 + 0]
ax[2].scatter(ch[:, 1], zj, s=2, alpha=.3)
ax[2].set_xlabel('log tau_k'); ax[2].set_ylabel('z_k (Japan)')
ax[2].set_title(f'emcee: autocorr time {np.median(e["tau"]):.0f}-{np.max(e["tau"]):.0f} steps, {float(e["secs"]):.0f}s\n'
                f'Stan NUTS: build {float(s["tb"]):.0f}s + sample {float(s["ts"]):.0f}s, {int(s["div"].sum())} divergences', fontsize=9)
fig.tight_layout(); fig.savefig('hier_compare.png', dpi=130); print('ok')
