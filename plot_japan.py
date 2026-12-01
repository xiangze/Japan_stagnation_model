import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japan_model as J
from score import crps

Y = J.YRS; fy = np.arange(2020, 2026)
obs = {'pi': J.PI, 'w': J.W, 'u': J.U, 'e': J.E}
col = {0: 'pi', 1: 'w', 2: 'u', 3: 'e'}
rows = []
fig, ax = plt.subplots(3, 3, figsize=(13, 9))
for j, var in enumerate('ABC'):
    for m, c in [(1, 'C0'), (2, 'C3')]:
        r = np.load(f'jp_M{m}{var}_2019.npz')
        S = r['sims']
        sc = {}
        for k, key in col.items():
            if var == 'A' and key == 'w': continue
            v = 0.0
            for h, y in enumerate(fy):
                o = obs[key][Y == y][0]
                if np.isnan(o): continue
                v += crps(S[:, h, k], o)
            sc[key] = v
        rows.append((var, m, sc))
        for i, (k, key, lab) in enumerate([(0, 'pi', 'CPI inflation'), (1, 'w', 'Shunto wage settlement'),
                                           (3, 'e', 'Tankan 5y expectation')]):
            a = ax[i, j]
            if var == 'A' and key == 'w':
                a.text(.5, .5, 'no wage block', ha='center', transform=a.transAxes); continue
            lo, md, hi = np.nanpercentile(S[:, :, k], [5, 50, 95], axis=0)
            a.fill_between(fy, lo, hi, color=c, alpha=.15)
            a.plot(fy, md, color=c, lw=1.6, label=f'M{m} ' + ('single' if m == 1 else 'two attractors'))
            if m == 1:
                sel = Y >= 2008
                a.plot(Y[sel], obs[key][sel], 'k.-', ms=3, lw=1, label='actual')
                a.axvline(2019.5, color='k', ls=':', lw=.6)
            a.set_title(f'{lab} — variant {var}', fontsize=9); a.grid(alpha=.3)
ax[0, 0].legend(fontsize=7)
for a in ax.ravel(): a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
fig.suptitle('Japan: estimated on 1993–2019, forecast 2020–25 from oil, yen, ELB path and demography only\n'
             'A: no wage block   B: wages with inertia   C: wages without inertia', fontsize=10)
fig.tight_layout(); fig.savefig('jp_oos.png', dpi=130)
print('CRPS 2020-25 (lower better)')
for var, m, sc in rows:
    print(var, f'M{m}', {k: round(v, 2) for k, v in sc.items()})

# ---------- full sample: demography posteriors + anchor path ----------
fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
dn = J.N[(Y >= 2010) & (Y <= 2019)].mean() - J.N[(Y >= 1991) & (Y <= 1995)].mean()
print('change in working-age growth 1991-95 -> 2010-19: %.2f pp' % dn)
for m, c in [(1, 'C0'), (2, 'C3')]:
    r = np.load(f'jp_M{m}B_2025.npz'); nm = list(r['names']); ch = r['ch']
    for i, (k, lab) in enumerate([('dp', 'CPI'), ('dw', 'wage settlement'), ('du', 'unemployment')]):
        v = ch[:, nm.index(k)]
        eff = v * dn                        # impact effect
        if k == 'du':
            lr = eff / (1 - ch[:, nm.index('rho')])
            print(f'   M{m} du long-run effect median {np.median(lr):+.2f}  90% [{np.percentile(lr,5):+.1f}, {np.percentile(lr,95):+.1f}]  rho median {np.median(ch[:, nm.index("rho")]):.3f}')
        ax[0, i].hist(np.clip(eff, -3, 3), bins=50, density=True, alpha=.45, color=c, label=f'M{m}')
        print(f'M{m} {k}: coef {np.median(v):.2f} [{np.percentile(v,5):.2f},{np.percentile(v,95):.2f}]  '
              f'effect of demographic shift {np.median(eff):+.2f} [{np.percentile(eff,5):+.2f},{np.percentile(eff,95):+.2f}] pp')
        ax[0, i].set_title(f'Demography effect on {lab} (pp, impact)\n(working-age growth {dn:+.1f}pp, 1990s→2010s)', fontsize=9)
    for i, k in enumerate(['dp', 'dw', 'du']):
        s0 = 1.0 if k == 'du' else 0.5
        xs = np.linspace(-3, 3, 200)
        if m == 1:
            pr = np.exp(-0.5 * (xs / (s0 * abs(dn))) ** 2) / (s0 * abs(dn) * 2.5066)
            ax[0, i].plot(xs, pr, 'k--', lw=1, label='prior')
    for i in range(3): ax[0, i].axvline(0, color='k', lw=.6); ax[0, i].grid(alpha=.3)
    xs = np.array([J.filter_states(ch[j], m, 'B')[0] for j in np.random.default_rng(0).choice(len(ch), 400)])
    lo, md, hi = np.percentile(xs, [5, 50, 95], axis=0)
    yy = Y[J.T0:] + 1
    ax[1, m - 1].fill_between(yy, lo, hi, color=c, alpha=.2)
    ax[1, m - 1].plot(yy, md, color=c, lw=1.8, label='estimated anchor x (next year)')
    b = np.median(ch[:, nm.index('b')])
    ax[1, m - 1].plot(Y + 1, J.E - b, 'ks', ms=4, label=f'Tankan 5y − bias ({b:.2f})')
    ax[1, m - 1].plot(Y, J.PI - J.ADJ, color='grey', lw=.8, label='CPI (adj.)')
    if m == 2:
        ps = ch[:, nm.index('pis')]
        ax[1, 1].axhspan(np.percentile(ps, 5), np.percentile(ps, 95), color='orange', alpha=.2,
                         label=f'threshold pi_s 90% ({np.median(ps):.2f})')
    ax[1, m - 1].set_title(f'Full sample (1993–2025), M{m} variant B', fontsize=9)
    ax[1, m - 1].legend(fontsize=7); ax[1, m - 1].grid(alpha=.3); ax[1, m - 1].axhline(0, color='k', lw=.5)
ax[0, 0].legend(fontsize=7)
r1, r2 = np.load('jp_M1B_2025.npz'), np.load('jp_M2B_2025.npz')
ax[1, 2].axis('off')
txt = ('Max log posterior (full sample)\n'
       f'  M1 single: {r1["lp"].max():.1f}\n  M2 two-attractor: {r2["lp"].max():.1f}\n\n'
       'Demography enters as working-age\npopulation growth n_t in CPI, wage\nand unemployment equations.')
ax[1, 2].text(0, .9, txt, va='top', fontsize=9)
fig.tight_layout(); fig.savefig('jp_fullsample.png', dpi=130)
print('done')
