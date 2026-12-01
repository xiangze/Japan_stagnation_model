import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import japan_v3 as M
from score import crps

Y = M.YRS; fy = np.arange(2020, 2026)
OBS = [M.PI, M.W, M.E, M.DE]
LAB = ['CPI inflation (%)', 'Shunto wage settlement (%)', 'Tankan 5y expectation (%)', 'Yen depreciation vs USD (%)']
VN = {'N': 'no indexation (unemployment)', 'U': 'indexation + unemployment',
      'J': 'indexation + job-openings ratio', 'D': 'indexation + Tankan employment DI'}
cols = {'N': 'C7', 'U': 'C0', 'J': 'C2', 'D': 'C3'}
fig, ax = plt.subplots(2, 2, figsize=(12, 8)); ax = ax.ravel()
print('CRPS 2020-25 (lower = better);  coverage of 2023-25 shunto by 90% band')
for v in 'NUJD':
    r = np.load(f'v3_{v}_2019.npz'); S = r['sims']
    sc = []
    for k in range(4):
        tot = 0.0
        for h, y in enumerate(fy):
            o = OBS[k][Y == y][0]
            if not np.isnan(o): tot += crps(S[:, h, k], o)
        sc.append(tot)
        lo, md, hi = np.nanpercentile(S[:, :, k], [5, 50, 95], axis=0)
        ax[k].fill_between(fy, lo, hi, color=cols[v], alpha=.10)
        ax[k].plot(fy, md, color=cols[v], lw=1.8, label=VN[v])
    lo, hi = np.nanpercentile(S[:, 3:6, 1], [5, 95], axis=0)
    cov = [(l <= o <= h) for l, h, o in zip(lo, hi, M.W[-3:])]
    print(f'  {v}: pi {sc[0]:.2f}  w {sc[1]:.2f}  E {sc[2]:.2f}  de {sc[3]:.1f}   shunto 2023-25 inside 90%: {cov}'
          f'  median w 2023-25 {np.round(np.median(S[:, 3:6, 1], 0), 2)}')
for k in range(4):
    sel = Y >= 2010
    ax[k].plot(Y[sel], OBS[k][sel], 'k.-', ms=4, lw=1.2, label='actual')
    ax[k].axvline(2019.5, color='k', ls=':', lw=.6); ax[k].set_title(LAB[k], fontsize=10); ax[k].grid(alpha=.3)
ax[1].legend(fontsize=7, loc='upper left')
fig.suptitle('Japan v3: estimated 1993–2019; forecast 2020–25 given oil (USD), US & BOJ policy rates,\n'
             'US CPI and the labour-tightness indicator — yen and oil-in-yen are endogenous', fontsize=10)
fig.tight_layout(); fig.savefig('v3_oos.png', dpi=130)

# full-sample key coefficients
print('\nFull sample 1993-2025: key coefficients (median [90%])')
rows = ['beta', 'kq', 'kf', 'ko', 'phpi', 'phL', 'mu', 'lw', 'lam']
for v in 'NUJD':
    r = np.load(f'v3_{v}_2025.npz'); nm = list(r['names']); ch = r['ch']
    s = f'  {v} maxlp {r["lp"].max():6.1f} '
    for k in rows:
        if k in nm:
            c = ch[:, nm.index(k)]
            s += f'| {k} {np.median(c):.2f} [{np.percentile(c,5):.2f},{np.percentile(c,95):.2f}] '
    print(s)
