import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jp_model_v2 as M
import estimate as E
import bifurcation as B

plt.rcParams.update({'font.size': 9})
c1, c2 = np.load('chain1.npz'), np.load('chain2.npz')
burn = 3000
ch = np.vstack([c1['chain'][burn:], c2['chain'][burn:]])
names = E.NAMES
print('acceptance', c1['acc'], c2['acc'])


def rhat(a, b):
    n = len(a); W = 0.5 * (a.var(ddof=1) + b.var(ddof=1))
    Bv = n * np.var([a.mean(), b.mean()], ddof=1)
    return np.sqrt(((n - 1) / n * W + Bv / n) / W)


summ = {}
for j, n in enumerate(names):
    a, b = c1['chain'][burn:, j], c2['chain'][burn:, j]
    q = np.percentile(ch[:, j], [5, 50, 95])
    summ[n] = q
    print(f'{n:8s} median {q[1]: .4f}  90% [{q[0]: .4f}, {q[2]: .4f}]  Rhat {rhat(a, b):.3f}')
pmean = dict(zip(names, ch.mean(0)))

# ---------- Fig 1: priors vs posteriors ----------
labels = {'lam': 'λ 期待の学習速度', 'gam': 'γ 正規賃金の硬直性', 'psi': 'ψ 非正規への吸収率',
          'phi_age': 'φ_age 高齢化→TFP', 'phi_z': 'φ_z ゾンビ→TFP', 'glob': 'グローバル化物価下押し',
          'tau': 'τ QEの実効下限引下げ', 'theta': 'θ 2%目標の信認'}
fig, ax = plt.subplots(3, 3, figsize=(11, 7.5)); ax = ax.ravel()
for j, n in enumerate(names):
    ax[j].hist(ch[:, j], bins=40, density=True, color='C0', alpha=.6, label='posterior')
    lo, hi = np.percentile(ch[:, j], [0.5, 99.5]); span = hi - lo
    xs = np.linspace(lo - span, hi + span, 300)
    ax[j].plot(xs, E.PRIORS[n].pdf(xs), 'k--', lw=1, label='prior')
    ax[j].set_title(n); ax[j].set_yticks([])
ax[0].legend(fontsize=7)
fig.suptitle('Prior (dashed) vs posterior, 2 chains x 9000 draws after burn-in')
fig.tight_layout(); fig.savefig('fig1_posteriors.png', dpi=130)

# ---------- posterior predictive ----------
rng = np.random.default_rng(0)
idx = rng.choice(len(ch), 200, replace=False)
sims, cfs = [], []
zero = np.zeros(M.T)
for i in idx:
    p = dict(zip(names, ch[i]))
    sims.append(M.simulate(p))
    cfs.append(M.simulate(p, qe_path=np.where(M.YEARS >= 2013, 0.0, M.QE),
                          etf_path=np.where(M.YEARS >= 2013, 0.0, M.ETF), theta_on=zero))
Y = M.YEARS


def band(key, f, arr=None):
    arr = sims if arr is None else arr
    X = np.array([f(s[key]) if key else f(s) for s in arr])
    return np.percentile(X, [5, 50, 95], axis=0)


fig, ax = plt.subplots(2, 3, figsize=(12, 7)); ax = ax.ravel()
spec = [('Pi', lambda x: 100 * np.log(x), 'cpi', 'CPI inflation (%)'),
        ('u', lambda x: 100 * x, 'u', 'Unemployment (%)'),
        ('nonreg', lambda x: 100 * x, 'nonreg', 'Non-regular share (%)')]
for j, (k, f, ok, t) in enumerate(spec):
    lo, md, hi = band(k, f)
    ax[j].fill_between(Y, lo, hi, alpha=.3); ax[j].plot(Y, md, lw=1.8, label='model (posterior 5-50-95%)')
    ax[j].plot(M.OBS_YEARS, M.OBS[ok], 'k.-', lw=1, ms=3, label='data')
    ax[j].set_title(t)
ax[0].legend(fontsize=7)
for j, (k, f, t) in enumerate([('rf', lambda x: 100 * x, 'Natural rate r^f (%)'),
                               ('Pie', lambda x: 100 * np.log(x), 'Expected inflation (%)')]):
    lo, md, hi = band(k, f)
    ax[3 + j].fill_between(Y, lo, hi, alpha=.3); ax[3 + j].plot(Y, md, lw=1.8)
    ax[3 + j].axhline(0, color='k', lw=.6); ax[3 + j].set_title(t)
lo, md, hi = band(None, lambda s: 100 * (s['Y'] / s['Ybar'] - 1))
ax[5].fill_between(Y, lo, hi, alpha=.3); ax[5].plot(Y, md, lw=1.8); ax[5].set_title('Output gap (%)')
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig('fig2_posterior_predictive.png', dpi=130)

# ---------- QQE counterfactual ----------
d_pi = np.array([100 * np.log(s['Pi']) - 100 * np.log(c['Pi']) for s, c in zip(sims, cfs)])
d_y = np.array([100 * (s['Y'] / c['Y'] - 1) for s, c in zip(sims, cfs)])
sel = (Y >= 2013) & (Y <= 2020)
print('QQE effect 2013-2020: CPI pp median %.2f [%.2f, %.2f]; GDP %% median %.2f [%.2f, %.2f]'
      % tuple(np.r_[np.percentile(d_pi[:, sel].mean(1), [50, 5, 95]),
                     np.percentile(d_y[:, sel].mean(1), [50, 5, 95])]))
for k_, f_ in [('Pi', lambda x: 100*np.log(x)), ('u', lambda x: 100*x), ('nonreg', lambda x: 100*x)]:
    md_ = np.median([f_(s[k_]) for s in sims], axis=0)[5:]
    ok_ = {'Pi': 'cpi', 'u': 'u', 'nonreg': 'nonreg'}[k_]
    print('RMSE', k_, round(float(np.sqrt(np.mean((md_ - M.OBS[ok_])**2))), 2))
print('P(QQE switches regime: avg CPI effect 2013-20 > 1pp) = %.2f' % (d_pi[:, sel].mean(1) > 1.0).mean())
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, Dm, t in [(ax[0], d_pi, 'QQE effect on CPI inflation (pp)'), (ax[1], d_y, 'QQE effect on GDP level (%)')]:
    lo, md, hi = np.percentile(Dm, [5, 50, 95], axis=0)
    a.fill_between(Y, lo, hi, alpha=.3); a.plot(Y, md, lw=1.8)
    a.set_xlim(2010, 2025); a.axhline(0, color='k', lw=.6); a.set_title(t); a.grid(alpha=.3)
ax[0].axhspan(0.6, 0.7, xmin=0.2, xmax=0.73, color='C3', alpha=.25, label='BOJ Q-JEM estimate 2013-20')
ax[1].axhspan(0.9, 1.3, xmin=0.2, xmax=0.73, color='C3', alpha=.25)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig('fig4_qqe_counterfactual.png', dpi=130)

# ---------- Fig 3: dynamical-systems view ----------
gam, lam, tau, th = pmean['gam'], pmean['lam'], pmean['tau'], pmean['theta']
pols = [('no QE', 0, 0, 'k'), (f'QE only (tau={100*tau:.1f}%)', tau, 0, 'C0'),
        (f'credibility only (theta={th:.2f})', 0, th, 'C2'), ('QE + credibility', tau, th, 'C3')]
rfs = np.linspace(-0.035, 0.01, 46)
fig = plt.figure(figsize=(14, 8.6)); fig.subplots_adjust(hspace=0.45, wspace=0.3)
for j, (lab, tu, tt, col) in enumerate(pols):
    a = fig.add_subplot(2, 4, j + 1)
    for rf in rfs:
        for x, st in B.fixed_points(rf, gam, tu, lam, tt):
            a.plot(100 * rf, 100 * x, 'o' if st else 'x', color=col if st else 'grey', ms=3.5)
    a.set_title(lab, fontsize=9); a.set_ylim(-0.4, 2.3); a.grid(alpha=.3)
    a.set_xlabel('natural rate r^f (%)')
    if j == 0: a.set_ylabel('steady-state inflation (%)\n(o stable, x threshold)')
rf0 = -0.015
a = fig.add_subplot(2, 3, 4)
xs = np.linspace(np.log(0.96), np.log(1.05), 400)
for lab, tu, tt, col in pols:
    a.plot(100 * xs, [100 * (B.step(x, rf0, gam, tu, lam, tt) - x) for x in xs], color=col, label=lab, lw=1.3)
a.axhline(0, color='k', lw=.7); a.legend(fontsize=7); a.grid(alpha=.3)
a.set_xlabel('expected inflation (%)'); a.set_ylabel('change in expected inflation per year (pp)')
a.set_title(f'Phase line at r^f = {100*rf0:.1f}%', fontsize=9)
rg = np.linspace(-0.035, 0.01, 60); xg = np.linspace(np.log(0.965), np.log(1.04), 60)
sm = M.simulate(pmean)
for k_, (lab, tu, tt) in enumerate([('Basins: no QE', 0.0, 0.0), ('Basins: QE + credibility', tau, th)]):
    a = fig.add_subplot(2, 3, 5 + k_)
    Z = np.array([[100 * B.attractor(x, rf, gam, tu, lam, tt, n=150) for rf in rg] for x in xg])
    im = a.pcolormesh(100 * rg, 100 * xg, Z, cmap='coolwarm', shading='auto', vmin=-0.5, vmax=2.5)
    a.plot(100 * sm['rf'], 100 * np.log(sm['Pie']), 'k.-', lw=1, ms=3)
    for yr in [1990, 1997, 2008, 2013, 2019, 2022, 2025]:
        t = list(Y).index(yr)
        a.annotate(str(yr), (100 * sm['rf'][t], 100 * np.log(sm['Pie'][t])), fontsize=7)
    a.set_xlim(100 * rg[0], 100 * rg[-1]); a.set_ylim(100 * xg[0], 100 * xg[-1])
    a.set_xlabel('natural rate r^f (%)'); a.set_ylabel('expected inflation (%)')
    a.set_title(lab + ' (+ estimated path)', fontsize=9)
fig.colorbar(im, ax=fig.axes[-2:], label='long-run inflation (%)', shrink=0.8)
fig.savefig('fig3_dynamics.png', dpi=130, bbox_inches='tight')
np.savez('posterior_summary.npz', **{k: v for k, v in summ.items()})
print('done')
