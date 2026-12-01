"""Robust predictive scores from saved simulations: CRPS (lower=better) and
Gaussian-approx log score (higher=better), by country and window."""
import sys
import numpy as np
from panel import build, C

pi, *_ = build()
YRS = pi.index.values


def crps(samples, y):
    s = np.sort(samples); n = len(s)
    return np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, ::max(1, n // 400)])) if False else \
        np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2


def scores(fn, cut, windows):
    r = np.load(fn)
    out = {}
    for m in (1, 2):
        S = r[f'sims{m}']
        for wname, (a, b) in windows.items():
            cr = np.zeros(len(C)); gl = np.zeros(len(C))
            for h in range(S.shape[1]):
                y = cut + 1 + h
                if not (a <= y <= b): continue
                t = list(YRS).index(y)
                for c in range(len(C)):
                    obs = pi.values[t, c]
                    if np.isnan(obs): continue
                    x = S[:, h, c]
                    cr[c] += crps(x, obs)
                    mu, sd = x.mean(), x.std()
                    gl[c] += -0.5 * ((obs - mu) / sd) ** 2 - np.log(sd) - 0.919
            out[(m, wname)] = (cr, gl)
    return out


if __name__ == '__main__':
    fn, cut = sys.argv[1], int(sys.argv[2])
    W = {'all': (cut + 1, cut + 6), 'late': (cut + 5, cut + 6)}
    o = scores(fn, cut, W)
    for w in W:
        c1, g1 = o[(1, w)]; c2, g2 = o[(2, w)]
        print(f'== {fn} window {w} {W[w]}:  CRPS M1 {c1.sum():.2f}  M2 {c2.sum():.2f} | GaussLS M1 {g1.sum():.1f} M2 {g2.sum():.1f}')
        print('   CRPS diff M2-M1 (neg = M2 better): ' + '  '.join(f'{n} {d:+.2f}' for n, d in zip(C, c2 - c1)))
