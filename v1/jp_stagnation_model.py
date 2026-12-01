"""
Integrated dynamical model of Japan's long stagnation (1985-2025), annual.

Blocks (each taken from / inspired by a paper, then wired together):
  [EM]  Eggertsson & Mehrotra (2014, NBER w20574): OLG loan market ->
        natural rate  1+r^f = (1+b)/b * G * d_t / (1 - d_{t-1}/G)       (eq.11/29, detrended)
        AD            Y^d/Ybar = d_{t-1}/G + (1+b)/b * G * d_t * Pi^e/(1+i) + f_t
        wage norm     w_R = max(gam*w_R(-1)/Pi + (1-gam)*w*, w*)          (eq.22)
  [FVY] Fernandez-Villaverde, Ventura & Yao (2023): demographics enter via the
        working-age population (labour input), NOT as a TFP multiplier.
  [MMP] Maestas, Mullen & Powell (2023): aging lowers labour productivity
        -> ln A_t -= phi_age * dln(share 60+)
  [CHK] Caballero, Hoshi & Kashyap (2008): zombie share z lowers TFP;
        z accumulates under forbearance when output is below potential.
  [MN]  Malmendier & Nagel (2011) / adaptive learning: Pi^e updates with gain lam;
        credibility theta (QQE 2013) pulls Pi^e toward target.
  [Dual labour market] regular wage follows the EM norm (rigid); non-regular
        wage clears a market fed by women / elderly participation and by
        displaced regular-track workers (spillover psi). Real min-wage floor.
Demographic & policy paths are rough approximations of Japanese data.
"""
import numpy as np

YEARS = np.arange(1985, 2026)
T = len(YEARS)


def interp(points):
    ys, vs = zip(*sorted(points.items()))
    return np.interp(YEARS, ys, vs)


# ---------- exogenous paths (approximate, millions / shares) ----------
N_WA = interp({1985: 82.5, 1990: 85.9, 1995: 87.3, 2000: 86.2, 2005: 84.1,
               2010: 81.7, 2015: 77.3, 2020: 75.1, 2025: 73.5})          # 15-64
N_O = interp({1985: 12.5, 1990: 14.9, 1995: 18.3, 2000: 22.0, 2005: 25.7,
              2010: 29.5, 2015: 33.9, 2020: 36.0, 2025: 36.2})           # 65+
POP = interp({1985: 121.0, 1990: 123.6, 2000: 126.9, 2010: 128.1,
              2020: 126.1, 2025: 123.5})
S60 = interp({1985: 0.150, 1990: 0.173, 2000: 0.233, 2010: 0.310,
              2020: 0.346, 2025: 0.355})                                 # share 60+
N_M, N_F = 0.5 * N_WA, 0.5 * N_WA
# trend participation (reservation-wage / policy shifts: childcare, pension age)
EBAR_F = interp({1985: 0.56, 1990: 0.57, 2000: 0.60, 2012: 0.63, 2018: 0.71, 2025: 0.75})
EBAR_O = interp({1985: 0.25, 1990: 0.24, 2000: 0.22, 2012: 0.20, 2018: 0.24, 2025: 0.26})
E_M = interp({1985: 0.84, 2000: 0.85, 2012: 0.84, 2025: 0.87})
R_F = interp({1985: 0.20, 2013: 0.21, 2025: 0.27})          # women's regular-track share of N_F
SE = interp({1985: 14.8, 1990: 13.9, 2000: 11.3, 2010: 8.4, 2020: 6.7, 2025: 6.3})  # self-employed+family (flexible segment, not employees)
# credit capacity d (deleveraging after 1991; crunch 1997-98)
D = interp({1985: 0.331, 1990: 0.334, 1992: 0.329, 1995: 0.326, 1996: 0.327, 1998: 0.321,
            2002: 0.323, 2006: 0.326, 2008: 0.326, 2009: 0.322, 2012: 0.325, 2025: 0.326})
# fiscal / external demand impulse (share of potential)
F = interp({1985: 0, 1992: 0, 1993: 0.010, 1996: 0.012, 1997: -0.005, 1998: 0.012,
            2000: 0.015, 2003: 0.005, 2007: 0.0, 2008: -0.01, 2009: -0.015,
            2010: 0.005, 2013: 0.008, 2014: -0.006, 2016: 0.0, 2019: 0.0,
            2020: -0.02, 2021: 0.0, 2025: 0.0})
FORB = np.where(YEARS <= 2002, 1.0, 0.25)          # forbearance (Takenaka plan 2002)
THETA = np.where(YEARS >= 2013, 0.10, 0.0)         # credibility of 2% target
PISTAR = np.where(YEARS >= 2013, 1.02, 1.005)
U_COST = interp({1985: 0, 2021: 0, 2022: 0.025, 2023: 0.020, 2024: 0.012, 2025: 0.010})
U_COST[YEARS == 1997] += 0.012; U_COST[YEARS == 2014] += 0.020   # VAT hikes
U_COST[YEARS == 2019] += 0.004
U_COST += np.where((YEARS >= 1993) & (YEARS <= 2012), -0.0035, 0.0)   # globalisation/IT/strong yen
GA_CATCH = np.where(YEARS <= 1991, 0.012, 0.0)     # end of catch-up (exogenous)

BASE = dict(alpha=0.67, beta=0.967, gam=0.94, psi=0.45, lam=0.30,
            rho=0.5, mu=0.62, q=0.85, hN=0.6, epsF=0.6, epsO=0.5,
            phi_age=0.15, phi_z=0.6, kz=1.5, dz=0.08, gA=0.012,
            wmin_frac=0.60, phi_pi=1.5, u0=0.021,
            forb=FORB, theta=THETA, F=F, D=D)


# ---------- labour block ----------
def leff(LR, LN, p):
    return (p['mu'] * LR ** p['rho'] + (1 - p['mu']) * (p['q'] * p['hN'] * LN) ** p['rho']) ** (1 / p['rho'])


def mpl(LR, LN, A, p):
    L = leff(LR, LN, p)
    common = A * p['alpha'] * L ** (p['alpha'] - p['rho'])
    mR = common * p['mu'] * LR ** (p['rho'] - 1)
    mN = common * (1 - p['mu']) * (p['q'] * p['hN']) ** p['rho'] * LN ** (p['rho'] - 1)
    return mR, mN


def labour(t, A, wR, p, wN0, wmin):
    """Given real regular wage wR, clear the non-regular market."""
    LRbar = 0.88 * N_M[t] * E_M[t] + R_F[t] * N_F[t]
    pool_M = 0.12 * N_M[t] * E_M[t]

    def LR_of(LN):                       # regular demand at wage wR (capped by supply)
        lo, hi = 1e-3, LRbar
        if mpl(hi, LN, A, p)[0] >= wR:
            return hi
        for _ in range(50):
            m = 0.5 * (lo + hi)
            if mpl(m, LN, A, p)[0] > wR: lo = m
            else: hi = m
        return lo

    def supplyN(wN):
        rel = max(wN / wN0, 1e-3)
        sF = N_F[t] * min(0.95, EBAR_F[t] * rel ** p['epsF']) - R_F[t] * N_F[t]
        sO = N_O[t] * min(0.6, EBAR_O[t] * rel ** p['epsO'])
        return pool_M + max(sF, 0) + sO

    def excess(LN):
        LR = LR_of(LN)
        wN = mpl(LR, LN, A, p)[1]
        return supplyN(wN) + p['psi'] * (LRbar - LR) - LN, LR, wN

    lo, hi = 1.0, 60.0
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if excess(m)[0] > 0: lo = m
        else: hi = m
    LN = lo; _, LR, wN = excess(LN)
    unemp_extra = (1 - p['psi']) * (LRbar - LR)
    if wN < wmin:                        # min-wage floor binds -> non-regular unemployment
        sup = supplyN(wmin) + p['psi'] * (LRbar - LR)
        lo, hi = 1e-3, LN
        for _ in range(60):
            m = 0.5 * (lo + hi)
            if mpl(LR_of(m), m, A, p)[1] > wmin: lo = m
            else: hi = m
        LN = lo; LR = LR_of(LN); wN = wmin
        unemp_extra = sup - LN + (1 - p['psi']) * (LRbar - LR)
    Y = A * leff(LR, LN, p) ** p['alpha']
    LF = LR + LN + unemp_extra
    return dict(Y=Y, LR=LR, LN=LN, wN=wN, U=unemp_extra, LF=LF, LRbar=LRbar)


def flex_wR(t, A, p, LNprev):
    LRbar = 0.88 * N_M[t] * E_M[t] + R_F[t] * N_F[t]
    return mpl(LRbar, LNprev, A, p)[0]


# ---------- simulation ----------
def simulate(**over):
    p = dict(BASE); p.update(over)
    out = {k: np.zeros(T) for k in
           ['Pi', 'Pie', 'i', 'rf', 'Y', 'Ybar', 'u', 'nonreg', 'A', 'z', 'wR', 'wN',
            'hours', 'emp', 'LF']}
    A, z, Pie, LNprev = 1.0, 0.03, 1.02, 22.0
    rbar = 0.025
    wN0 = None; omega = None; Ybar_prev = None; G_hist = [1.035] * 3
    for t in range(T):
        # --- TFP: frontier + catch-up - aging - zombies ---
        if t > 0:
            A *= np.exp(p['gA'] + GA_CATCH[t]
                        - p['phi_age'] * (np.log(S60[t]) - np.log(S60[t - 1]))
                        - p['phi_z'] * (z - out['z'][t - 1]))
        out['z'][t] = z
        # --- potential (flexible regular wage) ---
        wstar = flex_wR(t, A, p, LNprev)
        if wN0 is None:
            wN0 = mpl(0.88 * N_M[0] * E_M[0] + R_F[0] * N_F[0], LNprev, A, p)[1]
            omega = wstar
        wmin = p['wmin_frac'] * wN0 * np.exp(0.006 * max(0, YEARS[t] - 2007))
        pot = labour(t, A, wstar, p, wN0, wmin)
        Ybar = pot['Y']
        if Ybar_prev is not None:
            G_hist.append(Ybar / Ybar_prev)
        G = np.mean(G_hist[-3:]); Ybar_prev = Ybar
        dprev = p['D'][t - 1] if t > 0 else p['D'][0]
        k = (1 + p['beta']) / p['beta']
        rf = k * G * p['D'][t] / (1 - dprev / G) - 1
        rbar = 0.75 * rbar + 0.25 * rf                      # CB learns r^f slowly
        istar = (1 + rbar) * PISTAR[t] - 1

        def solve(Pi):
            wR = max(p['gam'] * omega / Pi + (1 - p['gam']) * wstar, wstar)
            lab = labour(t, A, wR, p, wN0, wmin)
            onei = max(1.0, (1 + istar) * (Pi / PISTAR[t]) ** p['phi_pi'])
            Yd = Ybar * (dprev / G + k * G * p['D'][t] * Pie / onei + p['F'][t])
            return lab['Y'] - Yd, lab, wR, onei - 1, Yd

        lo, hi = 0.85, 1.15
        if solve(hi)[0] < 0: Pi = hi
        else:
            for _ in range(50):
                m = 0.5 * (lo + hi)
                if solve(m)[0] < 0: lo = m
                else: hi = m
            Pi = 0.5 * (lo + hi)
        _, lab, wR, i, Yd = solve(Pi)
        Pi_obs = Pi * np.exp(U_COST[t])
        # --- record ---
        o = out
        o['Pi'][t], o['Pie'][t], o['i'][t], o['rf'][t] = Pi_obs, Pie, i, rf
        o['Y'][t], o['Ybar'][t], o['A'][t] = lab['Y'], Ybar, A
        o['u'][t] = p['u0'] + lab['U'] / lab['LF']
        o['nonreg'][t] = (lab['LN'] - SE[t]) / (lab['LR'] + lab['LN'] - SE[t])
        o['wR'][t], o['wN'][t] = wR, lab['wN']
        o['emp'][t] = lab['LR'] + lab['LN']
        o['hours'][t] = lab['LR'] + p['hN'] * lab['LN']
        o['LF'][t] = lab['LF']
        # --- state updates ---
        omega = wR; LNprev = lab['LN']
        gap = lab['Y'] / Ybar - 1
        z = z + p['kz'] * p['forb'][t] * max(0.0, -gap) - p['dz'] * z * (1 - 0.7 * p['forb'][t])
        lp, lpe = np.log(Pi_obs), np.log(Pie)
        Pie = np.exp(p['theta'][t] * np.log(PISTAR[t]) + (1 - p['theta'][t]) * (lpe + p['lam'] * (lp - lpe)))
    return out


# ---------- approximate observed data for comparison ----------
OBS = {
    'cpi': interp({1985: 2.0, 1990: 3.1, 1992: 1.6, 1994: 0.6, 1996: 0.1, 1997: 1.8, 1998: 0.6,
                   1999: -0.3, 2001: -0.7, 2003: -0.3, 2005: -0.3, 2008: 1.4, 2009: -1.4,
                   2010: -0.7, 2012: 0.0, 2013: 0.4, 2014: 2.7, 2015: 0.8, 2016: -0.1,
                   2018: 1.0, 2020: 0.0, 2021: -0.2, 2022: 2.5, 2023: 3.2, 2024: 2.7, 2025: 3.0}),
    'u': interp({1985: 2.6, 1990: 2.1, 1995: 3.2, 1998: 4.1, 2002: 5.4, 2005: 4.4, 2007: 3.9,
                 2009: 5.1, 2010: 5.1, 2015: 3.4, 2019: 2.4, 2020: 2.8, 2025: 2.5}),
    'nonreg': interp({1985: 16.4, 1990: 20.2, 1995: 20.9, 2000: 26.0, 2005: 32.6, 2010: 34.4,
                      2015: 37.5, 2019: 38.3, 2025: 36.8}),
}


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    runs = {
        'baseline': simulate(),
        'no zombies (fast NPL cleanup)': simulate(forb=np.zeros(T)),
        'no 1997 tightening': simulate(F=np.where(YEARS == 1997, 0.012, F)),
        'psi=0.3 (weak non-regular absorption)': simulate(psi=0.3),
        'no aging drag on TFP': simulate(phi_age=0.0),
    }
    b = runs['baseline']
    wa = N_WA
    ypw = b['Y'] / b['emp']; ywa = b['Y'] / wa; yph = b['Y'] / b['hours']

    def g(x, a, c):
        ia, ic = np.where(YEARS == a)[0][0], np.where(YEARS == c)[0][0]
        return 100 * (np.log(x[ic]) - np.log(x[ia])) / (c - a)

    print('avg growth 1998-2019 (pct/yr): Y/working-age %.2f | Y/employed %.2f | Y/hour %.2f | Y %.2f'
          % (g(ywa, 1998, 2019), g(ypw, 1998, 2019), g(yph, 1998, 2019), g(b['Y'], 1998, 2019)))
    print('avg growth 2012-2019: Y/WA %.2f | Y/employed %.2f | emp/WA %.2f'
          % (g(ywa, 2012, 2019), g(ypw, 2012, 2019), g(b['emp'] / wa, 2012, 2019)))
    print('TFP growth 1985-91 %.2f, 1991-2000 %.2f, 2000-19 %.2f'
          % (g(b['A'], 1985, 1991), g(b['A'], 1991, 2000), g(b['A'], 2000, 2019)))
    for name, r in runs.items():
        sel = (YEARS >= 1995) & (YEARS <= 2012)
        print(f'{name:40s} mean infl95-12 {100*np.mean(np.log(r["Pi"][sel])):5.2f}%  '
              f'max u {100*r["u"].max():4.1f}%  Y2019/base {r["Y"][34]/b["Y"][34]:.3f}  '
              f'nonreg2019 {100*r["nonreg"][34]:.1f}%  min r^f {100*r["rf"].min():.1f}%')

    fig, ax = plt.subplots(3, 2, figsize=(11, 11))
    ax = ax.ravel()
    for name, r in runs.items():
        ls = '-' if name == 'baseline' else '--'
        lw = 2.2 if name == 'baseline' else 1.1
        ax[0].plot(YEARS, 100 * np.log(r['Pi']), ls, lw=lw, label=name)
        ax[1].plot(YEARS, 100 * r['u'], ls, lw=lw)
        ax[2].plot(YEARS, 100 * r['nonreg'], ls, lw=lw)
        ax[3].plot(YEARS, 100 * (r['Y'] / r['Ybar'] - 1), ls, lw=lw)
    ax[0].plot(YEARS, OBS['cpi'], 'k:', lw=2, label='data (approx.)')
    ax[1].plot(YEARS, OBS['u'], 'k:', lw=2)
    ax[2].plot(YEARS, OBS['nonreg'], 'k:', lw=2)
    ax[0].set_title('Inflation (%)'); ax[1].set_title('Unemployment rate (%)')
    ax[2].set_title('Non-regular share of employees (%)'); ax[3].set_title('Output gap (%)')
    ax[4].plot(YEARS, 100 * b['rf'], label='natural rate r^f (EM eq.)')
    ax[4].plot(YEARS, 100 * b['i'], label='policy rate')
    ax[4].plot(YEARS, 100 * np.log(b['Pie']), label='expected inflation')
    ax[4].set_title('Rates, baseline (%)'); ax[4].legend(fontsize=8)
    norm = lambda x: x / x[YEARS == 1998][0]
    ax[5].plot(YEARS, norm(ywa), label='Y / working-age pop')
    ax[5].plot(YEARS, norm(ypw), label='Y / employed')
    ax[5].plot(YEARS, norm(yph), label='Y / hour (efficiency)')
    ax[5].plot(YEARS, norm(b['A']), label='TFP A')
    ax[5].set_title('Productivity measures, baseline (1998=1)'); ax[5].legend(fontsize=8)
    ax[0].legend(fontsize=7)
    for a in ax: a.grid(alpha=.3); a.axvspan(1997, 1998, color='grey', alpha=.15)
    fig.tight_layout(); fig.savefig('/home/claude/jp_stagnation_sim.png', dpi=130)
    print('saved')
