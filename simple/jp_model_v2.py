"""
v2: fast solver (Brent) + QE channels + estimable parameters.

QE channels added to the EM aggregate-demand block:
  (a) portfolio-balance / term-premium: QE lowers the effective lower bound
        1 + i_eff = max(1 - tau*QE_t, Taylor)   (shadow-rate view, Wu-Xia 2016)
      (cf. Gertler-Karadi 2011; Chen-Curdia-Ferrero 2012; Vayanos-Vila 2021)
  (b) signalling / credibility: Pi^e is pulled toward the 2% target with weight theta
      (Eggertsson-Woodford 2003: QE works mainly through expectations)
  (c) equity (ETF) purchases: raise collateral -> credit capacity d_t += eta * ETF_t
      (Charoenwong-Morck-Wiwattanakantang 2021 find small real effects -> small eta)
"""
import numpy as np
from scipy.optimize import brentq
import jp_stagnation_model as v1

YEARS, T = v1.YEARS, v1.T
N_M, N_F, N_O, N_WA = v1.N_M, v1.N_F, v1.N_O, v1.N_WA
S60, EBAR_F, EBAR_O, E_M, R_F, SE = v1.S60, v1.EBAR_F, v1.EBAR_O, v1.E_M, v1.R_F, v1.SE
F, D0, FORB, GA_CATCH = v1.F, v1.D, v1.FORB, v1.GA_CATCH
GLOB_IND = ((YEARS >= 1993) & (YEARS <= 2012)).astype(float)
U_BASE = v1.U_COST - (-0.0035) * GLOB_IND          # cost-push without globalisation term
PISTAR = v1.PISTAR
# QE intensity paths (0..1): 2001-06 quantitative easing (small), 2010 CME, 2013- QQE
QE = v1.interp({1985: 0, 2000: 0, 2001: 0.25, 2006: 0.25, 2007: 0, 2009: 0, 2010: 0.3,
                2012: 0.4, 2013: 1.0, 2016: 1.0, 2017: 0.9, 2023: 0.8, 2024: 0.5, 2025: 0.3})
ETF = v1.interp({1985: 0, 2010: 0, 2011: 0.1, 2013: 0.3, 2016: 0.8, 2020: 1.0, 2021: 0.6,
                 2024: 0.0, 2025: 0.0})
QQE_ON = (YEARS >= 2013).astype(float)
# Watanabe price-freeze norm: share s of prices stuck at 0% (1998-2021), norm breaks after 2022
NORM = v1.interp({1985: 0.0, 1995: 0.0, 1998: 1.0, 2021: 1.0, 2023: 0.4, 2025: 0.3})

BASE = dict(alpha=0.67, beta=0.967, gam=0.94, psi=0.45, lam=0.30, rho=0.5, mu=0.62,
            q=0.85, hN=0.6, epsF=0.6, epsO=0.5, phi_age=0.15, phi_z=0.6, kz=1.5,
            dz=0.08, gA=0.012, wmin_frac=0.60, phi_pi=1.5, u0=0.021,
            glob=-0.0035, tau=0.0, theta=0.10, eta=0.0, snorm=0.0)


def _leff(LR, LN, p):
    return (p['mu'] * LR ** p['rho'] + (1 - p['mu']) * (p['q'] * p['hN'] * LN) ** p['rho']) ** (1 / p['rho'])


def _mpl(LR, LN, A, p):
    L = _leff(LR, LN, p)
    c = A * p['alpha'] * L ** (p['alpha'] - p['rho'])
    return (c * p['mu'] * LR ** (p['rho'] - 1),
            c * (1 - p['mu']) * (p['q'] * p['hN']) ** p['rho'] * LN ** (p['rho'] - 1))


def _LRbar(t):
    return 0.88 * N_M[t] * E_M[t] + R_F[t] * N_F[t]


def labour(t, A, wR, p, wN0, wmin):
    LRbar = _LRbar(t); pool_M = 0.12 * N_M[t] * E_M[t]

    def LR_of(LN):
        if _mpl(LRbar, LN, A, p)[0] >= wR:
            return LRbar
        return brentq(lambda x: _mpl(x, LN, A, p)[0] - wR, 1e-4, LRbar, xtol=1e-6)

    def supplyN(wN):
        rel = max(wN / wN0, 1e-3)
        sF = N_F[t] * min(0.95, EBAR_F[t] * rel ** p['epsF']) - R_F[t] * N_F[t]
        sO = N_O[t] * min(0.6, EBAR_O[t] * rel ** p['epsO'])
        return pool_M + max(sF, 0.0) + sO

    def excess(LN):
        LR = LR_of(LN); wN = _mpl(LR, LN, A, p)[1]
        return supplyN(wN) + p['psi'] * (LRbar - LR) - LN

    LN = brentq(excess, 0.5, 80.0, xtol=1e-6)
    LR = LR_of(LN); wN = _mpl(LR, LN, A, p)[1]
    U = (1 - p['psi']) * (LRbar - LR)
    if wN < wmin:
        sup = supplyN(wmin) + p['psi'] * (LRbar - LR)
        g = lambda x: _mpl(LR_of(x), x, A, p)[1] - wmin
        LN = brentq(g, 1e-3, LN, xtol=1e-6) if g(1e-3) > 0 else 1e-3
        LR = LR_of(LN); wN = wmin
        U = sup - LN + (1 - p['psi']) * (LRbar - LR)
    Y = A * _leff(LR, LN, p) ** p['alpha']
    return Y, LR, LN, wN, U, LR + LN + U


def simulate(p_over=None, qe_path=None, etf_path=None, theta_on=None, forb=None, F_path=None):
    p = dict(BASE)
    if p_over: p.update(p_over)
    qe = QE if qe_path is None else qe_path
    etf = ETF if etf_path is None else etf_path
    thon = QQE_ON if theta_on is None else theta_on
    fb = FORB if forb is None else forb
    Fp = F if F_path is None else F_path
    ucost = U_BASE + p['glob'] * GLOB_IND
    D = D0 + p['eta'] * etf
    out = {k: np.zeros(T) for k in ['Pi', 'Pie', 'i', 'rf', 'Y', 'Ybar', 'u', 'nonreg', 'A',
                                    'emp', 'hours', 'wR', 'wN']}
    A, z, Pie, LNprev, rbar = 1.0, 0.03, 1.02, 22.0, 0.025
    wN0 = omega = Ybar_prev = None; G_hist = [1.035] * 3; zprev = z
    k = (1 + p['beta']) / p['beta']
    for t in range(T):
        if t > 0:
            A *= np.exp(p['gA'] + GA_CATCH[t] - p['phi_age'] * np.log(S60[t] / S60[t - 1])
                        - p['phi_z'] * (z - zprev))
        zprev = z
        wstar = _mpl(_LRbar(t), LNprev, A, p)[0]
        if wN0 is None:
            wN0 = _mpl(_LRbar(0), LNprev, A, p)[1]; omega = wstar
        wmin = p['wmin_frac'] * wN0 * np.exp(0.006 * max(0, YEARS[t] - 2007))
        Ybar = labour(t, A, wstar, p, wN0, wmin)[0]
        if Ybar_prev is not None: G_hist.append(Ybar / Ybar_prev)
        G = np.mean(G_hist[-3:]); Ybar_prev = Ybar
        dprev = D[t - 1] if t > 0 else D[0]
        rf = k * G * D[t] / (1 - dprev / G) - 1
        rbar = 0.75 * rbar + 0.25 * rf
        istar = (1 + rbar) * PISTAR[t] - 1
        one_m_tau = 1 - p['tau'] * qe[t]

        def resid(Pi):
            wR = max(p['gam'] * omega / Pi + (1 - p['gam']) * wstar, wstar)
            lab = labour(t, A, wR, p, wN0, wmin)
            onei = max(one_m_tau, (1 + istar) * (Pi / PISTAR[t]) ** p['phi_pi'])
            Yd = Ybar * (dprev / G + k * G * D[t] * Pie / onei + Fp[t])
            return lab[0] - Yd, lab, wR, max(onei - 1, 0.0)

        lo, hi = 0.80, 1.20
        if resid(hi)[0] < 0: Pi = hi
        elif resid(lo)[0] > 0: Pi = lo
        else: Pi = brentq(lambda x: resid(x)[0], lo, hi, xtol=1e-7)
        _, lab, wR, i = resid(Pi)
        Y, LR, LN, wN, U, LF = lab
        Pi_obs = np.exp((1 - p['snorm'] * NORM[t]) * np.log(Pi) + ucost[t])
        o = out
        o['Pi'][t], o['Pie'][t], o['i'][t], o['rf'][t] = Pi_obs, Pie, i, rf
        o['Y'][t], o['Ybar'][t], o['A'][t] = Y, Ybar, A
        o['u'][t] = p['u0'] + U / LF
        o['nonreg'][t] = (LN - SE[t]) / (LR + LN - SE[t])
        o['emp'][t], o['hours'][t] = LR + LN, LR + p['hN'] * LN
        o['wR'][t], o['wN'][t] = wR, wN
        omega = wR; LNprev = LN
        gap = Y / Ybar - 1
        z = z + p['kz'] * fb[t] * max(0.0, -gap) - p['dz'] * z * (1 - 0.7 * fb[t])
        th = p['theta'] * thon[t]
        lp, lpe = np.log(Pi_obs), np.log(Pie)
        Pie = np.exp(th * np.log(PISTAR[t]) + (1 - th) * (lpe + p['lam'] * (lp - lpe)))
    return out


# ---------- observed data (annual, approximate; from official stats, rounded) ----------
_cpi = [3.1, 3.3, 1.7, 1.3, 0.7, -0.1, 0.1, 1.8, 0.6, -0.3, -0.7, -0.7, -0.9, -0.3, 0.0,
        -0.3, 0.3, 0.0, 1.4, -1.4, -0.7, -0.3, 0.0, 0.4, 2.7, 0.8, -0.1, 0.5, 1.0, 0.5,
        0.0, -0.2, 2.5, 3.2, 2.7, 3.0]                                      # 1990-2025
_u = [2.1, 2.1, 2.2, 2.5, 2.9, 3.2, 3.4, 3.4, 4.1, 4.7, 4.7, 5.0, 5.4, 5.3, 4.7, 4.4, 4.1,
      3.9, 4.0, 5.1, 5.1, 4.6, 4.3, 4.0, 3.6, 3.4, 3.1, 2.8, 2.4, 2.4, 2.8, 2.8, 2.6, 2.6,
      2.5, 2.5]
OBS_YEARS = np.arange(1990, 2026)
OBS = dict(cpi=np.array(_cpi), u=np.array(_u),
           nonreg=v1.interp({1985: 16.4, 1990: 20.2, 1995: 20.9, 2000: 26.0, 2005: 32.6,
                             2010: 34.4, 2015: 37.5, 2019: 38.3, 2020: 37.2, 2025: 36.8})[5:],
           ywa_g_98_19=1.32)                         # Fernandez-Villaverde et al. (2023)


def moments(o):
    sl = slice(5, T)                                 # 1990-2025
    ywa = o['Y'] / N_WA
    i98, i19 = 13, 34
    g = 100 * np.log(ywa[i19] / ywa[i98]) / 21
    return dict(cpi=100 * np.log(o['Pi'][sl]), u=100 * o['u'][sl],
                nonreg=100 * o['nonreg'][sl], ywa_g_98_19=g)


if __name__ == '__main__':
    import time
    t0 = time.time(); o = simulate(); print('sim time', time.time() - t0)
    m = moments(o)
    print('cpi mean 95-12', m['cpi'][5:23].mean(), 'u max', m['u'].max(), 'g', m['ywa_g_98_19'])
    o2 = simulate({'tau': 0.01})
    print('tau=1%: cpi mean 13-19', moments(o2)['cpi'][23:30].mean(), 'vs', m['cpi'][23:30].mean())
