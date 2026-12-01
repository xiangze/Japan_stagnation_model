"""Data for the country-hierarchical anchor model (11 countries, 1996-2019 training)."""
import numpy as np
from panel import build, C

pi, sh, elb, ps = build()
YRS = pi.index.values
T0 = list(YRS).index(1995)
CUT = 2019
TC = list(YRS).index(CUT)
PI = pi.values; SH = sh.fillna(0).values; ELB = elb.values; PS = ps.values
X0 = np.nanmean(PI[T0 - 3:T0 + 1], axis=0)
nC = len(C)
# oil exporters (net) among the 11: CAN, NOR, AUS  -> used only for interpretation
EXPORTER = np.array([c in ('CAN', 'NOR', 'AUS') for c in C])


def stan_data():
    t = slice(T0, TC + 1)
    P = PI[t].copy(); miss = np.isnan(P)
    P[miss] = 0.0
    return dict(T=P.shape[0], C=nC, pi=P, obs=(~miss).astype(int), s=SH[t], s_lag=SH[T0 - 1:TC],
                elb=ELB[t].astype(int), pistar=PS[t], x0=X0, x_init_pi=PI[T0 - 1 + 0],
                )
