"""Build annual panel 1991-2025: CPI inflation, Brent oil in local currency, ELB indicator.
Sources: World Bank CPI inflation via github.com/datasets/inflation;
Brent annual via github.com/datasets/oil-prices; FX (FRED H.10) via github.com/datasets/exchange-rates.
ELB years (policy rate at/near effective lower bound, <=~0.5%) are coded by hand from
central-bank policy histories (approximate)."""
import numpy as np
import pandas as pd

YRS = np.arange(1991, 2026)
C = ['JPN', 'USA', 'EMU', 'CHE', 'SWE', 'CAN', 'DNK', 'KOR', 'AUS', 'NZL', 'NOR']
FXNAME = {'JPN': 'Japan', 'EMU': 'Euro', 'CHE': 'Switzerland', 'SWE': 'Sweden', 'CAN': 'Canada',
          'DNK': 'Denmark', 'KOR': 'South Korea', 'AUS': 'Australia', 'NZL': 'New Zealand',
          'NOR': 'Norway'}
USD_PER = set()                              # all series in file are local currency per USD


def yrs(*ranges):
    s = set()
    for a, b in ranges: s |= set(range(a, b + 1))
    return s


ELB = {'JPN': yrs((1996, 2024)), 'USA': yrs((2009, 2015), (2020, 2021)),
       'EMU': yrs((2014, 2021)), 'CHE': yrs((2009, 2022), (2025, 2025)),
       'SWE': yrs((2009, 2009), (2014, 2021)), 'CAN': yrs((2009, 2010), (2020, 2021)),
       'DNK': yrs((2012, 2022)), 'KOR': set(), 'AUS': yrs((2020, 2021)),
       'NZL': yrs((2020, 2021)), 'NOR': yrs((2020, 2021))}
PISTAR = {c: 2.0 for c in C}; PISTAR['CHE'] = 1.0


def build():
    inf = pd.read_csv('infl.csv')
    br = pd.read_csv('brent.csv'); br['Y'] = br.Date.str[:4].astype(int)
    brent = br.set_index('Y')['Price']
    fx = pd.read_csv('fx.csv'); fx['Y'] = fx.Date.str[:4].astype(int)

    def lc_per_usd(name):
        s = fx[fx.Country == name].set_index('Y')['Value']
        return 1 / s if name in USD_PER else s

    dkk = lc_per_usd('Denmark')
    pi = pd.DataFrame(index=YRS, columns=C, dtype=float)
    oil = pd.DataFrame(index=YRS, columns=C, dtype=float)
    elb = pd.DataFrame(0, index=YRS, columns=C)
    pistar = pd.DataFrame(index=YRS, columns=C, dtype=float)
    for c in C:
        s = inf[inf['Country Code'] == c].set_index('Year')['Inflation']
        pi[c] = s.reindex(YRS)
        if c == 'USA':
            f = pd.Series(1.0, index=YRS)
        elif c == 'EMU':      # pre-1999: DKK (pegged to DEM) scaled to EUR
            e = lc_per_usd('Euro').reindex(YRS)
            f = e.fillna(dkk.reindex(YRS) / 7.45)
        else:
            f = lc_per_usd(FXNAME[c]).reindex(YRS)
        oil[c] = brent.reindex(YRS) * f
        elb[c] = [1 if y in ELB[c] else 0 for y in YRS]
        pistar[c] = PISTAR[c]
    pistar.loc[YRS < 2013, 'JPN'] = 1.0
    shock = 100 * np.log(oil).diff()           # % change of oil in local currency
    return pi, shock, elb, pistar


if __name__ == '__main__':
    pi, sh, elb, ps = build()
    print(pi.loc[2018:].round(1)); print(sh.loc[2019:].round(0))
    print('missing pi:', pi.isna().sum().to_dict()); print('missing shock:', sh.loc[1992:].isna().sum().to_dict())
