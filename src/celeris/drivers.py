"""Workstream 3 - demand drivers.

* Lead/lag scan: correlation between 3-month changes of each family's
  deseasonalised demand index and 3-month changes of each macro indicator,
  at lags 0..12 months (macro leading demand).
* Stability: the same scan in two sub-periods (2021-2023 vs 2024-2026).
* EV shift: demand share of ICE / EV / Universal SKUs vs EV_Adoption_Index.
* A per-origin macro-driver regression used as a model feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .demand import MONTHS, T_HIST
from .features import MACRO_COLS

# Driver spec chosen from the lead/lag scan (see outputs/macro_leadlag.csv)
DRIVER_SPEC = {
    "Electrical Assemblies": [("New_Vehicle_Orders_Index", 3), ("ISM_Manufacturing_PMI", 4)],
    "Hydraulic Systems": [("New_Vehicle_Orders_Index", 3), ("ISM_Manufacturing_PMI", 1)],
    "Precision Machined Parts": [("New_Vehicle_Orders_Index", 3), ("Auto_Production_YoY_Pct", 2)],
    "Powertrain Components": [("New_Vehicle_Orders_Index", 4), ("Auto_Production_YoY_Pct", 3)],
    "Brake & Safety Systems": [("Auto_Production_YoY_Pct", 2)],
    "Chassis & Structural": [("Auto_Production_YoY_Pct", 2)],
    "Thermal Management": [("Auto_Production_YoY_Pct", 2), ("New_Vehicle_Orders_Index", 3)],
}


def family_index(P, dem, excl, T=None):
    """Deseasonalised log demand index per family on a fixed panel (no MEA, full-history SKUs)."""
    T = T_HIST - 1 if T is None else T
    A = P.attrs
    full = (P.first == 0) & (A.Region != "Middle East & Africa").values & (A.Lifecycle_Status == "Active").values
    fams = sorted(A.Product_Family.unique())
    d = np.where(excl, np.nan, dem)[:, : T + 1]
    fam = pd.DataFrame({f: np.nansum(np.nan_to_num(d[full & (A.Product_Family == f).values]), 0)
                        for f in fams}, index=MONTHS[: T + 1])
    lf = np.log(fam.replace(0, np.nan))
    mo = lf.index.str[5:]
    ds = lf - lf.groupby(mo).transform("mean")
    return ds.rolling(3, center=True, min_periods=2).mean()


def leadlag(P, dem, excl, macro, start="2021-01", end=None, step=3):
    ds = family_index(P, dem, excl)
    m = macro.set_index("Date")[MACRO_COLS]
    d = ds.diff(step)
    md = m.diff(step)
    rows = []
    for f in ds.columns:
        for c in MACRO_COLS:
            for L in range(0, 13):
                x = md[c].shift(L).reindex(d.index)
                z = pd.concat([d[f], x], axis=1)
                z = z[(z.index >= start) & ((z.index <= end) if end else True)].dropna()
                rows.append(dict(family=f, indicator=c, lag=L, corr=float(z.corr().iloc[0, 1]), n=len(z)))
    return pd.DataFrame(rows)


def best_leads(ll):
    i = ll.groupby(["family", "indicator"])["corr"].apply(lambda s: s.abs().idxmax())
    return ll.loc[i.values].sort_values(["family", "corr"], key=lambda s: s if s.name != "corr" else -s.abs())


def stability(P, dem, excl, macro):
    a = best_leads(leadlag(P, dem, excl, macro, "2021-01", "2023-12")).assign(period="2021-2023")
    b = best_leads(leadlag(P, dem, excl, macro, "2024-01", None)).assign(period="2024-2026")
    return pd.concat([a, b])


def ev_shift(P, dem, macro):
    A = P.attrs
    out = []
    for pt in ["ICE", "EV", "Universal"]:
        out.append(pd.Series(np.nansum(dem[(A.Powertrain_Application == pt).values], 0), index=MONTHS[:T_HIST], name=pt))
    df = pd.concat(out, axis=1)
    share = df.div(df.sum(1), axis=0)
    share["EV_Adoption_Index"] = macro.set_index("Date").EV_Adoption_Index.reindex(share.index).values
    share.index.name = "Date"
    return share.reset_index()


def macro_ratio_feature(P, dem, excl, macro, T, fit_start="2021-01"):
    """Expected family demand ratio (target month vs last-12-month avg) from a per-origin
    linear fit of the family index on its lead indicators. Returns array (n_fam_codes, n_months)."""
    ds = family_index(P, dem, excl, T)
    m = macro.set_index("Date")[MACRO_COLS].reindex(MONTHS).ffill()
    out = {}
    for f, spec in DRIVER_SPEC.items():
        X = pd.concat([m[c].shift(L).rename(f"{c}_{L}") for c, L in spec], axis=1)
        yv = ds[f] if f in ds else None
        if yv is None:
            continue
        idx = [x for x in yv.index if x >= fit_start]
        Z = pd.concat([yv.loc[idx], X.loc[idx]], axis=1).dropna()
        if len(Z) < 12:
            out[f] = np.ones(len(MONTHS))
            continue
        Xm = np.c_[np.ones(len(Z)), Z.iloc[:, 1:].values]
        lam = 1.0
        beta = np.linalg.solve(Xm.T @ Xm + lam * np.diag([0] + [1] * (Xm.shape[1] - 1)), Xm.T @ Z.iloc[:, 0].values)
        pred = np.c_[np.ones(len(X)), X.values] @ beta
        pred = pd.Series(pred, index=MONTHS).ffill().bfill().values
        base = pred[max(0, T - 11): T + 1].mean()
        out[f] = np.exp(np.clip(pred - base, -0.5, 0.5))
    return out
