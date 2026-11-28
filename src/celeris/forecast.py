"""Workstream 4 - forecasting.

Models
  * Baselines: seasonal naive (same month last year), 12-month moving average,
    SBA (Syntetos-Boylan, intermittent demand).
  * Main model: global LightGBM, direct multi-horizon (h = 1..19), L1 objective on
    demand scaled by each series' recent level -> optimises WAPE directly.
    P10 / P90 from quantile LightGBM models.
  * Business rules on top: lifecycle (launch / EOL / successor cannibalisation),
    lost accounts, and known customer events in the forecast window.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .demand import MONTHS, MIDX, T_HIST
from .features import FeatureBuilder, CAT_COLS

LGB_PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=0, seed=7)


# ----------------------------------------------------------------- training data
def training_frame(fb: FeatureBuilder, origins, max_t, horizons=range(1, C.HORIZON + 1)):
    parts = []
    for T in origins:
        st = fb.origin_stats(T)
        active = np.flatnonzero((fb.first <= T - 3) & (fb.P.row[:, max(0, T - 11):T + 1].any(1)))
        hs = [h for h in horizons if T + h <= max_t]
        if not hs:
            continue
        df = fb.rows(T, hs, active, st)
        y = fb.y[df.pair.values, df.t.values]
        df["y"] = y
        df = df[~np.isnan(y)]
        # don't teach the model on rows that rules will handle
        lost = st["lost"][df.pair.values]
        df = df[~lost & (df.to_eol >= 0)]
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["target"] = df.y / df.scale
    df["w"] = df.scale
    return df


def fit(df, cols, objective="l1", alpha=None, rounds=600):
    p = dict(LGB_PARAMS, objective=objective)
    if alpha is not None:
        p["alpha"] = alpha
    ds = lgb.Dataset(df[cols], df.target, weight=df.w, categorical_feature=CAT_COLS, free_raw_data=True)
    return lgb.train(p, ds, num_boost_round=rounds)


# ----------------------------------------------------------------- baselines
def baseline_seasonal_naive(fb, T, pairs, h):
    t = T + h
    for k in (12, 24, 36):
        if t - k <= T:
            v = fb.dem[pairs, t - k]
            break
    lvl = np.nanmean(fb.dem[pairs, max(0, T - 11):T + 1], 1)
    return np.where(np.isnan(v), lvl, v)


def baseline_ma12(fb, T, pairs, h):
    return np.nanmean(fb.dem[pairs, max(0, T - 11):T + 1], 1)


def baseline_sba(fb, T, pairs, h, alpha=0.1):
    """Syntetos-Boylan approximation of Croston's method on the last 36 months."""
    out = np.zeros(len(pairs))
    for j, i in enumerate(pairs):
        v = fb.dem[i, max(0, T - 35):T + 1]
        v = v[~np.isnan(v)]
        nz = np.flatnonzero(v > 0)
        if len(nz) == 0:
            continue
        z, p_, q = v[nz[0]], 1.0, 1
        for x in v[nz[0] + 1:]:
            if x > 0:
                z = alpha * x + (1 - alpha) * z
                p_ = alpha * q + (1 - alpha) * p_
                q = 1
            else:
                q += 1
        out[j] = (1 - alpha / 2) * z / p_
    return out


# ----------------------------------------------------------------- rules
def lifecycle_tables(P):
    A = P.attrs
    succ = A[A.Replaces_SKU.fillna("") != ""][["SKU_ID", "Replaces_SKU", "Launch_Date"]].drop_duplicates()
    return succ


def apply_rules(fb, T, df, pred, cols=("p10", "p50", "p90"), factors=None, st=None):
    """Post-model business rules. `df` holds pair/t; `pred` is dict of arrays."""
    factors = factors or {}
    P = fb.P
    A = P.attrs
    pairs, t = df.pair.values, df.t.values
    out = {k: pred[k].copy() for k in cols}
    reason = np.array([""] * len(df), dtype=object)

    def setv(mask, val, why):
        for k in cols:
            out[k][mask] = val if np.isscalar(val) else val[mask]
        reason[mask] = np.where(reason[mask] == "", why, reason[mask] + "; " + why)

    eol = fb.eol[pairs]
    setv(t > eol, 0.0, "after EOL")
    setv(t < fb.launch[pairs], 0.0, "before launch")
    if st is not None:
        setv(st["lost"][pairs], 0.0, "lost account")
    # predecessor cannibalisation between successor launch and EOL
    ov = factors.get("overlap", 0.6)
    for _, r in lifecycle_tables(P).iterrows():
        L = MIDX.get(r.Launch_Date)
        if L is None:
            continue
        m = (A.SKU_ID.values[pairs] == r.Replaces_SKU) & (t >= L) & (t <= eol)
        for k in cols:
            out[k][m] *= ov
        reason[m] = np.where(reason[m] == "", f"successor {r.SKU_ID} launched", reason[m])
    # Orion Driveline North America retooling shutdown Jul-Aug 2027 (EV-062)
    f = factors.get("customer_event", 0.25)
    m = ((A.Customer_Name.values[pairs] == "Orion Driveline") & (A.Region.values[pairs] == "North America")
         & np.isin(t, [MIDX.get("2027-07", -1), MIDX.get("2027-08", -1)]))
    for k in cols:
        out[k][m] *= f
    reason[m] = np.where(reason[m] == "", "Orion NA retooling (EV-062)", reason[m])
    return out, reason


def new_launch_forecast(fb, T, df, pred, factors, cols=("p10", "p50", "p90")):
    """Pairs with no history (planned launches): predecessor level x ratio x ramp curve."""
    P, A = fb.P, fb.P.attrs
    st = factors["ramp"]  # dict: k -> share of mature level
    ratio = factors.get("succ_ratio", 1.0)
    pairs, t = df.pair.values, df.t.values
    for sku in A.loc[A.SKU_ID.isin(A.loc[A.Replaces_SKU.fillna("") != "", "SKU_ID"]), "SKU_ID"].unique():
        rowsA = A.index[A.SKU_ID == sku]
        if P.row[rowsA].any():
            continue  # already has history
        pred_sku = A.loc[rowsA[0], "Replaces_SKU"]
        L = MIDX[A.loc[rowsA[0], "Launch_Date"]]
        pidx = A.index[A.SKU_ID == pred_sku]
        pred_lvl = np.nansum([np.nanmean(fb.dem[i, max(0, T - 11):T + 1]) for i in pidx])
        per_region = ratio * pred_lvl / len(rowsA)
        for i in rowsA:
            m = pairs == i
            k = t[m] - L
            ramp = np.array([st.get(int(x), 1.0) if x >= 0 else 0.0 for x in k])
            base = per_region * ramp
            pred["p50"][m] = base
            pred["p10"][m] = base * 0.45
            pred["p90"][m] = base * 1.7
    return pred


def estimate_factors(fb, T=None):
    """Learn rule parameters from history (successor ramp, overlap, customer-event impact).

    Only months <= T are used, so the backtest can re-estimate the factors at each
    origin without seeing the evaluation window (T=None -> all history)."""
    P, A = fb.P, fb.P.attrs
    T = T_HIST - 1 if T is None else T
    ramps, ratios, overlaps = [], [], []
    for _, r in lifecycle_tables(P).iterrows():
        L = MIDX.get(r.Launch_Date)
        if L is None or L > T + 1 - 18:
            continue
        new = A.index[A.SKU_ID == r.SKU_ID]
        old = A.index[A.SKU_ID == r.Replaces_SKU]
        nv = np.nansum(fb.dem[new][:, L:L + 18], 0)
        mature = nv[12:18].mean()
        if mature <= 0:
            continue
        ramps.append(nv[:12] / mature)
        ov_lvl = np.nansum(fb.dem[old][:, max(0, L - 12):L], 1).sum() / 12
        ratios.append(mature / max(ov_lvl, 1))
        eol = fb.eol[old[0]]
        if L <= eol <= T:
            during = np.nansum(fb.dem[old][:, L:eol + 1], 0).mean()
            overlaps.append(during / max(ov_lvl, 1))
    ramp = np.median(np.vstack(ramps), 0) if ramps else np.linspace(0.2, 1, 12)
    ramp = np.maximum.accumulate(np.clip(ramp, 0.05, 1.0))
    # customer event analogue: Nexon Europe strike Oct-Nov 2023 vs same pairs' surrounding months
    # The 6 reference months skip Aug-2023 (EU holiday zero month) and are the 2 months before /
    # 3 months after the strike. Needs the event to be observed (T >= 2024-02), else default 0.25.
    customer_event = 0.25
    if T >= MIDX["2024-02"]:
        nex = np.flatnonzero(((A.Customer_Name == "Nexon Motor Group") & (A.Region == "Europe")).values)
        a = np.nansum(fb.dem[nex][:, [MIDX["2023-10"], MIDX["2023-11"]]]) / 2
        b = np.nansum(fb.dem[nex][:, [MIDX["2023-06"], MIDX["2023-07"], MIDX["2023-09"], MIDX["2023-12"],
                                      MIDX["2024-01"], MIDX["2024-02"]]]) / 6
        customer_event = float(a / b)
    return dict(ramp={k: float(v) for k, v in enumerate(ramp)}, succ_ratio=float(np.median(ratios)) if ratios else 1.0,
                overlap=float(np.median(overlaps)) if overlaps else 0.6, customer_event=customer_event,
                ramp_curve=[float(x) for x in ramp], n_successors=len(ramps), n_overlaps=len(overlaps))


# ----------------------------------------------------------------- model wrapper
class GlobalModel:
    def __init__(self, fb, rounds=600, quantiles=True):
        self.fb, self.rounds, self.quantiles = fb, rounds, quantiles

    def fit(self, origins, max_t):
        df = training_frame(self.fb, origins, max_t)
        self.cols = self.fb.feature_cols(df)
        self.m50 = fit(df, self.cols, "l1", rounds=self.rounds)
        if self.quantiles:
            self.m10 = fit(df, self.cols, "quantile", 0.1, rounds=self.rounds // 2)
            self.m90 = fit(df, self.cols, "quantile", 0.9, rounds=self.rounds // 2)
        self.n_train = len(df)
        return self

    def predict(self, T, pairs, horizons):
        st = self.fb.origin_stats(T)
        df = self.fb.rows(T, horizons, pairs, st)
        X = df[self.cols]
        sc = df.scale.values
        p50 = np.maximum(self.m50.predict(X) * sc, 0)
        if self.quantiles:
            p10 = np.maximum(self.m10.predict(X) * sc, 0)
            p90 = np.maximum(self.m90.predict(X) * sc, 0)
        else:
            p10, p90 = p50 * 0.6, p50 * 1.4
        lo, hi = np.minimum(p10, p50), np.maximum(p90, p50)
        return df, dict(p10=lo, p50=p50, p90=hi), st


def train_origins(max_t, start="2021-03", step=2):
    s = MIDX[start]
    return list(range(s, max_t, step))


# ----------------------------------------------------------------- backtest
def freeze_macro_after(macro, T):
    """Macro table with every month after origin T set to its value at T (no macro foresight)."""
    m = macro.copy()
    late = m.Date > MONTHS[T]
    ref = m.loc[m.Date <= MONTHS[T]].iloc[-1]
    for c in [c for c in m.columns if c not in ("Date", "Year", "Month")]:
        m.loc[late, c] = ref[c]
    return m


def backtest(fb, origins_eval=("2023-03", "2024-03", "2025-03"), rounds=600, freeze_macro=False):
    """Rolling-origin backtest, 19-month horizon. Actuals = unconstrained demand of observed rows.

    Rule factors are re-estimated at each origin from data <= origin. With freeze_macro=True
    the macro indicators after the origin are held at their origin value (sensitivity check:
    the default uses the realised macro path, i.e. the forecast is conditional on the macro inputs)."""
    recs = []
    fb0 = fb
    for o in origins_eval:
        T = MIDX[o]
        if freeze_macro:
            fb = FeatureBuilder(fb0.P, fb0.dem, fb0.y, freeze_macro_after(fb0.macro_df, T), excl=fb0.excl,
                                use_macro_ratio=fb0.use_macro_ratio)
        factors = estimate_factors(fb, T)
        H = [h for h in range(1, C.HORIZON + 1) if T + h < T_HIST]
        gm = GlobalModel(fb, rounds=rounds, quantiles=True).fit(train_origins(T), max_t=T)
        active = np.flatnonzero((fb.first <= T) & fb.P.row[:, max(0, T - 11):T + 1].any(1))
        df, pred, st = gm.predict(T, active, H)
        pred, _ = apply_rules(fb, T, df, pred, factors=factors, st=st)
        base = {}
        for name, fn in [("seasonal_naive", baseline_seasonal_naive), ("ma12", baseline_ma12),
                         ("sba", baseline_sba)]:
            base[name] = np.concatenate([fn(fb, T, active, h) for h in H])
        act = fb.dem[df.pair.values, df.t.values]
        has = fb.P.row[df.pair.values, df.t.values] & ~np.isnan(act)
        A = fb.P.attrs
        r = pd.DataFrame(dict(origin=o, pair=df.pair.values, h=df.h.values, Date=[MONTHS[x] for x in df.t.values],
                              family=A.Product_Family.values[df.pair.values], region=A.Region.values[df.pair.values],
                              actual=act, lgbm=pred["p50"], p10=pred["p10"], p90=pred["p90"],
                              **{k: np.nan_to_num(v) for k, v in base.items()}))
        recs.append(r[has])
    return pd.concat(recs, ignore_index=True)


def wape(a, f):
    return float(np.abs(f - a).sum() / max(np.abs(a).sum(), 1e-9))


def bias(a, f):
    return float((f - a).sum() / max(np.abs(a).sum(), 1e-9))


def metrics_table(bt, models=("lgbm", "seasonal_naive", "ma12", "sba")):
    rows = []
    for dim in (None, "family", "region", "h", "origin"):
        groups = [("All", bt)] if dim is None else list(bt.groupby(dim))
        for g, d in groups:
            for m in models:
                rows.append(dict(dimension=dim or "overall", group=str(g), model=m,
                                 wape=wape(d.actual, d[m]), bias=bias(d.actual, d[m]), n=len(d),
                                 actual=float(d.actual.sum())))
    out = pd.DataFrame(rows)
    cov = bt.assign(inside=(bt.actual >= bt.p10) & (bt.actual <= bt.p90))
    return out, float(cov.inside.mean())
