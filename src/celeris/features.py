"""Workstream 3 - features.

Direct multi-horizon design: every training row is (pair, origin T, horizon h) and
all features use only information available at T (plus calendar, macro and
lifecycle facts that are known for the target month in advance).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config as C
from .demand import MONTHS, MIDX, T_HIST

warnings.filterwarnings("ignore", category=RuntimeWarning)

CAT_COLS = ["family", "region", "channel", "customer", "powertrain", "size"]
MACRO_COLS = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
              "Raw_Material_Cost_Index", "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct",
              "Fuel_Price_Index", "EV_Adoption_Index"]
# Annual list-price increase by year (events calendar)
PRICE_UP = {2019: 2.0, 2020: 2.0, 2021: 2.5, 2022: 5.0, 2023: 9.0, 2024: 4.5, 2025: 3.7, 2026: 3.7,
            2027: 4.5, 2028: 4.0}


def _nanmean(a, axis=1):
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=axis)


def _month_index(m):
    return MIDX[m] if isinstance(m, str) and m in MIDX else (
        (int(m[:4]) - 2019) * 12 + int(m[5:7]) - 1 if isinstance(m, str) and len(m) >= 7 else None)


class FeatureBuilder:
    def __init__(self, P, dem, y, macro: pd.DataFrame, excl=None, use_macro_ratio=True):
        self.P, self.dem, self.y = P, dem, y
        self.excl = np.isnan(y) & ~np.isnan(dem) if excl is None else excl
        self.macro_df = macro
        self.use_macro_ratio = use_macro_ratio
        self.fam_names = P.attrs.Product_Family.values
        A = P.attrs
        self.cats = {}
        for col, src in zip(CAT_COLS, ["Product_Family", "Region", "Sales_Channel", "Customer_Name",
                                       "Powertrain_Application", "Size_Class"]):
            codes, uniq = pd.factorize(A[src].fillna("NA"), sort=True)
            self.cats[col] = codes
        self.fam_codes = self.cats["family"]
        self.reg_codes = self.cats["region"]
        mac = macro.set_index("Date").reindex(MONTHS)[MACRO_COLS].ffill().bfill()
        self.mac = mac.values  # (T_ALL, 8)
        self.launch = np.array([_month_index(x) if isinstance(x, str) and x else -999 for x in A.Launch_Date])
        self.eol = np.array([_month_index(x) if isinstance(x, str) and x else 9999 for x in A.EOL_Date])
        self.first = P.first

    # ------------------------------------------------------------------
    def origin_stats(self, T):
        """Pair-level statistics using months <= T."""
        y, dem = self.y[:, : T + 1], self.dem[:, : T + 1]
        n = y.shape[0]
        st = {}
        for k in (3, 6, 12, 24):
            st[f"lvl{k}"] = _nanmean(y[:, -k:])
        st["lvl12_prev"] = _nanmean(y[:, -24:-12]) if T >= 23 else np.full(n, np.nan)
        st["growth"] = st["lvl12"] / st["lvl12_prev"]
        last12 = y[:, -12:]
        nzv = np.where(last12 > 0, last12, np.nan)
        st["nz_mean12"] = _nanmean(nzv)
        obs = (~np.isnan(last12)).sum(1)
        st["zero_frac12"] = np.where(obs > 0, (last12 == 0).sum(1) / np.maximum(obs, 1), np.nan)
        st["cv12"] = np.nanstd(last12, 1) / st["lvl12"]
        # ordering cycle + phase from unconstrained demand (spikes still count as orders)
        win = np.nan_to_num(dem[:, -18:]) > 0
        cyc = np.ones(n, int)
        reg_ = np.zeros(n)
        last_order = np.full(n, -99)
        for i in range(n):
            nz = np.flatnonzero(win[i])
            if len(nz) >= 2:
                g = np.diff(nz)
                vals, cnt = np.unique(g, return_counts=True)
                cyc[i] = int(min(vals[cnt.argmax()], 6))
                reg_[i] = cnt.max() / len(g)
            allnz = np.flatnonzero(np.nan_to_num(dem[i]) > 0)
            if len(allnz):
                last_order[i] = allnz[-1]
        st["cycle"] = cyc
        st["cycle_reg"] = reg_
        st["msl"] = np.where(last_order >= 0, T - last_order, 99)
        st["last_order"] = last_order
        st["age"] = T - self.first
        st["n_obs"] = (~np.isnan(y)).sum(1)
        scale = st["lvl12"].copy()
        scale = np.where(np.isnan(scale), st["lvl24"], scale)
        scale = np.where(np.isnan(scale), st["lvl3"], scale)
        st["scale"] = np.maximum(np.nan_to_num(scale, nan=0.0), 0.5)
        # seasonal indices (family x month, region x month) from history <= T
        st["fam_si"], st["reg_si"] = self._season(T)
        st["lost"] = (st["msl"] >= 8) & (st["cycle"] <= 3) & (last_order >= 0)
        if self.use_macro_ratio:
            from .drivers import macro_ratio_feature
            st["macro_ratio"] = macro_ratio_feature(self.P, self.dem, self.excl, self.macro_df, T)
        return st

    def _season(self, T):
        y = self.y[:, : T + 1]
        months = np.array([int(m[5:]) for m in MONTHS[: T + 1]])
        lvl = _nanmean(y)
        norm = y / np.where(lvl > 0, lvl, np.nan)[:, None]
        fam = np.full((self.fam_codes.max() + 1, 13), 1.0)
        reg = np.full((self.reg_codes.max() + 1, 13), 1.0)
        for codes, out in ((self.fam_codes, fam), (self.reg_codes, reg)):
            for c in range(codes.max() + 1):
                sub = norm[codes == c]
                for mo in range(1, 13):
                    v = sub[:, months == mo]
                    if np.isfinite(v).any():
                        out[c, mo] = np.nanmean(v)
        return fam, reg

    # ------------------------------------------------------------------
    def rows(self, T, horizons, pairs=None, st=None):
        """Feature matrix for all (pair, h) with target month T+h."""
        st = st or self.origin_stats(T)
        n = self.P.n
        pairs = np.arange(n) if pairs is None else pairs
        out = []
        for h in horizons:
            t = T + h
            mo = int(MONTHS[t][5:])
            yr = int(MONTHS[t][:4])
            f = {}
            f["pair"] = pairs
            f["T"] = np.full(len(pairs), T)
            f["h"] = np.full(len(pairs), h)
            f["t"] = np.full(len(pairs), t)
            f["month"] = np.full(len(pairs), mo)
            for k in ("lvl3", "lvl6", "lvl12", "lvl24", "lvl12_prev", "growth", "nz_mean12", "zero_frac12",
                      "cv12", "cycle", "cycle_reg", "msl", "age", "n_obs", "scale"):
                f[k] = st[k][pairs]
            sc = st["scale"][pairs]
            for c in ("lvl3", "lvl6", "lvl24", "nz_mean12"):
                f[c + "_r"] = st[c][pairs] / sc
            # same-month seasonal lags (latest available year)
            for name, ks in (("s1", (12, 24, 36)), ("s2", (24, 36, 48))):
                v = np.full(len(pairs), np.nan)
                for k in ks:
                    if t - k <= T and t - k >= 0:
                        v = self.y[pairs, t - k]
                        break
                f[name] = v
                f[name + "_r"] = v / sc
            zc = np.zeros(len(pairs))
            oc = np.zeros(len(pairs))
            for k in (12, 24, 36):
                if 0 <= t - k <= T:
                    d = self.dem[pairs, t - k]
                    zc += (d == 0)
                    oc += ~np.isnan(d)
            f["same_month_zero_share"] = np.where(oc > 0, zc / np.maximum(oc, 1), np.nan)
            # cycle phase
            cyc = st["cycle"][pairs]
            dist = t - st["last_order"][pairs]
            f["phase"] = np.where(cyc > 1, dist % cyc, 0)
            f["on_cycle"] = np.where(cyc > 1, (dist % cyc == 0).astype(float), 1.0)
            f["fam_si"] = st["fam_si"][self.fam_codes[pairs], mo]
            f["reg_si"] = st["reg_si"][self.reg_codes[pairs], mo]
            for c in CAT_COLS:
                f[c] = self.cats[c][pairs]
            # lifecycle
            f["since_launch"] = np.clip(t - self.launch[pairs], -50, 400)
            f["to_eol"] = np.clip(self.eol[pairs] - t, -50, 200)
            # macro at target (known), lagged, and change vs origin
            for j, c in enumerate(MACRO_COLS):
                f[c] = np.full(len(pairs), self.mac[t, j])
                f[c + "_l3"] = np.full(len(pairs), self.mac[max(t - 3, 0), j])
                f[c + "_d"] = np.full(len(pairs), self.mac[t, j] - self.mac[T, j])
            f["price_up"] = np.full(len(pairs), PRICE_UP.get(yr, 4.0))
            if "macro_ratio" in st:
                mr = st["macro_ratio"]
                f["macro_ratio"] = np.array([mr[fm][t] if fm in mr else 1.0 for fm in self.fam_names[pairs]])
            out.append(pd.DataFrame(f))
        return pd.concat(out, ignore_index=True)

    def feature_cols(self, df):
        drop = {"pair", "T", "t", "target", "w", "y"}
        return [c for c in df.columns if c not in drop]
