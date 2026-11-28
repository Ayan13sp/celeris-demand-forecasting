"""Workstream 1 - cleaning.

Turns the raw ERP extract and reference files into clean tables:
  * one row per Date-SKU-Region for sales history
  * cleaned macro indicators, master data, events and stockouts
and records every issue it finds in a machine-readable data-quality log.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

DATE_FORMATS = ["%Y-%m", "%Y/%m", "%Y-%m-%d", "%m/%Y", "%m-%Y", "%b %Y", "%b-%Y"]


@dataclass
class DQLog:
    """Collects data-quality issues: one entry per (file, issue type)."""
    items: list = field(default_factory=list)

    def add(self, file, issue, column, rows, action, category="error", examples=None):
        rows = int(rows)
        if rows == 0:
            return
        self.items.append(dict(file=file, issue=issue, column=column, rows_affected=rows,
                               action=action, category=category,
                               examples=[str(e) for e in list(examples if examples is not None else [])[:5]]))

    def frame(self):
        return pd.DataFrame(self.items)


# --------------------------------------------------------------------------- helpers
def parse_month(s: str):
    s = str(s).strip()
    for f in DATE_FORMATS:
        try:
            return pd.to_datetime(s, format=f).strftime("%Y-%m")
        except (ValueError, TypeError):
            continue
    return None


def norm_sku(s: str):
    m = re.match(r"^([A-Z]{3})[-_ ]?(\d{1,3})$", str(s).strip().upper())
    return f"{m.group(1)}-{int(m.group(2)):03d}" if m else None


def norm_customer(s: str, canon=C.CUSTOMERS):
    t = re.sub(r"\s+", " ", str(s)).strip()
    t = re.sub(r"\s+Inc\.?$", "", t, flags=re.I)
    for c in canon:
        if t.lower() == c.lower():
            return c
    m = difflib.get_close_matches(t.lower(), [c.lower() for c in canon], n=1, cutoff=0.75)
    return canon[[c.lower() for c in canon].index(m[0])] if m else t


# --------------------------------------------------------------------------- master
def clean_master(raw: pd.DataFrame, sales: pd.DataFrame | None, log: DQLog) -> pd.DataFrame:
    sk = raw.copy()
    for c in sk.columns:
        sk[c] = sk[c].astype(str).str.strip().replace({"nan": ""})
    # each family must belong to exactly one BU: majority vote inside master
    fam_bu = sk.groupby("Product_Family").Business_Unit.agg(lambda s: s.mode().iloc[0])
    bad = sk.Business_Unit != sk.Product_Family.map(fam_bu)
    log.add("sku_master.csv", "Business_Unit contradicts family (and transactions)", "Business_Unit",
            bad.sum(), "Set BU from family mapping", "master_conflict", sk.loc[bad, "SKU_ID"])
    sk.loc[bad, "Business_Unit"] = sk.loc[bad, "Product_Family"].map(fam_bu)
    sk["Launch_Date_Master"] = sk.Launch_Date
    if sales is not None:
        first = sales[sales.Units_Sold > 0].groupby("SKU_ID").Date.min()
        early = sk.SKU_ID.map(first).lt(sk.Launch_Date) & sk.SKU_ID.map(first).notna()
        log.add("sku_master.csv", "Sales recorded before master Launch_Date", "Launch_Date", early.sum(),
                "Launch_Date set to first sale month (transactions are evidence of earlier launch)",
                "master_conflict", sk.loc[early, "SKU_ID"] + " master " + sk.loc[early, "Launch_Date"]
                + " vs first sale " + sk.loc[early, "SKU_ID"].map(first))
        sk.loc[early, "Launch_Date"] = sk.loc[early, "SKU_ID"].map(first)
    return sk


# --------------------------------------------------------------------------- sales
def clean_sales(raw: pd.DataFrame, master_raw: pd.DataFrame, log: DQLog):
    F = "train.csv"
    df = raw.copy()
    n0 = len(df)
    for c in df.columns:
        df[c] = df[c].astype(str).replace({"nan": ""})
    df["flags"] = [[] for _ in range(len(df))]

    def flag(mask, name):
        for i in np.flatnonzero(mask.values):
            df["flags"].iat[i].append(name)

    # 1 - duplicates -----------------------------------------------------------
    exact = df.duplicated(subset=[c for c in raw.columns])
    log.add(F, "Exact duplicate rows", "*", exact.sum(), "Dropped", "duplicate")
    df = df[~exact]
    df = df.sort_values(["Record_ID", "Load_Timestamp"])
    redo = df.Record_ID.duplicated(keep="last")
    log.add(F, "Record_ID reloaded with different values", "Record_ID", redo.sum(),
            "Kept row with latest Load_Timestamp", "duplicate", df.loc[redo, "Record_ID"])
    df = df[~redo].copy()
    df["flags"] = [[] for _ in range(len(df))]

    # 2 - dates ------------------------------------------------------------------
    std = df.Date.str.match(r"^\d{4}-\d{2}$")
    flag(~std, "date_format")
    log.add(F, "Non-standard Date format (e.g. 01/2019, Jan-2019, 2019-01-01)", "Date", (~std).sum(),
            "Parsed to YYYY-MM", "format", df.loc[~std, "Date"].unique())
    df["Date_clean"] = df.Date.map(parse_month)
    yr_typo = df.Date_clean.str[:4].astype(int) > int(C.HIST_END[:4])
    log.add(F, "Year typo in Date (e.g. 2062 for 2026)", "Date", yr_typo.sum(),
            "Year taken from Year column / Load_Timestamp", "error", df.loc[yr_typo, "Date"].unique())
    flag(yr_typo, "date_year_typo")
    df.loc[yr_typo, "Date_clean"] = df.loc[yr_typo, "Year"] + "-" + df.loc[yr_typo, "Date_clean"].str[5:]
    ym_bad = (df.Year != df.Date_clean.str[:4]) | (pd.to_numeric(df.Month) != df.Date_clean.str[5:].astype(int))
    ym_bad &= ~yr_typo
    log.add(F, "Year/Month disagree with Date", "Year,Month", ym_bad.sum(),
            "Trusted Date (business rule 1); Year/Month rebuilt", "error")
    flag(ym_bad, "year_month_mismatch")
    df["Date"] = df.Date_clean
    df["Year"] = df.Date.str[:4].astype(int)
    df["Month"] = df.Date.str[5:].astype(int)

    # 3 - keys and labels ------------------------------------------------------
    sku = df.SKU_ID.map(norm_sku)
    bad = sku != df.SKU_ID
    log.add(F, "SKU_ID formatting (case, spaces, _ separator, missing zero-padding)", "SKU_ID", bad.sum(),
            "Normalised to AAA-NNN", "format", df.loc[bad, "SKU_ID"].unique())
    flag(bad, "sku_format")
    df["SKU_ID"] = sku

    reg = df.Region.str.strip().str.lower().map(C.REGION_MAP)
    bad = reg.notna() & (reg != df.Region)
    log.add(F, "Region label variants (EU, APAC, LATAM, case, trailing spaces)", "Region", bad.sum(),
            "Mapped to 6 canonical regions", "format", df.loc[bad, "Region"].unique())
    flag(bad, "region_label")
    df["Region"] = reg

    ch = df.Sales_Channel.str.strip().str.lower().str.replace("-", " ").map(C.CHANNEL_MAP)
    bad = ch != df.Sales_Channel
    log.add(F, "Sales_Channel label variants", "Sales_Channel", bad.sum(), "Mapped to 4 canonical channels",
            "format", df.loc[bad, "Sales_Channel"].unique())
    flag(bad, "channel_label")
    df["Sales_Channel"] = ch

    cmap = {c: norm_customer(c) for c in df.Customer_Name.unique()}
    cust = df.Customer_Name.map(cmap)
    bad = cust != df.Customer_Name
    log.add(F, "Customer_Name variants (case, double spaces, 'Inc.', typos)", "Customer_Name", bad.sum(),
            "Fuzzy-matched to 12 canonical customers", "format", df.loc[bad, "Customer_Name"].unique())
    flag(bad, "customer_label")
    df["Customer_Name"] = cust

    # master-driven attributes
    m = master_raw.set_index("SKU_ID")
    fam_bu = master_raw.groupby("Product_Family").Business_Unit.agg(lambda s: s.mode().iloc[0])
    blank_fam = df.Product_Family.str.strip() == ""
    log.add(F, "Missing Product_Family", "Product_Family", blank_fam.sum(), "Filled from sku_master", "missing")
    flag(blank_fam, "family_missing")
    df["Product_Family"] = df.SKU_ID.map(m.Product_Family)
    bu_bad = df.Business_Unit != df.Product_Family.map(fam_bu)
    log.add(F, "Business_Unit inconsistent with family", "Business_Unit", bu_bad.sum(), "Set from family", "error")
    df["Business_Unit"] = df.Product_Family.map(fam_bu)
    blank_desc = df.SKU_Description.str.strip() == ""
    log.add(F, "Missing SKU_Description", "SKU_Description", blank_desc.sum(), "Filled from sku_master", "missing")
    flag(blank_desc, "description_missing")
    df["SKU_Description"] = df.SKU_ID.map(m.SKU_Description)

    # 4 - numbers ----------------------------------------------------------------
    u_raw = df.Units_Sold.str.replace(",", "").str.strip()
    dash = u_raw == "-"
    u = pd.to_numeric(u_raw.replace({"-": "0"}), errors="coerce")
    p = pd.to_numeric(df.Unit_Price_USD, errors="coerce")
    r = pd.to_numeric(df.Revenue_USD, errors="coerce")
    log.add(F, "Units_Sold written as '-' (no order)", "Units_Sold", dash.sum(), "Set to 0", "format")
    comma = df.Units_Sold.str.contains(",")
    log.add(F, "Units_Sold with thousands separator", "Units_Sold", comma.sum(), "Parsed", "format")
    neg = u < 0
    log.add(F, "Negative Units_Sold (sign error - stockout file shows positive shipments)", "Units_Sold",
            neg.sum(), "Absolute value", "error")
    flag(neg, "units_negative")
    u = u.abs()
    r = r.abs()

    # list price per SKU-year (mode of de-surcharged positive prices)
    sur = np.where((df.Date >= C.SURCHARGE[0]) & (df.Date <= C.SURCHARGE[1]), C.SURCHARGE[2], 1.0)
    base = (p / sur).round(2)
    tmp = pd.DataFrame({"SKU_ID": df.SKU_ID, "Year": df.Year, "base": base})[p > 0]
    lp = tmp.groupby(["SKU_ID", "Year"]).base.agg(lambda s: s.mode().iloc[0])
    lp = _fill_price_gaps(lp)
    P = df.set_index(["SKU_ID", "Year"]).index.map(lp).values.astype(float) * sur
    df["list_price"] = P
    ratio = p / P
    is_ok = (ratio - 1).abs() < 0.005
    p_cents = (p > 0) & ((ratio - 100).abs() < 0.5)
    p_x10 = (p > 0) & ((ratio - 10).abs() < 0.05)
    p_eur = (p > 0) & ((ratio - 0.89).abs() < 0.01)
    p_zero = (p == 0) & (u > 0)
    p_other = (p > 0) & ~is_ok & ~p_cents & ~p_x10 & ~p_eur
    for msk, name, txt in [
        (p_cents, "price_cents", "Unit price in cents (x100)"),
        (p_x10, "price_x10", "Unit price x10 (India rows)"),
        (p_eur, "price_currency", "Unit price in EUR, not USD (Europe rows, x0.89)"),
        (p_zero, "price_missing", "Unit price 0 although units shipped"),
        (p_other, "price_other", "Unit price off list price"),
    ]:
        log.add(F, txt, "Unit_Price_USD", msk.sum(), "Replaced by SKU list price for the year (x1.06 surcharge Jul-Dec 2022)",
                "error", df.loc[msk, "SKU_ID"] + " " + df.loc[msk, "Unit_Price_USD"])
        flag(msk, name)

    # units vs revenue reconciliation
    tol = lambda a, b: (a - b).abs() <= np.maximum(1.0, 0.002 * b.abs())
    cons_true = tol(u * P, r)
    cons_raw = tol(u * p, r) & (p > 0)
    q = r / P
    q_int = (q - q.round()).abs() < 0.02
    miss_u = u.isna()
    derive = miss_u & r.notna() & (r > 0) & q_int
    log.add(F, "Units_Sold missing - recovered from Revenue / price", "Units_Sold", derive.sum(),
            "Units = Revenue / list price", "missing")
    flag(derive, "units_from_revenue")
    u = u.where(~derive, q.round())
    zero_sig = u.isna() & (p == 0) & (r.fillna(0) == 0)
    log.add(F, "Units_Sold blank but price 0 and revenue 0/blank (no-order signature)", "Units_Sold",
            zero_sig.sum(), "Set to 0 (same pattern as explicit zero rows)", "missing")
    flag(zero_sig, "units_blank_zero")
    u = u.where(~zero_sig, 0.0)
    miss_both = u.isna()
    log.add(F, "Units_Sold missing and not recoverable", "Units_Sold", miss_both.sum(),
            "Left missing (treated as missing row, not zero)", "missing")
    flag(miss_both, "units_unrecoverable")

    incons = u.notna() & r.notna() & ~cons_true & ~cons_raw & ~derive
    scale = u / q.round().replace(0, np.nan)
    u_scale = incons & q_int & (q.round() > 0) & ((scale.round().isin([10, 100])) & ((scale - scale.round()).abs() < 0.01))
    log.add(F, "Units_Sold scale error (x10 / x100, revenue confirms true units)", "Units_Sold", u_scale.sum(),
            "Units = Revenue / list price", "error",
            df.loc[u_scale, "SKU_ID"] + " " + df.loc[u_scale, "Units_Sold"] + "->" + q[u_scale].round().astype("Int64").astype(str))
    flag(u_scale, "units_scale")
    u = u.where(~u_scale, q.round())
    rev_bad = incons & ~u_scale
    log.add(F, "Revenue_USD does not reconcile with units x price", "Revenue_USD", rev_bad.sum(),
            "Revenue recomputed = units x list price", "error")
    flag(rev_bad, "revenue_mismatch")
    rev_missing = r.isna() & u.notna()
    log.add(F, "Revenue_USD missing", "Revenue_USD", rev_missing.sum(), "Recomputed", "missing")
    df["Units_Sold"] = u
    df["Unit_Price_USD"] = np.where(u > 0, P, np.nan)
    df["Revenue_USD"] = (u * P).round(2)

    # 5 - missing region: infer from SKU + customer + free slot ---------------
    df = _infer_region(df, log, F, flag_name="region_inferred")

    # 6 - one row per key -------------------------------------------------------
    df = df.sort_values("Load_Timestamp")
    keydup = df.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "Several rows for one Date-SKU-Region", "Date,SKU_ID,Region", keydup.sum(),
            "Kept latest Load_Timestamp", "duplicate")
    df = df[~keydup]

    # 7 - lifecycle violations --------------------------------------------------
    eol = df.SKU_ID.map(m.EOL_Date.replace("", np.nan))
    after = eol.notna() & (df.Date > eol) & (df.Units_Sold > 0)
    log.add(F, "Sales after EOL_Date", "Date", after.sum(), "Dropped", "master_conflict")
    df = df[~after]

    df["dq_flags"] = df["flags"].map(lambda x: ";".join(x))
    cols = ["Date", "Year", "Month", "Product_Family", "Business_Unit", "SKU_ID", "SKU_Description",
            "Customer_Name", "Sales_Channel", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD",
            "list_price", "Record_ID", "Load_Timestamp", "dq_flags"]
    out = df[cols].sort_values(["SKU_ID", "Region", "Date"]).reset_index(drop=True)
    stats = dict(rows_raw=n0, rows_clean=len(out))
    return out, stats


def _fill_price_gaps(lp: pd.Series) -> pd.Series:
    """Fill SKU-years with no valid price from adjacent years (median yearly change)."""
    w = lp.unstack()
    years = list(range(int(C.HIST_START[:4]), int(C.HIST_END[:4]) + 1))
    w = w.reindex(columns=years)
    g = (w / w.shift(axis=1)).median()
    for i, y in enumerate(years):
        if i > 0:
            w[y] = w[y].fillna(w[years[i - 1]] * g[y])
    for i in range(len(years) - 2, -1, -1):
        y = years[i]
        w[y] = w[y].fillna(w[years[i + 1]] / g[years[i + 1]])
    return w.stack()


def _infer_region(df, log, F, flag_name):
    blank = df.Region.isna()
    if not blank.any():
        return df
    known = df[~blank]
    occupied = set(zip(known.Date, known.SKU_ID, known.Region))
    pair_regions = known.groupby("SKU_ID").Region.unique().to_dict()
    # customer per pair per month
    cust = known.set_index(["SKU_ID", "Region", "Date"]).Customer_Name.sort_index()
    resolved = {}
    for idx, row in df[blank].iterrows():
        cands = [r for r in pair_regions.get(row.SKU_ID, []) if (row.Date, row.SKU_ID, r) not in occupied]
        if len(cands) > 1:
            keep = []
            for r in cands:
                try:
                    s = cust.loc[(row.SKU_ID, r)]
                except KeyError:
                    continue
                near = s.index[np.argmin(np.abs(pd.to_datetime(s.index) - pd.Timestamp(row.Date)).days)]
                if s.loc[near] == row.Customer_Name:
                    keep.append(r)
            cands = keep
        if len(cands) == 1:
            resolved[idx] = cands[0]
            occupied.add((row.Date, row.SKU_ID, cands[0]))
    ok = pd.Series(resolved)
    df.loc[ok.index, "Region"] = ok
    for i in ok.index:
        df.at[i, "flags"].append(flag_name)
    log.add(F, "Missing Region - inferred from SKU, customer and the one empty slot that month", "Region",
            len(ok), "Region filled", "missing")
    still = df.Region.isna()
    log.add(F, "Missing Region - ambiguous", "Region", still.sum(), "Dropped", "missing")
    return df[~still]


# --------------------------------------------------------------------------- macro
def clean_macro(raw: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "macro_indicators.csv"
    df = raw.copy().astype(str).replace({"nan": ""})
    df["Date"] = df.Date.map(parse_month)
    cols = [c for c in df.columns if c not in ("Date", "Year", "Month")]
    # fraction-coded YoY: written with 3 decimals (e.g. -0.015 = -1.5%)
    yoy = "Auto_Production_YoY_Pct"
    frac = df[yoy].str.match(r"^-?0\.\d{3,}$")
    log.add(F, "Auto_Production_YoY_Pct stored as a fraction instead of percent", yoy, frac.sum(),
            "Multiplied by 100", "unit", df.loc[frac, "Date"])
    num = df[cols].apply(pd.to_numeric, errors="coerce")
    num.loc[frac, yoy] *= 100
    pmi_bad = num.ISM_Manufacturing_PMI < 20
    log.add(F, "PMI decimal shift (e.g. 4.79 for 47.9)", "ISM_Manufacturing_PMI", pmi_bad.sum(), "x10", "unit",
            df.loc[pmi_bad, "Date"])
    num.loc[pmi_bad, "ISM_Manufacturing_PMI"] *= 10
    num["Date"] = df.Date
    dup = num.Date.duplicated(keep=False)
    log.add(F, "Duplicate month with conflicting values", "Date", dup.sum(), "Averaged the two rows", "duplicate",
            num.loc[dup, "Date"].unique())
    num = num.groupby("Date", as_index=False)[cols].mean()
    full = pd.DataFrame({"Date": pd.period_range("2019-01", C.FC_END, freq="M").astype(str)})
    num = full.merge(num, on="Date", how="left")
    miss = num[cols].isna()
    log.add(F, "Missing indicator values", ",".join(c for c in cols if miss[c].any()), miss.any(axis=1).sum(),
            "Linear interpolation in time", "missing",
            [f"{d}:{c}" for d, row in zip(num.Date, miss.values) for c, v in zip(cols, row) if v])
    num[cols] = num[cols].interpolate(limit_direction="both")
    num["Year"] = num.Date.str[:4].astype(int)
    num["Month"] = num.Date.str[5:].astype(int)
    return num[["Date", "Year", "Month"] + cols]


# --------------------------------------------------------------------------- events
def clean_events(raw: pd.DataFrame) -> pd.DataFrame:
    ev = raw.copy()
    ev["Start_Month"] = ev.Start_Date.map(parse_month)
    ev["End_Month"] = ev.End_Date.fillna("").map(lambda s: parse_month(s) if s else None)
    ev["Open_Ended"] = ev.End_Month.isna()
    ev["End_Month"] = ev.End_Month.fillna(C.FC_END)
    return ev


# --------------------------------------------------------------------------- stockouts
def clean_stockouts(raw: pd.DataFrame, log: DQLog) -> pd.DataFrame:
    F = "inventory_stockouts.csv"
    so = raw.copy()
    so["Date"] = so.Date.map(parse_month)
    so["SKU_ID"] = so.SKU_ID.map(norm_sku)
    so["Region"] = so.Region.str.strip().str.lower().map(C.REGION_MAP)
    dup = so.duplicated(["Date", "SKU_ID", "Region"], keep="last")
    log.add(F, "Duplicate stockout rows", "Date,SKU_ID,Region", dup.sum(), "Kept last", "duplicate")
    so = so[~dup]
    denom = so.Requested_Units + so.Carried_In_Units
    fr = np.where(denom > 0, 100 * so.Shipped_Units / denom.replace(0, np.nan), np.nan)
    bad = (np.abs(fr - so.Fill_Rate_Pct) > 0.5) | np.isnan(fr)
    log.add(F, "Fill_Rate_Pct differs from Shipped/(Requested+Carried_In) by >0.5pt", "Fill_Rate_Pct", bad.sum(),
            "Kept reported value (looks like the planned allocation %); added Fill_Rate_Calc_Pct", "warning")
    so["Fill_Rate_Calc_Pct"] = np.round(fr, 1)
    zero = so.Requested_Units + so.Carried_In_Units == 0
    log.add(F, "Stockout row with zero requested units", "Requested_Units", zero.sum(),
            "Kept (no demand to correct)", "warning")
    return so.reset_index(drop=True)


# --------------------------------------------------------------------------- run
def run(data_dir=C.DATA):
    log = DQLog()
    raw_tr = pd.read_csv(data_dir / "train.csv", dtype=str, keep_default_na=False)
    raw_sk = pd.read_csv(data_dir / "sku_master.csv", dtype=str, keep_default_na=False)
    raw_mac = pd.read_csv(data_dir / "macro_indicators.csv", dtype=str, keep_default_na=False)
    raw_ev = pd.read_csv(data_dir / "events_calendar.csv", dtype=str, keep_default_na=False)
    raw_so = pd.read_csv(data_dir / "inventory_stockouts.csv")
    test = pd.read_csv(data_dir / "test.csv", dtype=str)

    master0 = clean_master(raw_sk, None, DQLog())
    sales, stats = clean_sales(raw_tr, master0, log)
    master = clean_master(raw_sk, sales, log)
    macro = clean_macro(raw_mac, log)
    events = clean_events(raw_ev)
    stock = clean_stockouts(raw_so, log)

    # test.csv sanity checks
    tk = test.duplicated(["Date", "SKU_ID", "Region"]).sum()
    log.add("test.csv", "Duplicate keys in test", "Date,SKU_ID,Region", tk, "None needed", "warning")

    before_after = dict(
        train_rows_raw=stats["rows_raw"], train_rows_clean=stats["rows_clean"],
        sku_ids_raw=int(raw_tr.SKU_ID.nunique()), sku_ids_clean=int(sales.SKU_ID.nunique()),
        regions_raw=int(raw_tr.Region.nunique()), regions_clean=int(sales.Region.nunique()),
        channels_raw=int(raw_tr.Sales_Channel.nunique()), channels_clean=int(sales.Sales_Channel.nunique()),
        customers_raw=int(raw_tr.Customer_Name.nunique()), customers_clean=int(sales.Customer_Name.nunique()),
        date_formats_raw=int(raw_tr.Date.str.replace(r"\d", "9", regex=True).nunique()), date_formats_clean=1,
        macro_rows_raw=len(raw_mac), macro_rows_clean=len(macro),
        units_raw_total=float(pd.to_numeric(raw_tr.Units_Sold.str.replace(",", ""), errors="coerce").sum()),
        units_clean_total=float(sales.Units_Sold.sum()),
        revenue_raw_total=float(pd.to_numeric(raw_tr.Revenue_USD, errors="coerce").sum()),
        revenue_clean_total=float(sales.Revenue_USD.sum()),
    )
    return dict(sales=sales, master=master, macro=macro, events=events, stockouts=stock, test=test,
                dq=log.frame(), before_after=before_after)
