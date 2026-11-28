"""Workstream 2 - anomalies and unconstrained demand.

Builds a dense SKU-Region x month panel from the clean sales, then:
  * replaces stockout months with requested (unconstrained) demand
  * estimates demand for constrained months that the stockout file is missing
  * flags real-but-unusual events (disruptions, pre-buy, strikes, one-off orders, ...)
  * produces `y_model`: the demand series used to train models, with non-recurring
    events excluded (NaN) so they do not leak into the forecast
  * writes an anomaly register (one row per flagged point / pair-level event)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

MONTHS = pd.period_range(C.HIST_START, C.FC_END, freq="M").strftime("%Y-%m").tolist()
MIDX = {m: i for i, m in enumerate(MONTHS)}
T_HIST = MIDX[C.HIST_END] + 1  # number of history months (94)


def month_range(a, b):
    return [m for m in MONTHS if a <= m <= b]


class Panel:
    """Dense arrays over pairs x months (history part only for demand arrays)."""

    def __init__(self, sales: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame):
        keys = pd.concat([sales[["SKU_ID", "Region"]], test[["SKU_ID", "Region"]]]).drop_duplicates()
        keys = keys.sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
        self.keys = keys
        self.kidx = {(a, b): i for i, (a, b) in enumerate(zip(keys.SKU_ID, keys.Region))}
        n = len(keys)
        self.n = n
        ii = np.array([self.kidx[(a, b)] for a, b in zip(sales.SKU_ID, sales.Region)])
        tt = sales.Date.map(MIDX).values
        self.units = np.full((n, T_HIST), np.nan)
        self.units[ii, tt] = sales.Units_Sold.values
        self.row = np.zeros((n, T_HIST), bool)
        self.row[ii, tt] = True
        self.price = np.full((n, T_HIST), np.nan)
        self.price[ii, tt] = sales.list_price.values
        # attributes: latest customer / channel; family etc from master
        last = sales.sort_values("Date").groupby(["SKU_ID", "Region"]).last()
        lt = test.sort_values("Date").groupby(["SKU_ID", "Region"]).last()
        attrs = keys.join(last[["Customer_Name", "Sales_Channel"]], on=["SKU_ID", "Region"])
        attrs = attrs.join(lt[["Customer_Name", "Sales_Channel"]], on=["SKU_ID", "Region"], rsuffix="_test")
        attrs["Customer_Name"] = attrs.Customer_Name_test.fillna(attrs.Customer_Name)
        attrs["Sales_Channel"] = attrs.Sales_Channel_test.fillna(attrs.Sales_Channel)
        m = master.set_index("SKU_ID")
        for c in ["Product_Family", "Business_Unit", "SKU_Description", "Size_Class", "Powertrain_Application",
                  "Launch_Date", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]:
            attrs[c] = attrs.SKU_ID.map(m[c])
        self.attrs = attrs.drop(columns=["Customer_Name_test", "Sales_Channel_test"])
        first = np.where(self.row.any(1), self.row.argmax(1), T_HIST)
        self.first = first
        # customer per pair-month (for switch detection)
        self.cust = np.full((n, T_HIST), None, dtype=object)
        self.cust[ii, tt] = sales.Customer_Name.values


def build(sales, test, master, stockouts, events):
    P = Panel(sales, test, master)
    A = P.attrs
    reg = []  # anomaly register rows

    def add(i, t, typ, cls, reason, action, value=None, adjusted=None):
        reg.append(dict(SKU_ID=A.SKU_ID.iat[i], Region=A.Region.iat[i], Product_Family=A.Product_Family.iat[i],
                        Customer_Name=A.Customer_Name.iat[i], Sales_Channel=A.Sales_Channel.iat[i],
                        Date=MONTHS[t] if t is not None else None, type=typ, classification=cls,
                        reason=reason, action=action, units=value, adjusted=adjusted))

    dem = P.units.copy()
    src = np.where(P.row, "observed", "missing").astype(object)

    # ---------------------------------------------------------------- stockouts (listed)
    so = stockouts.copy()
    so = so[so.apply(lambda r: (r.SKU_ID, r.Region) in P.kidx and r.Date in MIDX, axis=1)]
    so_i = np.array([P.kidx[(a, b)] for a, b in zip(so.SKU_ID, so.Region)])
    so_t = so.Date.map(MIDX).values
    listed = np.zeros_like(P.row)
    listed[so_i, so_t] = True
    for i, t, req, bo, ship, why in zip(so_i, so_t, so.Requested_Units, so.Backordered_Units,
                                        so.Shipped_Units, so.Reason):
        old = dem[i, t]
        dem[i, t] = req
        src[i, t] = "stockout_requested"
        add(i, t, "Stockout (in file)", "real_event", f"{why}: shipped {ship} of {req} requested",
            "Demand = Requested_Units", old, req)
        if bo > 0 and t + 1 < T_HIST and not listed[i, t + 1] and not np.isnan(dem[i, t + 1]):
            o2 = dem[i, t + 1]
            dem[i, t + 1] = max(o2 - bo, 0)
            src[i, t + 1] = "backorder_removed"
            add(i, t + 1, "Backorder catch-up", "real_event",
                f"{bo} units back-ordered from {MONTHS[t]} shipped this month",
                "Removed carried-in units from demand", o2, dem[i, t + 1])

    # ---------------------------------------------------------------- shortage rows missing from the file
    s0, s1, fam = C.SEMI_SHORTAGE
    win = [MIDX[m] for m in month_range(s0, s1)]
    is_fam = (A.Product_Family == fam).values
    fill = {}
    for t in win:
        sub = so[(so.Date == MONTHS[t]) & so.SKU_ID.str.startswith("ELA")]
        fill[t] = sub.Shipped_Units.sum() / max(sub.Requested_Units.sum(), 1)
    for t in win:
        f = fill[t]
        if f >= 0.97:
            continue
        rows = np.flatnonzero(is_fam & P.row[:, t] & ~listed[:, t] & (np.nan_to_num(P.units[:, t]) > 0))
        for i in rows:
            old = dem[i, t]
            dem[i, t] = round(old / f)
            src[i, t] = "shortage_estimated"
            add(i, t, "Stockout (not in file, estimated)", "real_event",
                f"Semiconductor allocation (EV-019); month fill rate of listed rows {f:.0%}",
                "Demand = shipped / fill rate", old, dem[i, t])

    # ---------------------------------------------------------------- Red Sea export delay -> timing shift
    rs = [MIDX[m] for m in month_range("2024-01", "2024-03")]
    rows = np.flatnonzero(((A.Sales_Channel == "Export") & A.Region.isin(["Europe", "Middle East & Africa"])).values)
    for i in rows:
        v = dem[i, rs]
        if np.isnan(v).any():
            continue
        avg = v.mean()
        for t, o in zip(rs, v):
            dem[i, t] = avg
            src[i, t] = "timing_smoothed"
        add(i, rs[0], "Logistics delay (Red Sea)", "real_event",
            "Export shipments to Europe/MEA delayed Jan-Feb 2024, caught up in Mar (EV-039)",
            "Jan-Mar demand spread evenly (total kept)", float(v.sum()), float(avg * 3))

    # ---------------------------------------------------------------- model series (exclude non-recurring)
    y = dem.copy()
    excl = np.zeros_like(P.row)

    def exclude(mask_rows, months, typ, reason, flag_each=True):
        for t in months:
            for i in mask_rows:
                if P.row[i, t] and not excl[i, t]:
                    excl[i, t] = True
                    if flag_each:
                        add(i, t, typ, "real_event", reason, "Excluded from model training", dem[i, t])

    all_rows = np.arange(P.n)
    covid = {"Asia Pacific": ("2020-02", "2020-08"), "Europe": ("2020-03", "2020-08"),
             "India": ("2020-04", "2020-09"), "Latin America": ("2020-04", "2020-09"),
             "North America": ("2020-04", "2020-08")}
    for r_, (a, b) in covid.items():
        rows = np.flatnonzero((A.Region == r_).values)
        exclude(rows, [MIDX[m] for m in month_range(a, b)], "Disruption (COVID-19)",
                "Lockdowns and plant closures (EV-009..013) plus recovery months", flag_each=False)
        reg.append(dict(SKU_ID="ALL", Region=r_, Product_Family="ALL", Customer_Name="ALL", Sales_Channel="ALL",
                        Date=a, type="Disruption (COVID-19)", classification="real_event",
                        reason=f"Lockdowns {a}..{b}: demand fell ~50%", action="Months excluded from model training",
                        units=None, adjusted=None))
    pb = [MIDX[m] for m in C.PREBUY_MONTHS]
    pay = [MIDX[m] for m in C.PAYBACK_MONTHS]
    exclude(all_rows, pb, "Pre-buy before price rise", "", flag_each=False)
    exclude(all_rows, pay, "Pay-back after pre-buy", "", flag_each=False)
    for t0, typ, why in [(pb[0], "Pre-buy before price rise",
                          "Customers pulled orders into Nov-Dec 2022 after the 9% 2023 increase was announced (EV-030)"),
                         (pay[0], "Pay-back after pre-buy", "Jan-Feb 2023 demand depressed after pre-buy")]:
        reg.append(dict(SKU_ID="ALL", Region="ALL", Product_Family="ALL", Customer_Name="ALL", Sales_Channel="ALL",
                        Date=MONTHS[t0], type=typ, classification="real_event", reason=why,
                        action="Months excluded from model training", units=None, adjusted=None))
    rows = np.flatnonzero(((A.Customer_Name == "Nexon Motor Group") & (A.Region == "Europe")).values)
    exclude(rows, [MIDX["2023-10"], MIDX["2023-11"]], "Customer event (strike)",
            "Labour strike at Nexon Motor Group European plants (EV-038)")

    # ---------------------------------------------------------------- one-off spikes and dips
    for i in range(P.n):
        v = dem[i]
        nz = np.flatnonzero(np.nan_to_num(v) > 0)
        if len(nz) < 8:
            continue
        vals = v[nz]
        for j, t in enumerate(nz):
            lo, hi = max(0, j - 6), min(len(nz), j + 7)
            ref = np.median(np.r_[vals[lo:j], vals[j + 1:hi]])
            if vals[j] > max(3.5 * ref, ref + 25) and not excl[i, t]:
                excl[i, t] = True
                add(i, t, "One-off order spike", "real_event",
                    f"{vals[j]:.0f} units vs typical order {ref:.0f} (x{vals[j] / ref:.1f}); revenue reconciles so not a unit error",
                    "Kept in history, excluded from model training", vals[j], ref)
            elif vals[j] < 0.25 * ref and ref >= 20 and src[i, t] == "observed":
                add(i, t, "Unexplained dip", "suspect",
                    f"{vals[j]:.0f} units vs typical order {ref:.0f}; possibly an unrecorded stockout or partial order",
                    "Kept (flag only)", vals[j], ref)

    # ---------------------------------------------------------------- missing rows inside a series
    for i in range(P.n):
        f = P.first[i]
        for t in range(f, T_HIST):
            if not P.row[i, t]:
                m = MONTHS[t]
                if C.LATAM_ERP[0] <= m <= C.LATAM_ERP[1] and A.Region.iat[i] == "Latin America":
                    why = "ERP migration in Latin America - transactions not migrated (EV-033)"
                else:
                    why = "No row in extract for an active series"
                eol = A.EOL_Date.iat[i]
                if isinstance(eol, str) and eol and m > eol:
                    continue
                add(i, t, "Missing row", "data_gap", why, "Left missing - not treated as zero")

    y[excl] = np.nan

    # ---------------------------------------------------------------- pair-level structure
    cyc = order_cycle(dem, T_HIST)
    for i in range(P.n):
        c = P.cust[i]
        seq = [(t, c[t]) for t in range(T_HIST) if c[t] is not None]
        for (t0, a), (t1, b) in zip(seq, seq[1:]):
            if a != b:
                add(i, t1, "Customer switch", "account_change", f"Account moved from {a} to {b}",
                    "Kept; forecast uses post-switch history")
        e, l = cycle_change(dem[i])
        if e and l and e != l:
            add(i, None, "Ordering-cycle change", "account_change",
                f"Customer ordered every {e} month(s) early on, every {l} month(s) recently",
                "Forecast uses the recent cycle and phase")
        last_nz = np.flatnonzero(np.nan_to_num(dem[i]) > 0)
        if len(last_nz) and P.row[i, T_HIST - 1] and last_nz[-1] <= T_HIST - 9:
            add(i, int(last_nz[-1]), "Lost account", "account_change",
                f"No orders since {MONTHS[last_nz[-1]]} although the series is still active",
                "Forecast = 0")
    holiday_zero_flags(P, dem, cyc, add)

    reg = pd.DataFrame(reg)
    return P, dem, y, src, excl, reg


def order_cycle(dem, T, window=18):
    """Dominant gap between orders in the last `window` months, per pair."""
    out = np.ones(dem.shape[0], int)
    for i in range(dem.shape[0]):
        nz = np.flatnonzero(np.nan_to_num(dem[i, max(0, T - window):T]) > 0)
        if len(nz) >= 2:
            g = np.diff(nz)
            vals, cnt = np.unique(g, return_counts=True)
            out[i] = int(vals[cnt.argmax()])
    return out


def cycle_change(v):
    nz = np.flatnonzero(np.nan_to_num(v) > 0)
    if len(nz) < 12:
        return None, None
    def mode(x):
        g = np.diff(x)
        if len(g) == 0:
            return None
        vals, cnt = np.unique(g, return_counts=True)
        return int(vals[cnt.argmax()]) if cnt.max() / len(g) >= 0.6 else None
    early = nz[nz < nz[0] + 24]
    late = nz[nz >= T_HIST - 18]
    return mode(early), mode(late)


HOLIDAY_MONTH = {"North America": [7], "Europe": [8], "Asia Pacific": [2], "India": [11],
                 "Latin America": [12], "Middle East & Africa": [1, 6, 12]}


def holiday_zero_flags(P, dem, cyc, add):
    A = P.attrs
    for i in range(P.n):
        if cyc[i] != 1:
            continue
        for mo in HOLIDAY_MONTH.get(A.Region.iat[i], []):
            ts = [t for t in range(T_HIST) if int(MONTHS[t][5:]) == mo and P.row[i, t] and dem[i, t] == 0]
            if len(ts) >= 2:
                add(i, ts[-1], "Holiday / plant shutdown zero", "real_event",
                    f"No order in month {mo} in {len(ts)} years (regional shutdown)",
                    "Real and recurring - modelled via same-month-last-year features")
