"""Celeris Demand Forecasting & Planning Control Tower.

Run:  streamlit run dashboard/app.py
Reads only files written by `python run_pipeline.py` (outputs/).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

OUT = Path(__file__).resolve().parents[1] / "outputs"
st.set_page_config(page_title="Celeris Control Tower", page_icon="📈", layout="wide")

# ----------------------------------------------------------------------------- style
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FAMILIES = ["Brake & Safety Systems", "Chassis & Structural", "Electrical Assemblies", "Hydraulic Systems",
            "Powertrain Components", "Precision Machined Parts", "Thermal Management"]
REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
FAM_COLOR = dict(zip(FAMILIES, SERIES))
REG_COLOR = dict(zip(REGIONS, SERIES))
CH_COLOR = dict(zip(CHANNELS, SERIES))
HIST_C, FC_C, BAND_C = "#257de0", "#f47230", "rgba(244,114,48,0.18)"
GRID = "rgba(128,128,128,0.18)"
FC_START = "2026-11"

st.markdown("""<style>
.block-container{padding-top:1.4rem;}
div[data-testid="stMetricValue"]{font-size:1.6rem;}
.note{color:#666;font-size:0.85rem;}
</style>""", unsafe_allow_html=True)


def base_layout(fig, title=None, h=380, y_title=None):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=44 if title else 10, b=10),
                      title=dict(text=title, font=dict(size=15), x=0, xanchor="left", y=0.98, yanchor="top") if title else None,
                      hovermode="x unified",
                      legend=dict(orientation="h", yanchor="top", y=-0.13, x=0, title=None, font=dict(size=11)),
                      font=dict(size=12))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y_title, rangemode="tozero")
    return fig


def mark_forecast(fig):
    fig.add_vrect(x0=FC_START, x1="2028-05", fillcolor="rgba(128,128,128,0.06)", line_width=0, layer="below")
    fig.add_vline(x=FC_START, line_dash="dot", line_color="#888")
    fig.add_annotation(x=FC_START, y=1, yref="paper", text=" Forecast →", showarrow=False, xanchor="left",
                       font=dict(color="#666", size=11))
    return fig


# ----------------------------------------------------------------------------- data
@st.cache_data
def load():
    need = ["history_panel.csv", "forecast.csv"]
    if not all((OUT / f).exists() for f in need):
        return None
    d = {}
    d["hist"] = pd.read_csv(OUT / "history_panel.csv")
    d["fc"] = pd.read_csv(OUT / "forecast.csv")
    for name in ["anomaly_register", "data_quality_issues", "backtest_metrics", "backtest_predictions",
                 "macro_leadlag", "macro_best_leads", "macro_leadlag_stability", "ev_shift", "scenario_forecasts",
                 "procurement_plan_p90", "planner_exceptions", "feature_importance", "aggregate_band_ratios",
                 "submission"]:
        p = OUT / f"{name}.csv"
        d[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    d["stock"] = pd.read_csv(OUT / "clean" / "clean_stockouts.csv")
    d["master"] = pd.read_csv(OUT / "clean" / "clean_sku_master.csv", keep_default_na=False)
    d["dq"] = json.loads((OUT / "data_quality_report.json").read_text())
    d["bts"] = json.loads((OUT / "backtest_summary.json").read_text()) if (OUT / "backtest_summary.json").exists() else {}
    d["factors"] = json.loads((OUT / "rule_factors.json").read_text())
    return d


D = load()
if D is None:
    st.error("No pipeline outputs found. Run `python run_pipeline.py` first.")
    st.stop()
hist, fc = D["hist"], D["fc"]

# ----------------------------------------------------------------------------- shared filters
st.sidebar.title("Celeris Control Tower")
PAGES = {
    "Training data": ["Executive overview", "Data health", "Demand explorer", "Anomaly monitor",
                      "Stockouts & lost sales", "Macro drivers"],
    "Prediction": ["Forecast & accuracy", "What-if scenarios", "Procurement plan (P90)", "Lifecycle",
                   "Exception list", "Data download"],
}
part = st.sidebar.radio("Part", list(PAGES), horizontal=True)
page = st.sidebar.radio("View", PAGES[part], label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Filters (shared by every view)")
f_fam = st.sidebar.multiselect("Product family", FAMILIES)
sku_pool = sorted(hist[hist.Product_Family.isin(f_fam)].SKU_ID.unique() if f_fam else hist.SKU_ID.unique())
sku_pool = sorted(set(sku_pool) | set(fc[fc.Product_Family.isin(f_fam) if f_fam else fc.index == fc.index].SKU_ID))
f_sku = st.sidebar.multiselect("SKU", sku_pool)
f_reg = st.sidebar.multiselect("Region", REGIONS)
f_ch = st.sidebar.multiselect("Channel", CHANNELS)
f_cu = st.sidebar.multiselect("Customer", sorted(hist.Customer_Name.dropna().unique()))
filters = dict(Product_Family=f_fam, SKU_ID=f_sku, Region=f_reg, Sales_Channel=f_ch, Customer_Name=f_cu)
active_filters = {k: v for k, v in filters.items() if v}


def filt(df, cols=None):
    m = np.ones(len(df), bool)
    for k, v in active_filters.items():
        if k in df.columns and (cols is None or k in cols):
            m &= df[k].isin(v).values
    return df[m]


H, FC = filt(hist), filt(fc)
if active_filters:
    st.sidebar.info(f"{len(active_filters)} filter(s) active — {H[['SKU_ID','Region']].drop_duplicates().shape[0]} series")


def fmt(x, unit=""):
    if pd.isna(x):
        return "–"
    for div, s in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            return f"{unit}{x / div:,.2f}{s}"
    return f"{unit}{x:,.0f}"


def band_ratios():
    b = D["aggregate_band_ratios"]
    if b.empty:
        return None
    return b.set_index("h")


def agg_band(fcm):
    """Interval for an aggregate: single series -> its own P10/P90; otherwise empirical
    family-level backtest error ratios by horizon applied to the summed P50."""
    n_series = FC[["SKU_ID", "Region"]].drop_duplicates().shape[0]
    if n_series <= 1:
        return fcm.p10, fcm.p90, "series P10–P90"
    b = band_ratios()
    if b is None:
        return fcm.p10, fcm.p90, "sum of series P10–P90"
    hs = np.arange(1, len(fcm) + 1)
    q10 = b.q10.reindex(hs).ffill().values
    q90 = b.q90.reindex(hs).ffill().values
    return fcm.p50 * q10, fcm.p50 * q90, "backtest-calibrated 80% band"


def timeline(metric="units", title=None, h=400):
    """History (shipped + unconstrained) and forecast on one continuous timeline."""
    hc = "units" if metric == "units" else "revenue"
    dc = "demand" if metric == "units" else "demand_revenue"
    hm = H.groupby("Date")[[hc, dc]].sum()
    q = ("p10", "p50", "p90") if metric == "units" else ("revenue_p10", "revenue_p50", "revenue_p90")
    fcm = FC.groupby("Date")[list(q)].sum()
    fcm.columns = ["p10", "p50", "p90"]
    lo, hi, lbl = agg_band(fcm)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hm.index, y=hm[dc], name="Unconstrained demand", line=dict(color=HIST_C, width=2)))
    fig.add_trace(go.Scatter(x=hm.index, y=hm[hc], name="Shipped (actual)", line=dict(color="#8aa9cf", width=1.5,
                                                                                         dash="dot")))
    x = [hm.index[-1]] + list(fcm.index)
    fig.add_trace(go.Scatter(x=list(fcm.index) + list(fcm.index[::-1]), y=list(hi) + list(lo[::-1]), fill="toself",
                             fillcolor=BAND_C, line=dict(width=0), name=f"P10–P90 ({lbl})", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=[hm[dc].iloc[-1]] + list(fcm.p50), name="Forecast P50",
                             line=dict(color=FC_C, width=2.5, dash="dash")))
    unit = "Units" if metric == "units" else "Revenue (USD)"
    return mark_forecast(base_layout(fig, title, h, unit))


def mix_bar(col, colors, order, title):
    hh = H[H.Date >= "2025-11"].groupby(col).demand.sum().reindex(order).fillna(0)
    ff = FC.groupby(col).p50.sum().reindex(order).fillna(0)
    ff12 = FC[FC.Date <= "2027-10"].groupby(col).p50.sum().reindex(order).fillna(0)
    fig = go.Figure()
    for k in order:
        if hh.get(k, 0) == 0 and ff12.get(k, 0) == 0:
            continue
        fig.add_trace(go.Bar(name=k, x=["Last 12 months", "Next 12 months (P50)"], y=[hh[k], ff12[k]],
                             marker=dict(color=colors.get(k, "#999"), line=dict(color="white", width=2)),
                             hovertemplate=f"{k}<br>%{{x}}: %{{y:,.0f}} units<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig = base_layout(fig, title, 420, "Units")
    fig.update_layout(hovermode="closest", legend=dict(font=dict(size=10), y=-0.12))
    return fig


# ============================================================================= pages
st.title(page)
if active_filters:
    st.caption("Filtered: " + " · ".join(f"{k.replace('_', ' ')} = {', '.join(map(str, v[:3]))}{'…' if len(v) > 3 else ''}"
                                          for k, v in active_filters.items()))

# ----------------------------------------------------------------------------- executive overview
if page == "Executive overview":
    tot_fc = FC.p50.sum()
    last19 = H[H.Date >= "2025-04"].demand.sum()
    c = st.columns(5)
    c[0].metric("19-month forecast (P50)", fmt(tot_fc) + " units", f"{100 * (tot_fc / last19 - 1):+.1f}% vs last 19m")
    c[1].metric("Forecast revenue (P50)", fmt(FC.revenue_p50.sum(), "$"))
    c[2].metric("P10 – P90 units", f"{fmt(FC.p10.sum())} – {fmt(FC.p90.sum())}")
    c[3].metric("Next 12 months (P50)", fmt(FC[FC.Date <= "2027-10"].p50.sum()) + " units")
    if D["bts"]:
        c[4].metric("Backtest WAPE (model)", f"{100 * D['bts']['lgbm']['wape']:.1f}%",
                    f"{100 * (D['bts']['lgbm']['wape'] - D['bts']['seasonal_naive']['wape']):+.1f} pt vs seasonal naive",
                    delta_color="inverse")
    l, r = st.columns(2)
    l.plotly_chart(timeline("units", "Units — history into forecast"), width="stretch")
    r.plotly_chart(timeline("revenue", "Revenue (USD) — history into forecast"), width="stretch")
    a, b, cc = st.columns(3)
    a.plotly_chart(mix_bar("Product_Family", FAM_COLOR, FAMILIES, "Mix by family"), width="stretch")
    b.plotly_chart(mix_bar("Region", REG_COLOR, REGIONS, "Mix by region"), width="stretch")
    cc.plotly_chart(mix_bar("Sales_Channel", CH_COLOR, CHANNELS, "Mix by channel"), width="stretch")
    st.markdown('<p class="note">History line = unconstrained demand (stockouts corrected, see Anomaly monitor); '
                'dotted = what was actually shipped. Forecast = unconstrained demand, no supply limits.</p>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- data health
elif page == "Data health":
    dq = D["dq"]
    ba = dq["before_after"]
    issues = D["data_quality_issues"]
    c = st.columns(5)
    c[0].metric("Train rows", f"{ba['train_rows_clean']:,}", f"{ba['train_rows_clean'] - ba['train_rows_raw']:,} vs raw")
    c[1].metric("Issue types found", len(issues))
    c[2].metric("Rows touched", f"{issues.rows_affected.sum():,}")
    c[3].metric("Revenue corrected", fmt(ba["revenue_clean_total"], "$"),
                f"{100 * (ba['revenue_clean_total'] / ba['revenue_raw_total'] - 1):+.1f}% vs raw")
    chk = dq["checks"]
    c[4].metric("Integrity checks", f"{sum(chk.values())}/{len(chk)} pass")
    l, r = st.columns([3, 2])
    agg = issues.groupby(["category", "file"]).rows_affected.sum().reset_index()
    fig = go.Figure()
    cats = list(agg.category.unique())
    for i, f in enumerate(agg.file.unique()):
        s = agg[agg.file == f].set_index("category").rows_affected.reindex(cats).fillna(0)
        fig.add_trace(go.Bar(name=f, y=cats, x=s.values, orientation="h", marker_color=SERIES[i],
                             marker_line=dict(color="white", width=2)))
    fig.update_layout(barmode="stack")
    l.plotly_chart(base_layout(fig, "Rows affected by issue category and file", 360), width="stretch")
    comp = pd.DataFrame([
        ("Distinct SKU_ID values", ba["sku_ids_raw"], ba["sku_ids_clean"]),
        ("Distinct Region labels", ba["regions_raw"], ba["regions_clean"]),
        ("Distinct channel labels", ba["channels_raw"], ba["channels_clean"]),
        ("Distinct customer names", ba["customers_raw"], ba["customers_clean"]),
        ("Date formats", ba["date_formats_raw"], ba["date_formats_clean"]),
        ("Train rows", ba["train_rows_raw"], ba["train_rows_clean"]),
        ("Units total", ba["units_raw_total"], ba["units_clean_total"]),
        ("Revenue total (USD)", ba["revenue_raw_total"], ba["revenue_clean_total"]),
        ("Macro rows", ba["macro_rows_raw"], ba["macro_rows_clean"]),
    ], columns=["Measure", "Before", "After"])
    r.markdown("**Before vs after cleaning**")
    r.dataframe(comp.style.format({"Before": "{:,.0f}", "After": "{:,.0f}"}), hide_index=True,
                width="stretch")
    r.markdown("**Integrity checks**")
    r.dataframe(pd.DataFrame([(k.replace("_", " "), "✅ pass" if v else "❌ fail") for k, v in chk.items()],
                             columns=["Check", "Result"]), hide_index=True, width="stretch")
    st.markdown("**Issue log** (machine-readable: `outputs/data_quality_report.json`)")
    st.dataframe(issues[["file", "issue", "column", "rows_affected", "category", "action", "examples"]],
                 hide_index=True, width="stretch", height=420)
    # raw vs clean monthly units
    raw = H.groupby("Date")[["units", "demand"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raw.index, y=raw.units, name="Clean shipped units", line=dict(color=HIST_C, width=2)))
    fig.add_trace(go.Scatter(x=raw.index, y=raw.demand, name="Unconstrained demand", line=dict(color=FC_C, width=2)))
    st.plotly_chart(base_layout(fig, "Clean shipments vs unconstrained demand (gap = stockout correction)", 300, "Units"),
                    width="stretch")

# ----------------------------------------------------------------------------- demand explorer
elif page == "Demand explorer":
    lvl = st.radio("Drill level", ["Family", "SKU", "Region", "Customer"], horizontal=True)
    col = {"Family": "Product_Family", "SKU": "SKU_ID", "Region": "Region", "Customer": "Customer_Name"}[lvl]
    top = H.groupby(col).demand.sum().sort_values(ascending=False)
    keys = list(top.index[:8])
    if lvl == "SKU":
        st.caption("Showing the 8 largest SKUs in the current filter — narrow with the sidebar to drill further.")
    fig = go.Figure()
    for i, k in enumerate(keys):
        s = H[H[col] == k].groupby("Date").demand.sum()
        color = (FAM_COLOR.get(k) if col == "Product_Family" else REG_COLOR.get(k) if col == "Region" else SERIES[i])
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=str(k), line=dict(width=1.8, color=color)))
    st.plotly_chart(base_layout(fig, f"Unconstrained demand by {lvl.lower()}", 380, "Units"), width="stretch")
    l, r = st.columns(2)
    # seasonality: monthly index per year
    s = H.assign(Y=H.Date.str[:4], M=H.Date.str[5:].astype(int))
    s = s[~s.Y.isin(["2020"])]
    prof = s.groupby(["Y", "M"]).demand.sum().unstack(0)
    prof = prof / prof.mean()
    fig = go.Figure()
    for i, y_ in enumerate(prof.columns):
        fig.add_trace(go.Scatter(x=prof.index, y=prof[y_], name=y_, mode="lines",
                                 line=dict(width=1, color="rgba(37,125,224,%.2f)" % (0.25 + 0.1 * i))))
    fig.add_trace(go.Scatter(x=prof.index, y=prof.mean(1), name="Average", line=dict(width=3, color=FC_C)))
    fig.update_xaxes(tickvals=list(range(1, 13)), ticktext=list("JFMAMJJASOND"))
    l.plotly_chart(base_layout(fig, "Seasonality: month index by year (2020 excluded)", 340), width="stretch")
    # zero months heat: share of series with zero order by region x month
    z = H.assign(M=H.Date.str[5:].astype(int), zero=(H.demand == 0)).groupby(["Region", "M"]).zero.mean().unstack()
    fig = go.Figure(go.Heatmap(z=z.values * 100, x=list("JFMAMJJASOND"), y=z.index, colorscale=[[0, "#f4f8fd"], [1, "#0e3d7e"]],
                               colorbar=dict(title="% zero"), hovertemplate="%{y} %{x}: %{z:.0f}% of series had no order<extra></extra>"))
    r.plotly_chart(base_layout(fig, "Zero-order months: % of series with no order", 340), width="stretch")
    # ordering pattern + lifecycle table
    ser = H.groupby(["SKU_ID", "Region"]).agg(customer=("Customer_Name", "last"), months=("Date", "count"),
                                                zero_share=("demand", lambda x: (x == 0).mean()),
                                                avg_demand=("demand", "mean"), last_date=("Date", "max"))
    ser["intermittency"] = pd.cut(ser.zero_share, [-0.01, 0.05, 0.3, 0.55, 1],
                                  labels=["Smooth (monthly)", "Mostly monthly", "Every 2nd month", "Quarterly / lumpy"])
    m = D["master"].set_index("SKU_ID")[["Lifecycle_Status", "Powertrain_Application", "Launch_Date", "EOL_Date"]]
    ser = ser.join(m, on="SKU_ID").reset_index()
    l, r = st.columns([1, 2])
    ic = ser.intermittency.value_counts().reindex(ser.intermittency.cat.categories)
    fig = go.Figure(go.Bar(x=ic.index.astype(str), y=ic.values, marker_color=HIST_C, marker_line=dict(color="white", width=2)))
    l.plotly_chart(base_layout(fig, "Intermittency class (series count)", 320), width="stretch")
    r.markdown("**Series detail** (sortable)")
    r.dataframe(ser.sort_values("avg_demand", ascending=False), hide_index=True, width="stretch", height=300,
                column_config={"zero_share": st.column_config.ProgressColumn("Zero months", format="%.0f%%", min_value=0, max_value=1),
                               "avg_demand": st.column_config.NumberColumn("Avg demand / month", format="%.1f")})

# ----------------------------------------------------------------------------- anomaly monitor
elif page == "Anomaly monitor":
    reg = D["anomaly_register"]
    R = filt(reg)
    if f_fam:
        R = pd.concat([R, reg[reg.SKU_ID == "ALL"]])
    types = sorted(R.type.unique())
    default = [t for t in types if t not in ("Holiday / plant shutdown zero", "Missing row")]
    sel = st.multiselect("Anomaly types", types, default=default)
    R = R[R.type.isin(sel)]
    c = st.columns(4)
    c[0].metric("Flagged points", f"{len(R):,}")
    c[1].metric("Real events", f"{(R.classification == 'real_event').sum():,}")
    c[2].metric("Account changes", f"{(R.classification == 'account_change').sum():,}")
    c[3].metric("Suspect / data gaps", f"{R.classification.isin(['suspect', 'data_gap']).sum():,}")
    s = H.groupby("Date")[["units", "demand"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.demand, name="Unconstrained demand", line=dict(color=HIST_C, width=2)))
    fig.add_trace(go.Scatter(x=s.index, y=s.units, name="Shipped", line=dict(color="#8aa9cf", width=1.5, dash="dot")))
    pts = R[R.SKU_ID != "ALL"].dropna(subset=["Date"])
    CLS = {"real_event": ("Real event", SERIES[0]), "account_change": ("Account change", SERIES[6]),
           "suspect": ("Suspect", SERIES[1]), "data_gap": ("Data gap", "#999999")}
    n_series = H[["SKU_ID", "Region"]].drop_duplicates().shape[0]
    if n_series <= 3:
        # a single series: put the flags right on its line
        for cls, (lab, colr) in CLS.items():
            cc = pts[pts.classification == cls]
            if cc.empty:
                continue
            fig.add_trace(go.Scatter(x=cc.Date, y=s.demand.reindex(cc.Date).values, mode="markers", name=lab,
                                     marker=dict(size=11, color=colr, line=dict(color="white", width=2)),
                                     customdata=np.c_[cc.type, cc.reason, cc.action],
                                     hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br><i>%{customdata[2]}</i><extra></extra>"))
    for _, e in R[R.SKU_ID == "ALL"].drop_duplicates(["type", "Date"]).iterrows():
        fig.add_vline(x=e.Date, line_dash="dot", line_color="#bbb")
        fig.add_annotation(x=e.Date, y=1, yref="paper", text=e.type.split(" (")[0], showarrow=False, textangle=-90,
                           font=dict(size=9, color="#888"), xanchor="right", yanchor="top")
    ttl = "Demand series with flagged points" if n_series <= 3 else "Demand series (dotted lines = market-wide events)"
    fig = base_layout(fig, ttl, 340, "Units")
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    # dot matrix: anomaly type x month, size = number of series flagged
    cnt = pts.groupby(["Date", "type", "classification"]).size().reset_index(name="n")
    order = cnt.groupby("type").n.sum().sort_values().index.tolist()
    fig = go.Figure()
    for cls, (lab, colr) in CLS.items():
        cc = cnt[cnt.classification == cls]
        if cc.empty:
            continue
        fig.add_trace(go.Scatter(x=cc.Date, y=cc.type, mode="markers", name=lab,
                                 marker=dict(size=np.clip(4 + np.sqrt(cc.n) * 2.2, 6, 26), color=colr, opacity=0.85,
                                             line=dict(color="white", width=1)),
                                 customdata=cc.n, hovertemplate="%{y} · %{x}: %{customdata} series<extra></extra>"))
    fig = base_layout(fig, "Where and when anomalies occur (dot size = number of series flagged that month)",
                      max(260, 34 * len(order) + 90))
    fig.update_yaxes(categoryorder="array", categoryarray=order, rangemode="normal", gridcolor=GRID)
    fig.update_xaxes(range=[s.index.min(), s.index.max()])
    fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, width="stretch")
    l, r = st.columns([1, 2])
    tc = R.groupby(["classification", "type"]).size().reset_index(name="count").sort_values("count", ascending=False)
    l.markdown("**Register summary**")
    l.dataframe(tc, hide_index=True, width="stretch", height=380)
    r.markdown("**Anomaly register** — type, reason, action")
    r.dataframe(R[["Date", "SKU_ID", "Region", "Customer_Name", "type", "classification", "reason", "action", "units",
                   "adjusted"]].sort_values("Date", ascending=False), hide_index=True, width="stretch", height=380)
    st.markdown('<p class="note"><b>Errors vs events.</b> Unit/price/currency/sign errors are fixed in cleaning (see Data health). '
                'Real events stay in the history but are handled for modelling: stockouts → requested demand; shortage months missing from '
                'the stockout file → shipped ÷ fill rate; COVID, Nov–Dec 2022 pre-buy / Jan–Feb 2023 pay-back, strikes and one-off orders '
                '→ excluded from training; Red Sea delays → spread over Jan–Mar; holiday zeros → kept and modelled.</p>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- stockouts
elif page == "Stockouts & lost sales":
    so = D["stock"]
    so = so.merge(D["master"][["SKU_ID", "Product_Family"]], on="SKU_ID", how="left")
    S = filt(so)
    price = hist.groupby(["SKU_ID", hist.Date.str[:4]]).price.median()
    S = S.assign(price=[price.get((a, b[:4]), np.nan) for a, b in zip(S.SKU_ID, S.Date)])
    S["lost_revenue"] = S.Lost_Units * S.price
    c = st.columns(4)
    c[0].metric("Stockout events (in file)", f"{len(S):,}")
    c[1].metric("Units lost", fmt(S.Lost_Units.sum()))
    c[2].metric("Revenue lost", fmt(S.lost_revenue.sum(), "$"))
    c[3].metric("Avg fill rate", f"{S.Fill_Rate_Pct.mean():.0f}%")
    m = S.groupby(["Date", "Reason"]).Lost_Units.sum().unstack().fillna(0)
    fig = go.Figure()
    for i, rs in enumerate(m.columns):
        fig.add_trace(go.Bar(x=m.index, y=m[rs], name=rs, marker_color=SERIES[i], marker_line=dict(color="white", width=1)))
    fig.update_layout(barmode="stack")
    st.plotly_chart(base_layout(fig, "Lost units by month and cause", 360, "Units"), width="stretch")
    est = H[H.source == "shortage_estimated"]
    l, r = st.columns(2)
    g = H.groupby("Date")[["units", "demand"]].sum()
    g = g[(g.index >= "2020-10") & (g.index <= "2023-03")]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.index, y=g.demand, name="Unconstrained demand", line=dict(color=HIST_C, width=2)))
    fig.add_trace(go.Scatter(x=g.index, y=g.units, name="Shipped", fill="tonexty", fillcolor="rgba(236,70,71,0.15)",
                             line=dict(color="#ec4647", width=1.5)))
    l.plotly_chart(base_layout(fig, "Chip shortage window: shipped vs unconstrained (shaded = unmet)", 340, "Units"),
                   width="stretch")
    t = S.groupby("Product_Family").agg(events=("SKU_ID", "size"), lost=("Lost_Units", "sum"),
                                       lost_rev=("lost_revenue", "sum"), fill=("Fill_Rate_Pct", "mean")).reset_index()
    r.markdown("**By family**")
    r.dataframe(t.sort_values("lost", ascending=False), hide_index=True, width="stretch",
                column_config={"lost_rev": st.column_config.NumberColumn("Lost revenue", format="$%.0f"),
                               "fill": st.column_config.NumberColumn("Avg fill %", format="%.0f")})
    r.caption(f"Plus {len(est):,} Electrical Assemblies rows in Mar 2021–Sep 2022 that were constrained but missing "
              f"from the stockout file — estimated as shipped ÷ that month's fill rate "
              f"(+{(est.demand - est.units).sum():,.0f} units).")

# ----------------------------------------------------------------------------- macro drivers
elif page == "Macro drivers":
    ll = D["macro_leadlag"]
    fams = f_fam or FAMILIES
    ind = st.selectbox("Indicator", sorted(ll.indicator.unique()), index=sorted(ll.indicator.unique()).index("New_Vehicle_Orders_Index"))
    z = ll[(ll.indicator == ind) & ll.family.isin(fams)].pivot(index="family", columns="lag", values="corr")
    fig = go.Figure(go.Heatmap(z=z.values, x=[f"{c}m" for c in z.columns], y=z.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]],
                               colorbar=dict(title="corr"), hovertemplate="%{y}<br>lead %{x}: r = %{z:.2f}<extra></extra>",
                               text=np.round(z.values, 2), texttemplate="%{text}", textfont=dict(size=10)))
    st.plotly_chart(base_layout(fig, f"Lead/lag heatmap — {ind} leading family demand (3-month changes, 2021+)", 360),
                    width="stretch")
    best = D["macro_best_leads"]
    best = best[best.family.isin(fams)]
    w = best.pivot(index="family", columns="indicator", values="corr").round(2)
    lag = best.pivot(index="family", columns="indicator", values="lag")
    show = w.astype(str) + "  @" + lag.astype(str) + "m"
    l, r = st.columns([3, 2])
    l.markdown("**Best lead per family × indicator** (correlation @ lag)")
    l.dataframe(show, width="stretch")
    stab = D["macro_leadlag_stability"]
    stab = stab[stab.family.isin(fams) & stab.indicator.isin(["New_Vehicle_Orders_Index", "ISM_Manufacturing_PMI",
                                                              "Auto_Production_YoY_Pct"])]
    sp = stab.pivot_table(index=["family", "indicator"], columns="period", values=["lag", "corr"]).round(2)
    sp.columns = [f"{a} {b}" for a, b in sp.columns]
    r.markdown("**Is the lag stable?** best lag & r, 2021-23 vs 2024-26")
    r.dataframe(sp, width="stretch", height=330)
    ev = D["ev_shift"]
    fig = go.Figure()
    for i, ptn in enumerate(["ICE", "EV", "Universal"]):
        fig.add_trace(go.Scatter(x=ev.Date, y=ev[ptn] * 100, name=f"{ptn} share %", line=dict(color=SERIES[i], width=2)))
    l, r = st.columns([2, 1])
    l.plotly_chart(base_layout(fig, "Shift to electric: demand share by powertrain application", 320, "% of units"),
                   width="stretch")
    fi = D["feature_importance"].head(15)
    fig = go.Figure(go.Bar(y=fi.feature[::-1], x=fi.gain_share[::-1] * 100, orientation="h", marker_color=HIST_C))
    r.plotly_chart(base_layout(fig, "Model feature importance (% gain)", 320), width="stretch")

# ----------------------------------------------------------------------------- forecast & accuracy
elif page == "Forecast & accuracy":
    st.plotly_chart(timeline("units", "Forecast continues the history (P50 with P10–P90)", 420), width="stretch")
    mt = D["backtest_metrics"]
    if mt.empty:
        st.warning("No backtest outputs — run the pipeline without --fast.")
    else:
        bt = filt(D["backtest_predictions"].rename(columns={"family": "Product_Family", "region": "Region_bt"}),
                  cols=["Product_Family", "SKU_ID", "Sales_Channel", "Customer_Name"])
        if f_reg:
            bt = bt[bt.Region.isin(f_reg)]
        models = {"lgbm": "LightGBM global (ours)", "seasonal_naive": "Seasonal naive", "ma12": "12-month average",
                  "sba": "SBA (Croston)"}
        w = lambda d, m: np.abs(d[m] - d.actual).sum() / max(d.actual.sum(), 1e-9)
        b = lambda d, m: (d[m] - d.actual).sum() / max(d.actual.sum(), 1e-9)
        c = st.columns(5)
        for i, (k, v) in enumerate(models.items()):
            c[i].metric(f"WAPE — {v}", f"{100 * w(bt, k):.1f}%", f"bias {100 * b(bt, k):+.1f}%", delta_color="off")
        cov = ((bt.actual >= bt.p10) & (bt.actual <= bt.p90)).mean()
        c[4].metric("P10–P90 coverage", f"{100 * cov:.0f}%", "target 80%", delta_color="off")
        st.caption("Rolling-origin backtest: origins Mar-2023, Mar-2024, Mar-2025, each forecasting 19 months ahead; "
                   "actuals = unconstrained demand. WAPE = Σ|F−A| / ΣA, bias = Σ(F−A) / ΣA.")
        l, m_, r = st.columns(3)
        for col, (dim, lab) in zip([l, m_, r], [("Product_Family", "family"), ("Region", "region"), ("h", "horizon")]):
            rows = []
            for g, d in bt.groupby(dim):
                for k in ("lgbm", "seasonal_naive"):
                    rows.append(dict(g=g, model=models[k], wape=100 * w(d, k), bias=100 * b(d, k)))
            t = pd.DataFrame(rows)
            fig = go.Figure()
            for i, mdl in enumerate(t.model.unique()):
                tt = t[t.model == mdl]
                if dim == "h":
                    fig.add_trace(go.Scatter(x=tt.g, y=tt.wape, name=mdl, line=dict(color=SERIES[i], width=2),
                                             mode="lines+markers", marker=dict(size=8)))
                else:
                    fig.add_trace(go.Bar(y=tt.g, x=tt.wape, name=mdl, orientation="h", marker_color=SERIES[i],
                                         marker_line=dict(color="white", width=2)))
            fig = base_layout(fig, f"WAPE % by {lab}", 360)
            fig.update_layout(hovermode="closest", barmode="group")
            if dim == "h":
                fig.update_xaxes(title="months ahead")
            col.plotly_chart(fig, width="stretch")
        bias_t = []
        for dim in ("Product_Family", "Region"):
            for g, d in bt.groupby(dim):
                bias_t.append(dict(dimension=dim.replace("Product_", ""), group=g, wape=100 * w(d, "lgbm"),
                                   bias=100 * b(d, "lgbm"), coverage=100 * ((d.actual >= d.p10) & (d.actual <= d.p90)).mean()))
        st.markdown("**Model accuracy table** (WAPE / bias / P10–P90 coverage, %)")
        st.dataframe(pd.DataFrame(bias_t).round(1), hide_index=True, width="stretch")
    st.markdown("**Forecast table**")
    st.dataframe(FC[["Date", "SKU_ID", "Region", "Customer_Name", "Sales_Channel", "p10", "p50", "p90", "rule"]].round(1),
                 hide_index=True, width="stretch", height=300)

# ----------------------------------------------------------------------------- what-if
elif page == "What-if scenarios":
    sc = filt(D["scenario_forecasts"], cols=["Product_Family", "Region"])
    if sc.empty:
        st.warning("Scenario outputs missing — rerun the pipeline.")
    else:
        names = list(sc.scenario.unique())
        pick = st.multiselect("Compare scenarios", names, default=["Base", "PMI -3", "PMI +3"])
        piv = sc.groupby(["Date", "scenario"]).p50.sum().unstack()
        base_tot = piv["Base"].sum()
        c = st.columns(len(names))
        for i, n in enumerate(names):
            c[i].metric(n, fmt(piv[n].sum()), f"{100 * (piv[n].sum() / base_tot - 1):+.1f}%" if n != "Base" else None)
        hh = H.groupby("Date").demand.sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hh.index[-24:], y=hh.values[-24:], name="History", line=dict(color="#999", width=2)))
        for i, n in enumerate(pick):
            fig.add_trace(go.Scatter(x=piv.index, y=piv[n], name=n, line=dict(color=SERIES[i], width=2,
                                                                                dash=None if n == "Base" else "dash")))
        st.plotly_chart(mark_forecast(base_layout(fig, "Scenario forecasts (P50 units)", 400, "Units")),
                        width="stretch")
        fam = sc.groupby(["Product_Family", "scenario"]).p50.sum().unstack()
        delta = (fam.div(fam["Base"], axis=0) - 1) * 100
        fig = go.Figure()
        for i, n in enumerate([x for x in names if x != "Base"]):
            fig.add_trace(go.Bar(y=delta.index, x=delta[n], name=n, orientation="h", marker_color=SERIES[i]))
        fig = base_layout(fig, "Impact vs base by family (%)", 380)
        fig.update_layout(barmode="group", hovermode="closest")
        fig.update_yaxes(rangemode="normal")
        st.plotly_chart(fig, width="stretch")
        st.caption("Each scenario shifts one indicator over the whole forecast window (Nov-2026 → May-2028) and re-runs "
                   "the trained model, so impacts follow the learned lead/lag relationships. Filters: family and region apply.")

# ----------------------------------------------------------------------------- procurement
elif page == "Procurement plan (P90)":
    pr = filt(D["procurement_plan_p90"], cols=["Product_Family", "SKU_ID"])
    horizon = st.slider("Months to plan", 3, 19, 6)
    months = sorted(pr.Date.unique())[:horizon]
    pr = pr[pr.Date.isin(months)]
    c = st.columns(3)
    c[0].metric("Plan quantity (P90)", fmt(pr.procure_qty_p90.sum()) + " units")
    c[1].metric("Expected demand (P50)", fmt(pr.p50.sum()) + " units")
    c[2].metric("Safety buffer", fmt(pr.safety_buffer.sum()) + " units",
                f"{100 * pr.safety_buffer.sum() / max(pr.p50.sum(), 1):.0f}% of P50", delta_color="off")
    m = pr.groupby(["Date", "Product_Family"]).procure_qty_p90.sum().unstack().reindex(columns=FAMILIES).fillna(0)
    fig = go.Figure()
    for f in m.columns:
        if m[f].sum() > 0:
            fig.add_trace(go.Bar(x=m.index, y=m[f], name=f, marker_color=FAM_COLOR[f], marker_line=dict(color="white", width=2)))
    fig.update_layout(barmode="stack")
    st.plotly_chart(base_layout(fig, "P90 procurement quantity by family", 360, "Units"), width="stretch")
    tab = pr.pivot_table(index=["SKU_ID", "Product_Family"], columns="Date", values="procure_qty_p90", aggfunc="sum").round(0)
    tab["Total"] = tab.sum(1)
    st.markdown("**SKU × month plan (all regions, P90 units)** — covers demand in 9 of 10 months per series")
    st.dataframe(tab.sort_values("Total", ascending=False), width="stretch", height=380)
    st.download_button("Download plan (CSV)", tab.to_csv().encode(), "procurement_plan_p90.csv", "text/csv")

# ----------------------------------------------------------------------------- lifecycle
elif page == "Lifecycle":
    m = D["master"]
    lc = m[(m.Lifecycle_Status != "Active") | (m.Replaces_SKU != "") | (m.Launch_Date != m.Launch_Date_Master)]
    st.markdown("**SKUs with lifecycle events**")
    st.dataframe(lc[["SKU_ID", "Product_Family", "SKU_Description", "Powertrain_Application", "Launch_Date",
                     "Launch_Date_Master", "EOL_Date", "Replaces_SKU", "Lifecycle_Status"]],
                 hide_index=True, width="stretch")
    pairs = m[m.Replaces_SKU != ""][["Replaces_SKU", "SKU_ID", "Launch_Date"]].values.tolist()
    opts = [f"{a} → {b} (launch {c})" for a, b, c in pairs]
    pick = st.selectbox("Predecessor → successor", opts, index=len(opts) - 1)
    a, b = pick.split(" → ")[0], pick.split(" → ")[1].split(" ")[0]
    fig = go.Figure()
    for i, s in enumerate([a, b]):
        hh = hist[hist.SKU_ID == s].groupby("Date").demand.sum()
        ff = fc[fc.SKU_ID == s].groupby("Date")[["p10", "p50", "p90"]].sum()
        fig.add_trace(go.Scatter(x=hh.index, y=hh.values, name=f"{s} history", line=dict(color=SERIES[i], width=2)))
        if len(ff):
            fig.add_trace(go.Scatter(x=ff.index, y=ff.p50, name=f"{s} forecast", line=dict(color=SERIES[i], width=2, dash="dash")))
    st.plotly_chart(mark_forecast(base_layout(fig, f"{a} hand-over to {b} (all regions)", 380, "Units")),
                    width="stretch")
    f = D["factors"]
    st.markdown(f"**Rules learned from past hand-overs** — successor reaches its mature level at "
                f"**{f['succ_ratio']:.2f}×** the predecessor's volume; predecessor runs at **{f['overlap']:.0%}** between "
                f"successor launch and EOL; ramp-up (share of mature level, months 1–12): "
                + ", ".join(f"{x:.0%}" for x in f["ramp_curve"]) + ". Forecast is 0 after EOL and before launch.")

# ----------------------------------------------------------------------------- exceptions
elif page == "Exception list":
    ex = filt(D["planner_exceptions"], cols=["SKU_ID", "Region"])
    if f_fam:
        ex = ex[ex.SKU_ID.str[:3].isin({s[:3] for s in hist[hist.Product_Family.isin(f_fam)].SKU_ID.unique()})]
    ex["kind"] = ex.reason.str.split(":").str[0].str.split(" \\(").str[0].str.replace(r"Next 12m.*", "Big change vs last year", regex=True)
    kinds = ex.kind.value_counts()
    c = st.columns(min(len(kinds), 6) or 1)
    for i, (k, v) in enumerate(kinds.head(6).items()):
        c[i].metric(k, v)
    st.dataframe(ex.drop(columns="kind"), hide_index=True, width="stretch", height=520,
                 column_config={"change_pct": st.column_config.NumberColumn("Δ vs last 12m %", format="%+.0f"),
                                "band_width_pct": st.column_config.NumberColumn("P10–P90 width % of P50", format="%.0f")})

# ----------------------------------------------------------------------------- downloads
elif page == "Data download":
    st.markdown("All files are produced by `python run_pipeline.py`. Filtered extracts respect the sidebar filters.")
    sub = D["submission"]
    c = st.columns(3)
    c[0].download_button("submission.csv (test format)", sub.to_csv(index=False).encode(), "submission.csv", "text/csv")
    c[1].download_button("Forecast P10/P50/P90 (filtered)", FC.to_csv(index=False).encode(), "forecast_filtered.csv", "text/csv")
    c[2].download_button("Clean history + unconstrained demand (filtered)", H.to_csv(index=False).encode(),
                         "history_filtered.csv", "text/csv")
    c = st.columns(3)
    c[0].download_button("Anomaly register", D["anomaly_register"].to_csv(index=False).encode(), "anomaly_register.csv")
    c[1].download_button("Data-quality report (JSON)", json.dumps(D["dq"], indent=2, default=str).encode(),
                         "data_quality_report.json", "application/json")
    c[2].download_button("Backtest metrics", D["backtest_metrics"].to_csv(index=False).encode(), "backtest_metrics.csv")
    st.markdown("**Files in `outputs/`**")
    files = [(str(p.relative_to(OUT)), f"{p.stat().st_size / 1e6:.2f} MB") for p in sorted(OUT.rglob("*.*"))]
    st.dataframe(pd.DataFrame(files, columns=["file", "size"]), hide_index=True, width="stretch")
