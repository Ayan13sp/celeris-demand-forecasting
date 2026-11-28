"""One-command pipeline: raw files -> clean data -> anomalies -> backtest -> forecast -> outputs.

    python run_pipeline.py            # full run (~5-8 min)
    python run_pipeline.py --fast     # skip backtest (uses previous metrics if present)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from . import clean, config as C, demand, drivers, forecast as F
from .demand import MONTHS, MIDX, T_HIST
from .features import FeatureBuilder

BIAS_K = 1.03  # calibration uplift from rolling backtest (median objective under-forecasts totals)


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def run(fast=False, rounds=600, macro_sensitivity=False):
    out = C.OUT
    (out / "clean").mkdir(parents=True, exist_ok=True)

    # 1. cleaning --------------------------------------------------------------
    log("cleaning raw files")
    cl = clean.run()
    sales, master, macro, events, stock, test = (cl[k] for k in ("sales", "master", "macro", "events", "stockouts", "test"))
    sales.to_csv(out / "clean" / "clean_sales.csv", index=False)
    master.to_csv(out / "clean" / "clean_sku_master.csv", index=False)
    macro.to_csv(out / "clean" / "clean_macro_indicators.csv", index=False)
    events.to_csv(out / "clean" / "clean_events.csv", index=False)
    stock.to_csv(out / "clean" / "clean_stockouts.csv", index=False)

    # 2. unconstrained demand + anomalies -------------------------------------
    log("building demand panel and anomaly register")
    P, dem, y, src, excl, reg = demand.build(sales, test, master, stock, events)
    reg.to_csv(out / "anomaly_register.csv", index=False)
    A = P.attrs
    hist = []
    for t in range(T_HIST):
        m = P.row[:, t] | ~np.isnan(dem[:, t])
        idx = np.flatnonzero(m)
        hist.append(pd.DataFrame(dict(Date=MONTHS[t], pair=idx, units=P.units[idx, t], demand=dem[idx, t],
                                      y_model=y[idx, t], source=src[idx, t], price=P.price[idx, t])))
    hist = pd.concat(hist, ignore_index=True)
    hist = hist.join(A[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name", "Powertrain_Application"]],
                     on="pair")
    # customer as recorded that month (accounts can switch)
    cm = sales.set_index(["Date", "SKU_ID", "Region"]).Customer_Name
    keys = pd.MultiIndex.from_arrays([hist.Date, hist.SKU_ID, hist.Region])
    hist["Customer_Name"] = pd.Series(cm.reindex(keys).values, index=hist.index).fillna(hist.Customer_Name)
    lp = sales.groupby(["SKU_ID", "Year"]).list_price.first()
    lk = pd.MultiIndex.from_arrays([hist.SKU_ID, hist.Date.str[:4].astype(int)])
    hist["price"] = hist.price.fillna(pd.Series(lp.reindex(lk).values, index=hist.index))
    hist["revenue"] = hist.units * hist.price
    hist["demand_revenue"] = hist.demand * hist.price
    hist.drop(columns="pair").to_csv(out / "history_panel.csv", index=False)

    # 3. drivers ----------------------------------------------------------------
    log("macro lead/lag analysis")
    ll = drivers.leadlag(P, dem, excl, macro)
    ll.to_csv(out / "macro_leadlag.csv", index=False)
    drivers.best_leads(ll).to_csv(out / "macro_best_leads.csv", index=False)
    drivers.stability(P, dem, excl, macro).to_csv(out / "macro_leadlag_stability.csv", index=False)
    drivers.ev_shift(P, dem, macro).to_csv(out / "ev_shift.csv", index=False)

    fb = FeatureBuilder(P, dem, y, macro, excl=excl)
    factors = F.estimate_factors(fb)
    (out / "rule_factors.json").write_text(json.dumps({k: v for k, v in factors.items() if k != "ramp"}, indent=2))

    # 4. backtest -----------------------------------------------------------------
    if not fast:
        log("rolling-origin backtest (3 origins x 19 months)")
        bt = F.backtest(fb, rounds=rounds)
        bt["lgbm"] *= BIAS_K
        bt["p10"] *= BIAS_K
        bt["p90"] *= BIAS_K
        bt = bt.join(A[["SKU_ID", "Region", "Sales_Channel", "Customer_Name"]], on="pair")
        bt.drop(columns="pair").to_csv(out / "backtest_predictions.csv", index=False)
        mt, cov = F.metrics_table(bt)
        mt.to_csv(out / "backtest_metrics.csv", index=False)
        # empirical aggregate-band ratios (family x month level) by horizon
        g = bt.groupby(["origin", "family", "Date", "h"])[["actual", "lgbm"]].sum().reset_index()
        g["ratio"] = g.actual / g.lgbm
        bands = g.groupby("h").ratio.quantile([0.1, 0.9]).unstack().rename(columns={0.1: "q10", 0.9: "q90"})
        bands.reset_index().to_csv(out / "aggregate_band_ratios.csv", index=False)
        summ = mt[mt.dimension == "overall"].set_index("model")[["wape", "bias"]].to_dict("index")
        summ["p10_p90_coverage"] = cov
        summ["raw_model_before_bias_k"] = dict(wape=F.wape(bt.actual, bt.lgbm / BIAS_K),
                                               bias=F.bias(bt.actual, bt.lgbm / BIAS_K))
        summ["bias_k"] = BIAS_K
        (out / "backtest_summary.json").write_text(json.dumps(summ, indent=2))
        log(f"backtest overall: {json.dumps(summ)}")

    if macro_sensitivity and not fast:
        log("macro sensitivity backtest (macro frozen at each origin)")
        bf = F.backtest(fb, rounds=rounds, freeze_macro=True)
        res = {}
        for o, g in [("all", bf)] + list(bf.groupby("origin")):
            g0 = bt[bt.origin == o] if o != "all" else bt
            res[o] = dict(wape_realised_macro=F.wape(g0.actual, g0.lgbm),
                          wape_frozen_macro=F.wape(g.actual, g.lgbm * BIAS_K),
                          bias_frozen_macro=F.bias(g.actual, g.lgbm * BIAS_K),
                          wape_seasonal_naive=F.wape(g.actual, g.seasonal_naive))
        (out / "backtest_macro_sensitivity.json").write_text(json.dumps(res, indent=2))
        log(f"macro sensitivity: {json.dumps(res['all'])}")

    # 5. final model ----------------------------------------------------------------
    log("training final model on all history")
    T = T_HIST - 1
    gm = F.GlobalModel(fb, rounds=rounds, quantiles=True).fit(F.train_origins(T), max_t=T)
    imp = pd.Series(gm.m50.feature_importance("gain"), index=gm.cols).sort_values(ascending=False)
    (imp / imp.sum()).rename("gain_share").reset_index().rename(columns={"index": "feature"}).to_csv(
        out / "feature_importance.csv", index=False)
    pairs = np.arange(P.n)
    df, pred, st = gm.predict(T, pairs, list(range(1, C.HORIZON + 1)))
    for k in pred:
        pred[k] = pred[k] * BIAS_K
    pred = F.new_launch_forecast(fb, T, df, pred, factors)
    pred, why = F.apply_rules(fb, T, df, pred, factors=factors, st=st)
    fc = pd.DataFrame(dict(Date=[MONTHS[t] for t in df.t.values], pair=df.pair.values, h=df.h.values,
                           p10=pred["p10"], p50=pred["p50"], p90=pred["p90"], rule=why,
                           cycle=df.cycle.values, on_cycle=df.on_cycle.values))
    fc = fc.join(A[["SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name", "Powertrain_Application",
                    "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]], on="pair")
    # prices: 2026 list price grown by announced increases
    lp26 = sales[sales.Year == 2026].groupby("SKU_ID").list_price.median()
    rep = A.drop_duplicates("SKU_ID").set_index("SKU_ID").Replaces_SKU
    lp26 = lp26.reindex(A.SKU_ID.unique())
    lp26 = lp26.fillna(rep.reindex(lp26.index).map(lp26))
    mult = {2026: 1.0, 2027: 1.045, 2028: 1.045 * 1.04}
    fc["price"] = fc.SKU_ID.map(lp26) * fc.Date.str[:4].astype(int).map(mult)
    for q in ("p10", "p50", "p90"):
        fc[f"revenue_{q}"] = fc[q] * fc.price
    # keep only rows requested in test (+ zeros outside lifecycle are implied)
    tk = test[["Date", "SKU_ID", "Region"]].assign(in_test=True)
    fc = fc.merge(tk, on=["Date", "SKU_ID", "Region"], how="left")
    fc["in_test"] = fc.in_test.fillna(False).astype(bool)
    fc = fc[fc.in_test | (fc.p50 > 0)].drop(columns=["in_test", "pair"])
    fc.to_csv(out / "forecast.csv", index=False)

    sub = test[["Date", "SKU_ID", "Region"]].merge(fc[["Date", "SKU_ID", "Region", "p50"]], how="left",
                                                    on=["Date", "SKU_ID", "Region"])
    sub["Units_Sold_Forecast"] = np.round(sub.p50.fillna(0)).clip(lower=0).astype(int)
    sub.drop(columns="p50").to_csv(out / "submission.csv", index=False)
    log(f"submission rows {len(sub)} (test {len(test)}), total units {sub.Units_Sold_Forecast.sum():,}")

    # 5b. what-if scenarios: shift a macro indicator over the forecast window and re-predict
    log("what-if scenarios")
    scen = [("Base", None, 0), ("PMI -3", "ISM_Manufacturing_PMI", -3), ("PMI +3", "ISM_Manufacturing_PMI", 3),
            ("Vehicle orders -5", "New_Vehicle_Orders_Index", -5), ("Vehicle orders +5", "New_Vehicle_Orders_Index", 5),
            ("Auto production -3pt", "Auto_Production_YoY_Pct", -3), ("EV adoption +10", "EV_Adoption_Index", 10)]
    srows = []
    for name, col, delta in scen:
        mac2 = macro.copy()
        if col:
            mac2.loc[mac2.Date >= C.FC_START, col] += delta
        gm.fb = FeatureBuilder(P, dem, y, mac2, excl=excl)
        d2, p2, st2 = gm.predict(T, pairs, list(range(1, C.HORIZON + 1)))
        for k in p2:
            p2[k] = p2[k] * BIAS_K
        p2 = F.new_launch_forecast(gm.fb, T, d2, p2, factors)
        p2, _ = F.apply_rules(gm.fb, T, d2, p2, factors=factors, st=st2)
        s = pd.DataFrame(dict(Date=[MONTHS[t] for t in d2.t.values], p50=p2["p50"],
                              Product_Family=A.Product_Family.values[d2.pair.values],
                              Region=A.Region.values[d2.pair.values]))
        s = s.groupby(["Date", "Product_Family", "Region"]).p50.sum().reset_index().assign(scenario=name)
        srows.append(s)
    gm.fb = fb
    pd.concat(srows).to_csv(out / "scenario_forecasts.csv", index=False)

    # 6. planner outputs ------------------------------------------------------------------
    proc = fc.groupby(["SKU_ID", "Product_Family", "Date"])[["p50", "p90"]].sum().reset_index()
    proc["safety_buffer"] = proc.p90 - proc.p50
    proc.rename(columns={"p90": "procure_qty_p90"}).to_csv(out / "procurement_plan_p90.csv", index=False)
    exceptions(hist, fc, reg).to_csv(out / "planner_exceptions.csv", index=False)

    # 7. data-quality report ---------------------------------------------------------------
    dq = cl["dq"]
    dq.to_csv(out / "data_quality_issues.csv", index=False)
    report = dict(
        generated=pd.Timestamp.now().isoformat(timespec="seconds"),
        before_after=cl["before_after"],
        issues=dq.to_dict("records"),
        anomaly_summary=reg.groupby(["classification", "type"]).size().rename("n").reset_index().to_dict("records"),
        checks=dict(
            one_row_per_key=bool(~sales.duplicated(["Date", "SKU_ID", "Region"]).any()),
            revenue_reconciles=bool(np.allclose(sales.Revenue_USD.fillna(0),
                                                (sales.Units_Sold * sales.list_price).round(2).fillna(0), atol=0.02)),
            submission_rows_match_test=bool(len(sub) == len(test)),
            submission_non_negative_int=bool((sub.Units_Sold_Forecast >= 0).all()),
        ),
    )
    (out / "data_quality_report.json").write_text(json.dumps(report, indent=2, default=str))
    log("done")
    return report


def exceptions(hist, fc, reg):
    """Series a planner should look at: big jumps vs last year, wide bands, lifecycle and account events."""
    last12 = hist[hist.Date > "2025-10"].groupby(["SKU_ID", "Region"]).demand.sum()
    next12 = fc[fc.Date <= "2027-10"].groupby(["SKU_ID", "Region"]).agg(p50=("p50", "sum"), p10=("p10", "sum"),
                                                                          p90=("p90", "sum"))
    e = next12.join(last12.rename("last12"), how="left").reset_index()
    e["change_pct"] = 100 * (e.p50 / e.last12.replace(0, np.nan) - 1)
    e["band_width_pct"] = 100 * (e.p90 - e.p10) / e.p50.replace(0, np.nan)
    rows = []
    for _, r in e.iterrows():
        why = []
        if abs(r.change_pct) >= 25 if pd.notna(r.change_pct) else False:
            why.append(f"Next 12m {r.change_pct:+.0f}% vs last 12m")
        if pd.notna(r.band_width_pct) and r.band_width_pct >= 150:
            why.append("Very uncertain (P10-P90 wider than 1.5x P50)")
        if why:
            rows.append(dict(SKU_ID=r.SKU_ID, Region=r.Region, last12=r.last12, next12_p50=r.p50,
                             change_pct=r.change_pct, band_width_pct=r.band_width_pct, reason="; ".join(why)))
    ev = reg[reg.type.isin(["Lost account", "Ordering-cycle change", "Customer switch"])]
    for _, r in ev.iterrows():
        rows.append(dict(SKU_ID=r.SKU_ID, Region=r.Region, reason=f"{r.type}: {r.reason}"))
    lc = fc[fc.rule.fillna("").str.contains("EOL|launch|successor|retooling")]
    for (s, rg), d in lc.groupby(["SKU_ID", "Region"]):
        rows.append(dict(SKU_ID=s, Region=rg, reason="Lifecycle / event rule in window: " + ", ".join(sorted(set(
            x for v in d.rule for x in v.split("; ") if x)))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip backtest")
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--macro-sensitivity", action="store_true",
                    help="also re-run the backtest with macro frozen at each origin (+~4 min)")
    a = ap.parse_args()
    run(fast=a.fast, rounds=a.rounds, macro_sensitivity=a.macro_sensitivity)


if __name__ == "__main__":
    main()
