# Celeris Automobili Industrial: Demand Forecasting & Planning Control Tower

This project contains the following:
- An end-to-end pipeline that cleans the raw ERP extract, separates data errors from real events and rebuilds unconstrained demand.
- Monthly demand forecasts for 3,068 SKU-region series for Nov-2026 → May-2028, as P10 / P50 / P90.
- A Streamlit control tower with 12 views. These are the 5 required views plus all 7 optional views.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # tested on Python 3.11.15, macOS
pip install -r requirements.txt                          # exact versions used for the submission
python run_pipeline.py            # ≈ 9 min: cleaning → anomalies → backtest → forecast → outputs/
streamlit run dashboard/app.py    # opens the control tower at http://localhost:8501
pytest -q                         # unit tests, plus output checks once the pipeline has run
```

Options:
* `python run_pipeline.py --fast` skips the rolling backtest (≈ 4 min). The dashboard then keeps the backtest files from the previous run.
* `python run_pipeline.py --macro-sensitivity` re-runs the backtest a second time, with the macro indicators frozen at each origin (+≈ 4 min). It writes `outputs/backtest_macro_sensitivity.json` (see [Validation design and limits](#6-validation-design-and-limits)).

**Input data.** The pipeline reads the 7 provided files from `student_data/`: `train.csv`, `test.csv`, `sku_master.csv`, `macro_indicators.csv`, `events_calendar.csv`, `inventory_stockouts.csv` and `sample_submission.csv`. If the folder is not in the archive, copy the hackathon data files there unchanged. The archive already contains `outputs/` from the final run, so `streamlit run dashboard/app.py` works immediately without re-running the pipeline. The dashboard reads only files in `outputs/`, so nothing in it is typed by hand.

**Submission file:** `outputs/submission.csv` has 58,219 rows and 4 columns: `Date, SKU_ID, Region, Units_Sold_Forecast`. Its keys and row order are exactly those of `test.csv`, and it has no duplicate or missing keys. Every forecast is a non-negative integer, with no blanks, NaN or Inf. The file is plain ASCII/UTF-8 with no BOM and LF line endings.

**Reproducibility.** LightGBM runs with a fixed seed (`seed=7`). Two full runs on the same machine, a day apart, produced byte-identical submissions:

`sha256(outputs/submission.csv) = aa13f72d9e9e2f6b6b79dcc6111d18ff01d8ffefb57bbeef356ea08124db5e65`

Other CPUs or library versions may differ slightly in the last unit, because tree-split ties and floating-point summation order can vary.

## Repository layout

| Path | What it does |
|---|---|
| `src/celeris/clean.py` | Workstream 1. Profiles and cleans every file and logs each issue to a data-quality log. |
| `src/celeris/demand.py` | Workstream 2. Builds the SKU-region × month panel and unconstrained demand, and writes the anomaly register. |
| `src/celeris/features.py` | Workstream 3. Builds the features for the direct multi-horizon model. |
| `src/celeris/drivers.py` | Workstream 3. Runs the macro lead/lag scan, the stability check, the EV-shift analysis and the macro-driver feature. |
| `src/celeris/forecast.py` | Workstream 4. Contains the baselines, the global LightGBM model, the business rules and the rolling backtest. |
| `src/celeris/pipeline.py` | Runs everything with one command and writes all outputs. |
| `dashboard/app.py` | Workstream 5. The Streamlit app. |
| `tests/test_pipeline.py` | Unit tests for the cleaning rules and metrics, plus integrity tests on the outputs. |

## 1. Cleaning (Workstream 1)

The issue log lives in `outputs/data_quality_report.json` (machine-readable) and `outputs/data_quality_issues.csv`. It records 30+ issue types with rows affected, the action taken and examples. The main fixes are below.

| Issue | Rows | Fix |
|---|---|---|
| Exact duplicates / Record_ID reloads | 2,946 / 736 | Drop the duplicate. For reloads, keep the latest `Load_Timestamp`. |
| 29 date formats (`01/2019`, `Jan-2019`, `2019-01-01`, …) | 9,821 | Parse to `YYYY-MM`. |
| Year typo `2062` | 30 | Take the year from the `Year` column and `Load_Timestamp`. |
| Year/Month disagree with Date | 246 | Trust `Date` (rule 1). |
| SKU_ID variants (`bss-001`, `BSS001`, `BSS_001`, `BSS-1`) | 3,683 | Normalise to `AAA-NNN`. 2,659 variants become 598 SKUs. |
| Region / channel / customer label variants | 6,117 / 3,683 / 2,455 | Map to 6 regions and 4 channels. Fuzzy-match customer typos to the 12 real customers. |
| Missing Region | 737 | Infer from SKU, customer and the single empty slot that month (736 rows). Drop 1 ambiguous row. |
| Negative units | 491 | Treat as a sign error: the stockout file shows the same quantity shipped as a positive. |
| Units ×10 / ×100 | 368 | Use units = revenue ÷ list price, which revenue confirms. |
| Units blank | 2,545 recovered, 450 → 0, 332 left missing | Recover from revenue where possible. Price 0 with revenue 0 is the "no order" signature, so set to 0. The rest stay missing, not zero (rule 3). |
| Price in cents (×100), India ×10, Europe in EUR (×0.89), price 0 | 614 / 385 / 498 / 295 | Replace with the SKU list price for that year. Add the 6% surcharge for Jul–Dec 2022 (EV-027). |
| Revenue ≠ units × price | 964 | Recompute. Every clean row now reconciles exactly. |
| Macro data: YoY stored as fraction (2019), PMI 4.79, duplicate 2022-06, blanks | 12 / 1 / 2 / 5 | Multiply by 100; multiply by 10; average the two rows; interpolate. |
| Master data vs transactions | 2 | PMP-004 has the wrong BU in the master. BSS-018 sells 4 months before its master launch date, so take the launch date from the transactions. |

The result is one clean row per Date-SKU-Region, with 244,565 rows in `outputs/clean/clean_sales.csv`.

## 2. Anomalies and unconstrained demand (Workstream 2)

The register is `outputs/anomaly_register.csv`. Each row has a type, a classification (`real_event` / `account_change` / `suspect` / `data_gap`), a reason and the action taken.

* **Stockouts in the file (5,830 rows).** Rule 7 asks for unconstrained demand, which is what customers requested, so demand is set to `Requested_Units`. That adds 95k units over shipments. `Backordered_Units` are shipped the following month, so they are subtracted from the next month's shipments; otherwise the same demand would be counted twice. That removes 13k units across 1,048 rows. The subtraction is skipped when the next month is itself a stockout row, because its `Requested_Units` already excludes the carried-in units.
* **Stockouts missing from the file (1,643 rows).** During the chip shortage (EV-019, Mar-2021 → Sep-2022), many Electrical Assemblies rows that shipped are not in the stockout file. Evidence that they were constrained anyway: compare shipped units with the same series' normal order size (2019-03..2020-01 and 2023). The table shows the median ratio for each group of rows.

  | Rows | Median shipped ÷ normal |
  |---|---|
  | ELA, shortage months, listed in stockout file | 0.68 |
  | ELA, shortage months, **not** listed | **0.70** |
  | ELA, the 5 months just outside the shortage | 1.00 |
  | Other families, same shortage months | 0.94 |

  So the unlisted rows were rationed like the listed ones. Their demand is estimated as shipped ÷ that month's fill rate, measured on the listed ELA rows. Those rates range from 48% to 90% by month, and months at ≥ 97% are left alone. This adds 24k units.
* **Net effect:** unconstrained demand is 0.9% above shipments over 2019–2026. The adjustment is concentrated in ELA during 2021–22. Every adjusted row is in the register, with its before and after values.
* **Excluded from training but kept in history:**
  * COVID lockdown and recovery months, by region.
  * The Nov–Dec 2022 pre-buy before the 9% price rise, and the Jan–Feb 2023 pay-back.
  * The Nexon Europe strike.
  * 454 one-off order spikes. These are more than 3.5× the series' typical order, and their revenue reconciles, so they are real orders and not unit errors.
* **Red Sea delay.** Export orders to Europe and MEA slipped from Jan–Feb 2024 into Mar 2024. Demand is spread evenly over the three months, keeping the total.
* **Kept and modelled.**
  * Holiday and shutdown zeros sit in the same calendar month every year: NA July, EU August, APAC February, India November, LatAm December, MEA Jan/Jun/Dec. Note that MEA zeros do *not* follow Ramadan.
  * Customer ordering cycles of 1, 2 or 3 months, including 27 series that changed cycle.
  * 23 customer switches.
  * The Helios India capacity step-up from Sep-2025.
* **Lost accounts (16).** These series have had no order for 8 or more months but are still in test, so the forecast is 0.
* **LatAm ERP migration, Mar–May 2023.** About 110 rows per month are missing. They are left missing, not set to zero.

## 3. Features and drivers (Workstream 3)

The model is a direct multi-horizon model: each training row is (series, forecast origin T, horizon h), and all its features are known at T. The features are:
* **Recent demand:** level over 3, 6, 12 and 24 months, size of non-zero orders, zero share, CV and growth.
* **Same month in earlier years:** demand in that month 1–3 years back, and how often it was zero (this captures holiday zeros).
* **Ordering cycle:** the cycle length, its phase, and whether the target month is an order month.
* **Seasonality:** family × month and region × month indices.
* **Descriptors:** category codes (family, region, channel, customer, powertrain, size) and lifecycle (months since launch, months to EOL).
* **External drivers:** all 8 macro indicators (value at target, 3-month lag, change since origin), the announced price increase, and a **macro-driver ratio**.

The **lead/lag scan** is in `outputs/macro_leadlag.csv` and shown as the dashboard heatmap. It correlates 3-month changes of deseasonalised family demand with macro changes at leads of 0–12 months:

| Family | Strongest lead (lead in months, r) | Second |
|---|---|---|
| Electrical Assemblies | New Vehicle Orders (3, 0.82) | ISM PMI (4, 0.71) |
| Hydraulic Systems | New Vehicle Orders (3, 0.74) | ISM PMI (1, 0.72) |
| Powertrain Components | New Vehicle Orders (4, 0.68) | Auto Production YoY (3, 0.58) |
| Precision Machined Parts | New Vehicle Orders (3, 0.62) | Auto Production YoY (2, 0.44) |
| Chassis & Structural | Auto Production YoY (2, 0.62) | none (orders/PMI correlate negatively at 12 m: no stable lead) |
| Thermal Management | Auto Production YoY (2, 0.62) | New Vehicle Orders (3, 0.46) |
| Brake & Safety Systems | Auto Production YoY (2, 0.51) | none |

The pattern has a clear story:
* **Electrical, hydraulic, powertrain and precision parts** go into new-vehicle builds. They follow **orders** with a lead of about one quarter.
* **Brakes, chassis and thermal** track current **production**, with a 2-month lead.

These leads feed the model as a per-origin ridge-regression feature (`macro_ratio`, see `drivers.py`). The same relationships drive the what-if view.

* **Is the lag stable?** `macro_leadlag_stability.csv` re-runs the scan on 2021–23 and on 2024–26.
  * **Stable:** the vehicle-orders lead for Electrical, Hydraulic, Powertrain and Precision parts holds at 3–5 months in both periods (r 0.62–0.86).
  * **Weaker:** the auto-production link for Chassis and Thermal falls from r≈0.7 to 0.3–0.5 in 2024–26, and Brake & Safety's best lag jumps from 2 to 8 months. Those families therefore get only one driver, and the model relies mostly on its own history for them.
* **Shift to electric vehicles** (`ev_shift.csv`).
  * **The trend:** ICE-only SKUs fell from **24% to 12% of demand** (2019 → 2026). EV-only SKUs rose from **0% to 11%**, tracking the EV adoption index (40 → 93).
  * **How it happens:** ICE parts are being retired through `Replaces_SKU` hand-overs: ignition coil → battery-management module, synchro set → e-axle gear, EGR cooler → battery cooling plate. The forecast window contains three more: torque-converter hub → e-drive gear, camshaft lobe set → rotor shaft, and coolant heat exchanger → integrated thermal module.
  * **In the model:** EV adoption is a feature, and the powertrain category lets the model learn separate trends for ICE and EV parts.

## 4. Forecasting (Workstream 4)

**Rolling-origin backtest.** There are three origins (Mar-2023, Mar-2024, Mar-2025), each with a 19-month horizon. Actuals are unconstrained demand.

| Model | WAPE | Bias |
|---|---|---|
| **Global LightGBM (direct, L1 on scaled demand)** | **28.9%** | −4.2% |
| Seasonal naive (same month last year) | 37.4% | −3.4% |
| 12-month moving average | 50.4% | −3.6% |
| SBA / Croston (intermittent) | 50.9% | −8.1% |

LightGBM beats seasonal naive at every one of the 19 horizons, in all 7 families, in all 6 regions and at each of the 3 origins:

| Origin | LightGBM | Seasonal naive |
|---|---|---|
| 2023-03 | 31.2% | 39.0% |
| 2024-03 | 27.8% | 36.2% |
| 2025-03 | 27.9% | 37.0% |

By horizon, WAPE is 26–28% for h=1–3 and stays between 27% and 32% out to h=19. It does not rise steadily: the worst horizon is h=10 at 31.6%, and h=19 is 29.0%. The full tables are in `backtest_metrics.csv`.

* **P10/P90.** These come from quantile LightGBM models. Empirical coverage in the backtest is 77% against an 80% target, so the bands are slightly too narrow.
* **Calibration factor ×1.03.** The L1 (median) objective under-forecasts totals: the raw model's backtest bias is −7.0%. Multiplying P50 by k trades bias against WAPE:

  | k | WAPE | Bias |
  |---|---|---|
  | 1.00 (raw) | 28.93% | −7.0% |
  | **1.03 (used)** | **28.95%** | **−4.2%** |
  | 1.05 | 29.07% | −2.4% |
  | 1.07 (≈ zero bias) | 29.27% | −0.5% |

  We chose 1.03 because it removes about 40% of the bias for a negligible WAPE cost (+0.02pt), and the WAPE headline does not depend on it. We did not fully correct the bias, because the bias is unstable across origins (raw: −5.8%, −13.2% and −2.0% for the three origins). A factor learned on the earlier origins would have over-corrected the latest one (1.09 → +7% bias). **Caveat:** k was chosen by looking at these same three backtest origins, so the −4.2% bias is an in-sample figure; the honest out-of-sample bias estimate is the raw −7.0%.

**Business rules applied after the model.** All parameters are learned from history and stored in `rule_factors.json`. In the backtest they are re-estimated at each origin, from data before that origin only.
* **EOL and launch:** 0 after EOL and before launch.
* **New launches** (PTC-029, PMP-020, THM-012) have no history. Their forecast is the predecessor's level × 1.29, the median successor/predecessor ratio over 6 past hand-overs. It is shaped by the learned ramp-up curve (10% → 39% → 50% → 74% → 100% by month 6) and split across the successor's regions.
* **Predecessors** run at 55% between their successor's launch and their own EOL, as measured in past hand-overs.
* **Lost accounts:** 0.
* **Orion Driveline NA retooling** (EV-062, Jul–Aug 2027): ×0.22 on P10, P50 and P90 for the 62 Orion NA series. The history contains one comparable event: a two-month plant shutdown at a single customer in a single region, the Nexon Motor Group strike in Europe (EV-038, Oct–Nov 2023).
  * **How the analogue played out:** Nexon Europe ordered 639 and 502 units in the strike months, against an average of 2,609 in the 6 surrounding normal months (Aug, the EU holiday month, is left out). That ratio is 0.22. The same months in other years were normal (Oct–Nov 2022: 2,391 / 2,876; 2024: 3,431 / 3,351), so this was not seasonality.
  * **No catch-up:** December 2023 orders were normal, at 2,126 units, so no catch-up month is added after the Orion shutdown.
  * **Limitations, stated openly:**
    * The factor rests on a single analogue.
    * A *planned* retooling could bring pre-builds in June that a strike would not.
    * July is already the NA summer-shutdown month (EV-063, about 55% of a normal month for Orion), and the 0.22 is applied on top. July 2027 therefore lands at about 12% of a normal month (482 units) rather than 22% (about 870). The gap is about 400 units, or 0.015% of the 19-month total.

**Hierarchy.** Forecasts are made at the SKU × region level and summed upward, so P50 adds up exactly by family, region, channel and customer. Aggregate P10–P90 bands in the dashboard use backtest error ratios at the family-month level, because summing series quantiles would overstate the band.

## 5. Dashboard (Workstream 5)

`streamlit run dashboard/app.py` opens one app in two parts. Every view shares the sidebar filters: family, SKU, region, channel and customer. History and forecast always share one timeline, with the forecast zone shaded and marked.

| Part | View | Shows |
|---|---|---|
| Training data | **Executive overview** *(both parts)* | Units and revenue from history into the forecast. Mix by family, region and channel. Headline 19-month KPIs. |
| | **Data health** | Issues by type and file, rows affected, before vs after, integrity checks. |
| | **Demand explorer** | Drill-down family → SKU → region → customer. Seasonality by year, zero-month heatmap, intermittency classes, lifecycle columns. |
| | **Anomaly monitor** | Flagged points on the series by type, plus the register with reason and action. |
| | Stockouts & lost sales *(optional)* | Lost units and revenue by cause, and the chip-shortage gap. |
| | Macro lead/lag heatmap *(optional)* | The heatmap, lag stability, EV shift and feature importance. |
| Prediction | **Forecast & accuracy** | Forecast vs history. Backtest WAPE and bias by family, region and horizon against the baselines. P10–P90 coverage. |
| | What-if *(optional)* | PMI ±3, vehicle orders ±5, auto production −3pt and EV +10. The trained model is re-run for each scenario. |
| | Procurement plan from P90 *(optional)* | SKU × month P90 quantities and the safety buffer, with CSV download. |
| | Lifecycle *(optional)* | EOL and launches, predecessor → successor hand-over charts, and the learned rules. |
| | Exception list *(optional)* | Large changes vs last year, very wide bands, lost accounts, cycle changes and lifecycle events. |
| | Data download *(optional)* | Submission, filtered forecast and history, register, DQ report and metrics. |

## 6. Validation design and limits

What the backtest protects against, and what it does not:

| Concern | Status |
|---|---|
| **Features use future data** | No. Every feature for origin T uses demand up to T only. Models for each backtest origin are trained only on targets ≤ T. |
| **Rule factors** (successor ratio, ramp, predecessor overlap 0.55) | Re-estimated at each origin from data ≤ T. An earlier version estimated them from the full history; fixing this changed backtest WAPE by 0.003pt. |
| **Macro foresight.** The macro file runs to 2028-05, so the backtest uses *realised* macro values for the months it forecasts. | Checked with `--macro-sensitivity`: freezing every indicator at its origin value gives a WAPE of **28.88%**, against 28.95% with realised values. The backtest is therefore not flattered by macro foresight. This also shows that the macro features add little point accuracy (about 6% of model gain); their value is in explaining drivers and in the what-if view. |
| **Calibration ×1.03** | Chosen on the backtest itself, so the reported −4.2% bias is in-sample (see §4). WAPE is unaffected. |
| **Model and setting choices.** The L1 objective (we also tested L2, Huber, Tweedie and blends), the LightGBM parameters, the 3.5× spike threshold and the driver lags in `DRIVER_SPEC` | Selected by comparing results on the same 3 origins. There is no fourth, untouched hold-out, so the 28.9% WAPE is a validation score and may be slightly optimistic. The margin over seasonal naive, 8–9pt at every origin, is far larger than any differences seen during tuning. |
| **Driver lags** (`DRIVER_SPEC`) | Chosen from a lead/lag scan over 2021–2026, which overlaps the backtest windows. The ridge coefficients themselves are re-fitted at each origin. Given the frozen-macro result above, any effect on the score is negligible. |
| **Spike flags** | A spike is detected against a centred window of ±6 orders, so a spike near the origin is judged partly by later orders. Flags only decide which training rows are dropped; scoring uses all actuals, spikes included. |
| **Actuals are reconstructed** | The backtest scores against unconstrained demand, which is the quantity the task asks us to forecast. Any error in the stockout reconstruction (§2) affects training and scoring alike. It touches 3.8% of history rows (9.3k), mostly ELA in 2021–22. |

## Key assumptions

* **Actuals:** the "unconstrained demand" target is `Requested_Units` where the stockout file has it. Elsewhere it is shipments corrected as described above.
* **Revenue forecasts:** these use the 2026 list price, raised by the announced increases: +4.5% in 2027 and +4.0% in 2028.
* **What-if scenarios:** these are sensitivities of a tree model. They are not causal estimates.
