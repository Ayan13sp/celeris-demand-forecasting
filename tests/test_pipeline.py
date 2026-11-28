"""Tests for cleaning rules, demand logic and the final outputs.

    pytest -q            # unit tests (fast)
Output tests run only when outputs/ exists (after `python run_pipeline.py`).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from celeris import clean, config as C  # noqa: E402
from celeris.forecast import baseline_sba, wape, bias  # noqa: E402


# --------------------------------------------------------------------------- unit: parsers
@pytest.mark.parametrize("raw,exp", [("2021-05", "2021-05"), ("2021/05", "2021-05"), ("05/2021", "2021-05"),
                                     ("05-2021", "2021-05"), ("May 2021", "2021-05"), ("May-2021", "2021-05"),
                                     ("2021-05-01", "2021-05")])
def test_parse_month(raw, exp):
    assert clean.parse_month(raw) == exp


@pytest.mark.parametrize("raw,exp", [("BSS-001", "BSS-001"), (" bss-001", "BSS-001"), ("BSS001", "BSS-001"),
                                     ("BSS_001", "BSS-001"), ("BSS-1", "BSS-001"), ("PMP-81", "PMP-081")])
def test_norm_sku(raw, exp):
    assert clean.norm_sku(raw) == exp


@pytest.mark.parametrize("raw,exp", [("HELIOS AUTO PARTS", "Helios Auto Parts"), ("Helios  Auto Parts", "Helios Auto Parts"),
                                     ("Vantara Auto Inc.", "Vantara Auto"), ("Falcon Gulf Motos", "Falcon Gulf Motors"),
                                     ("Atls Mideast Components", "Atlas Mideast Components")])
def test_norm_customer(raw, exp):
    assert clean.norm_customer(raw) == exp


# --------------------------------------------------------------------------- unit: sales cleaning on a tiny frame
def _raw_rows():
    base = dict(Product_Family="Brake & Safety Systems", Business_Unit="Safety & Compliance", SKU_ID="BSS-001",
                SKU_Description="X", Customer_Name="Solaris Automotive", Sales_Channel="Direct OEM",
                Region="North America", Year="2021", Month="1")
    rows = []
    for i, (date, u, p, r, ts) in enumerate([
        ("2021-01", "10", "100.0", "1000.0", "2021-02-01 00:00:00"),      # good
        ("Feb-2021", "-12", "100.0", "-1200.0", "2021-03-01 00:00:00"),   # sign error + format
        ("2021-03", "1,100", "100.0", "11000.0", "2021-04-01 00:00:00"),  # x100 units, revenue says 110? no: 11000/100=110
        ("2021-04", "", "100.0", "1300.0", "2021-05-01 00:00:00"),        # units from revenue
        ("2021-05", "14", "10000.0", "1400.0", "2021-06-01 00:00:00"),    # price in cents
        ("2021-06", "15", "100.0", "15000.0", "2021-07-01 00:00:00"),     # revenue error x10
        ("2021-07", "-", "0.0", "0.0", "2021-08-01 00:00:00"),            # no order
    ]):
        d = dict(base, Record_ID=f"CEL-{i}", Date=date, Units_Sold=u, Unit_Price_USD=p, Revenue_USD=r,
                 Load_Timestamp=ts, Month=str(i + 1))
        rows.append(d)
    # reloaded record: later timestamp wins
    rows.append(dict(rows[0], Units_Sold="11", Revenue_USD="1100.0", Load_Timestamp="2021-02-09 00:00:00"))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def tiny():
    master = pd.read_csv(C.DATA / "sku_master.csv", dtype=str, keep_default_na=False)
    log = clean.DQLog()
    out, _ = clean.clean_sales(_raw_rows(), master, log)
    return out.set_index("Date"), log.frame()


def test_dedupe_latest_load(tiny):
    df, _ = tiny
    assert df.loc["2021-01", "Units_Sold"] == 11


def test_sign_and_format(tiny):
    df, _ = tiny
    assert df.loc["2021-02", "Units_Sold"] == 12


def test_units_scale_fixed_by_revenue(tiny):
    df, _ = tiny
    assert df.loc["2021-03", "Units_Sold"] == 110


def test_units_from_revenue(tiny):
    df, _ = tiny
    assert df.loc["2021-04", "Units_Sold"] == 13


def test_price_and_revenue_reconcile(tiny):
    df, _ = tiny
    assert np.allclose(df.Revenue_USD, df.Units_Sold * df.list_price)
    assert df.loc["2021-05", "Unit_Price_USD"] == pytest.approx(100.0)
    assert df.loc["2021-06", "Revenue_USD"] == pytest.approx(1500.0)


def test_dash_is_zero(tiny):
    df, _ = tiny
    assert df.loc["2021-07", "Units_Sold"] == 0


def test_dq_log_records_issues(tiny):
    _, log = tiny
    assert {"duplicate", "error", "format"} <= set(log.category)


# --------------------------------------------------------------------------- unit: metrics & baselines
def test_metrics():
    a, f = np.array([10, 0, 30.]), np.array([12, 2, 24.])
    assert wape(a, f) == pytest.approx(10 / 40)
    assert bias(a, f) == pytest.approx(-2 / 40)


def test_sba_bimonthly():
    class FB:
        dem = np.array([[0, 20] * 18], float)
    v = baseline_sba(FB, 35, np.array([0]), 1)
    assert 8 < v[0] < 11  # ~10 per month for 20 every second month


# --------------------------------------------------------------------------- outputs (after a pipeline run)
OUT = C.OUT
needs_outputs = pytest.mark.skipif(not (OUT / "submission.csv").exists(), reason="run the pipeline first")


@needs_outputs
def test_submission_matches_test():
    sub = pd.read_csv(OUT / "submission.csv")
    test = pd.read_csv(C.DATA / "test.csv")
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]
    assert len(sub) == len(test)
    assert (sub[["Date", "SKU_ID", "Region"]].values == test[["Date", "SKU_ID", "Region"]].values).all()
    assert sub.Units_Sold_Forecast.notna().all() and (sub.Units_Sold_Forecast >= 0).all()
    assert pd.api.types.is_integer_dtype(sub.Units_Sold_Forecast)


@needs_outputs
def test_clean_sales_one_row_per_key():
    s = pd.read_csv(OUT / "clean" / "clean_sales.csv")
    assert not s.duplicated(["Date", "SKU_ID", "Region"]).any()
    assert set(s.Region) == set(C.REGIONS)
    assert set(s.Sales_Channel) == set(C.CHANNELS)
    assert s.Customer_Name.nunique() == 12
    assert s.Date.str.match(r"^\d{4}-\d{2}$").all()


@needs_outputs
def test_lifecycle_rules_in_forecast():
    fc = pd.read_csv(OUT / "forecast.csv", keep_default_na=False)
    m = pd.read_csv(OUT / "clean" / "clean_sku_master.csv", keep_default_na=False).set_index("SKU_ID")
    eol = fc.SKU_ID.map(m.EOL_Date)
    assert (fc[(eol != "") & (fc.Date > eol)].p50 == 0).all()
    launch = fc.SKU_ID.map(m.Launch_Date)
    assert (fc[fc.Date < launch].p50 == 0).all()


@needs_outputs
def test_quantiles_ordered_and_hierarchy_adds_up():
    fc = pd.read_csv(OUT / "forecast.csv")
    assert (fc.p10 <= fc.p50 + 1e-9).all() and (fc.p50 <= fc.p90 + 1e-9).all()
    tot = fc.p50.sum()
    assert fc.groupby("Product_Family").p50.sum().sum() == pytest.approx(tot)
    assert fc.groupby("Region").p50.sum().sum() == pytest.approx(tot)


@needs_outputs
def test_dq_report_machine_readable():
    rep = json.loads((OUT / "data_quality_report.json").read_text())
    assert all(rep["checks"].values())
    assert {"file", "issue", "rows_affected", "action"} <= set(rep["issues"][0])
