"""Shared paths and constants for the Celeris demand-forecasting pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "student_data"
OUT = ROOT / "outputs"

HIST_START, HIST_END = "2019-01", "2026-10"
FC_START, FC_END = "2026-11", "2028-05"
HORIZON = 19

REGIONS = ["North America", "Europe", "Asia Pacific", "India", "Latin America", "Middle East & Africa"]
CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
CUSTOMERS = [
    "Vantara Auto", "Helios Auto Parts", "Orion Driveline", "Quantum Drive Systems",
    "Meridian Assembly", "Apex Tier One", "Solaris Automotive", "Nexon Motor Group",
    "Crestline Manufacturing", "Atlas Mideast Components", "Falcon Gulf Motors", "Kestrel Mobility",
]

REGION_MAP = {
    "india": "India",
    "asia pacific": "Asia Pacific", "apac": "Asia Pacific", "asia-pacific": "Asia Pacific",
    "europe": "Europe", "eu": "Europe",
    "latin america": "Latin America", "latam": "Latin America", "latin-america": "Latin America",
    "north america": "North America", "n. america": "North America", "na": "North America",
    "middle east & africa": "Middle East & Africa", "middle east and africa": "Middle East & Africa",
    "me&a": "Middle East & Africa", "mea": "Middle East & Africa",
}
CHANNEL_MAP = {
    "direct oem": "Direct OEM", "oem direct": "Direct OEM",
    "tier 1 distributor": "Tier-1 Distributor", "t1 distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket", "after market": "Aftermarket",
    "export": "Export",
}

# Events that matter for cleaning / modelling (derived from events_calendar.csv)
SURCHARGE = ("2022-07", "2022-12", 1.06)          # EV-027 temporary raw-material surcharge
SEMI_SHORTAGE = ("2021-03", "2022-09", "Electrical Assemblies")  # EV-019
MEA_OPEN = "2022-01"                                # EV-024
PREBUY_MONTHS = ("2022-11", "2022-12")              # EV-030 announcement of 9% increase
PAYBACK_MONTHS = ("2023-01", "2023-02")
LATAM_ERP = ("2023-03", "2023-05")                  # EV-033
