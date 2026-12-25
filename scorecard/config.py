"""Dates and places. The split below was committed before any model was trained."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WEB = ROOT / "web"

AS_OF = pd.Timestamp("2026-09-30")  # the day on which the source was recorded
HORIZON = 36  # months: a loan counts as bad if it was charged off within this time after approval

TRAIN_START = pd.Timestamp("2009-10-01")
VALIDATION = (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-12-31"))  # every setting is chosen here
TEST = (pd.Timestamp("2019-01-01"), pd.Timestamp("2023-09-30"))  # looked at once

BASE = "https://data.sba.gov/sites/default/files/uploaded_resources"
FILES = ["FOIA_7a_FY2010_FY2019_asof_{}.csv", "FOIA_7a_FY2020_Present_asof_{}.csv"]
SNAPSHOT, OLD_SNAPSHOT = "260930", "260331"


def known_until(day: pd.Timestamp) -> pd.Timestamp:
    """The newest approval whose outcome is complete on `day`. Younger loans have no label yet."""
    return day - pd.DateOffset(months=HORIZON) - pd.Timedelta(days=1)
