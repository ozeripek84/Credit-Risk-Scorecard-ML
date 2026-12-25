"""Do age and sex leak into a model that never sees them? On credit cards in Taiwan, not on the loans.

UCI data set 350, 30,000 card holders, CC BY 4.0. There is no time in it, so the folds are drawn at random.
"""

from __future__ import annotations

import io
import json

import httpx
import numpy as np
import pandas as pd

from . import metrics
from .card import Scorecard
from .config import RESULTS
from .models import Boosting, BoostSettings
from .tune import settings

URL = "https://archive.ics.uci.edu/static/public/350/data.csv"
APPROVED, FOLDS = 0.8, 5
NAMES = {
    "X1": "limit", "X2": "sex", "X3": "education", "X4": "marriage", "X5": "age",
    **{f"X{6 + i}": f"late_{i + 1}" for i in range(6)},
    **{f"X{12 + i}": f"bill_{i + 1}" for i in range(6)},
    **{f"X{18 + i}": f"paid_{i + 1}" for i in range(6)},
    "Y": "bad",
}  # fmt: skip
PROTECTED = ["sex", "age", "education", "marriage"]


def load() -> pd.DataFrame:
    text = httpx.get(URL, timeout=120, follow_redirects=True).raise_for_status().text
    return tidy(pd.read_csv(io.StringIO(text)))


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    if missing := set(NAMES) - set(raw):
        raise ValueError(f"the source has no column {sorted(missing)}")
    return raw[list(NAMES)].rename(columns=NAMES).astype(float)


def out_of_fold(make, x: pd.DataFrame, y: np.ndarray, seed: int = 0) -> np.ndarray:
    fold, p = np.random.default_rng(seed).integers(0, FOLDS, len(x)), np.empty(len(x))
    for k in range(FOLDS):
        p[fold == k] = make().fit(x[fold != k], y[fold != k]).predict(x[fold == k])
    return p


def gaps(y, p, groups: dict[str, np.ndarray]) -> dict:
    """For each group: who is approved, and who is refused although they would have paid."""
    ok = metrics.approve(p, APPROVED)
    return {
        g: {
            "people": int(m.sum()),
            "bad": round(float(y[m].mean()), 4),
            "approved": round(float(ok[m].mean()), 4),
            "refused although good": round(float((~ok)[m & (y == 0)].mean()), 4),
            "auc": round(metrics.auc(y[m], p[m]), 4),
            "expected to seen": round(metrics.expected_to_seen(y[m], p[m]), 4),
        }
        for g, m in groups.items()
    }


def run(d: pd.DataFrame | None = None) -> dict:
    d = load() if d is None else d
    chosen = settings()
    boost = BoostSettings(**chosen.get("boosting", {}))
    y, blind = d["bad"].to_numpy(), d.drop(columns=["bad", *PROTECTED])
    groups = {
        "women": (d["sex"] == 2).to_numpy(),
        "men": (d["sex"] == 1).to_numpy(),
        "under 30": (d["age"] < 30).to_numpy(),
        "30 and older": (d["age"] >= 30).to_numpy(),
    }
    seeing = blind.assign(sex=d["sex"], age=d["age"])
    card = lambda x: lambda: Scorecard(numbers=list(x), words=[], rising={})  # noqa: E731
    p = {
        "card": out_of_fold(card(blind), blind, y),
        "boosting": out_of_fold(lambda: Boosting(boost), blind, y),
        "boosting that sees sex and age": out_of_fold(lambda: Boosting(boost), seeing, y),
    }
    # a control: an unfair model made on purpose; the measure has to see it
    p["boosting, made unfair on purpose"] = p["boosting"] * np.where(groups["women"], 1.5, 1.0)
    result = {
        "people": len(d),
        "bad": round(float(y.mean()), 4),
        "models": {m: {"auc": round(metrics.auc(y, v), 4), "groups": gaps(y, v, groups)} for m, v in p.items()},
        # can the inputs that are left tell who is a woman, or who is young?
        "guessing from the other inputs, auc": {
            g: round(metrics.auc(groups[g], out_of_fold(lambda: Boosting(boost), blind, groups[g].astype(float))), 4)
            for g in ("women", "under 30")
        },
    }
    (RESULTS / "fairness.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
