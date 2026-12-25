"""Choose the settings on the loans of 2015, with models that know what was known on 1 January 2015."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from . import metrics
from .card import WORDS, CardSettings, Scorecard
from .config import RESULTS, TRAIN_START, VALIDATION, known_until
from .models import Boosting, BoostSettings, inputs

SETTINGS = RESULTS / "settings.json"
TRIALS = 40


def settings() -> dict:
    return json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {"frozen": False}


def between(d, first, last):
    return d[(d["approved"] >= first) & (d["approved"] <= last)]


def known(d, day):
    """The training loans of a bank that trains on `day`."""
    return between(d, TRAIN_START, known_until(day))


def by_quarter(d, p) -> float:
    """The main measure: AUC within each quarter, averaged."""
    q = d["approved"].dt.to_period("Q").to_numpy()
    y = d["bad"].to_numpy()
    return float(np.mean([metrics.auc(y[q == k], p[q == k]) for k in np.unique(q)]))


def candidates(rng):
    for groups in (4, 6, 8):
        for smallest in (0.02, 0.05, 0.1):
            for alpha in (1.0, 100.0):
                yield "card", CardSettings(groups=groups, smallest=smallest, alpha=alpha)
    yield "boosting", BoostSettings()
    for _ in range(TRIALS - 1):
        yield (
            "boosting",
            BoostSettings(
                n_estimators=int(rng.choice([150, 300, 500, 800])),
                learning_rate=float(rng.choice([0.01, 0.02, 0.04, 0.08])),
                num_leaves=int(rng.choice([4, 7, 15, 31])),
                min_child_samples=int(rng.choice([50, 200, 800])),
                colsample_bytree=float(rng.choice([0.4, 0.6, 0.9])),
                subsample=float(rng.choice([0.6, 0.8, 1.0])),
                reg_lambda=float(rng.choice([1.0, 10.0, 100.0])),
            ),
        )


def tune(d) -> dict:
    if settings()["frozen"]:
        raise SystemExit("the settings are frozen")
    past, new = known(d, VALIDATION[0]), between(d, *VALIDATION)
    x, y, xn = inputs(past), past["bad"].to_numpy(), inputs(new)
    trials = []
    for kind, s in candidates(np.random.default_rng(0)):
        model = Scorecard(s) if kind == "card" else Boosting(s)
        p = model.fit(x, y).predict(xn)
        row = {"model": kind, **asdict(s), "auc": round(by_quarter(new, p), 5)}
        row["log_loss"] = round(metrics.log_loss(new["bad"].to_numpy(), p), 6)
        trials.append(row)
        print(row, flush=True)
    names = {"card": CardSettings, "boosting": BoostSettings}
    best = {}
    for kind, cls in names.items():
        top = max((t for t in trials if t["model"] == kind), key=lambda t: t["auc"])
        best[kind] = {k: top[k] for k in asdict(cls())}
    about = {"train": [len(past), int(y.sum())], "validation": [len(new), int(new["bad"].sum())]}
    (RESULTS / "tuning.json").write_text(json.dumps(about | {"trials": trials}, indent=1) + "\n")
    SETTINGS.write_text(json.dumps({"frozen": True} | best, indent=1) + "\n")
    return best


DOUBTFUL = ("business_age", "owner")


def doubtful(d) -> dict:
    """Two columns changed now and then after a charge-off (0.6% of the loans). What are the models without them?"""
    past, new = known(d, VALIDATION[0]), between(d, *VALIDATION)
    y, out = past["bad"].to_numpy(), {}
    for title, gone in (("with", ()), ("without", DOUBTFUL)):
        words = [c for c in WORDS if c not in gone]
        x, xn = (inputs(t).drop(columns=list(gone)) for t in (past, new))
        out[title] = {
            "card": round(by_quarter(new, Scorecard(words=words).fit(x, y).predict(xn)), 4),
            "boosting": round(by_quarter(new, Boosting().fit(x, y).predict(xn)), 4),
        }
    (RESULTS / "doubtful.json").write_text(json.dumps(out, indent=1) + "\n")
    return out
