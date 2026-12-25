"""A simulation of the loans that a bank never sees, because it refused them.

The source holds only loans that were given. So a made-up old rule refuses the riskiest 30% of the past, a model learns
from the rest, and then it is judged on everyone. In real life that last step is impossible.
"""

from __future__ import annotations

import json

import numpy as np

from . import metrics
from .card import NUMBERS, Scorecard
from .config import RESULTS, TEST, TRAIN_START
from .models import inputs, make
from .tune import between, by_quarter, known, settings

REFUSED = 0.3
LET_IN = 0.05  # share of the refused that is let in on purpose, to learn from
OLD_RULE = ["amount", "guaranteed", "business_age", "programme"]


def old_rule(past):
    """A small card from the first year of loans, with four inputs, as if from an older time."""
    first = past[past["approved"] < TRAIN_START + np.timedelta64(365, "D")]
    words = [c for c in OLD_RULE if c not in NUMBERS]
    card = Scorecard(numbers=[c for c in OLD_RULE if c in NUMBERS], words=words, rising={})
    card.fit(first[OLD_RULE], first["bad"].to_numpy())
    cut = np.quantile(card.score(past[OLD_RULE]), REFUSED)
    return lambda d: card.score(d[OLD_RULE]) <= cut


def run(d) -> dict:
    chosen, rng = settings(), np.random.default_rng(0)
    if not chosen["frozen"]:
        raise SystemExit("settings are not frozen yet: the test period stays closed")
    past, new = known(d, TEST[0]), between(d, *TEST)
    refuse = old_rule(past)
    out_past, out_new = refuse(past), refuse(new)
    given = np.flatnonzero(~out_past)
    lucky = np.flatnonzero(out_past & (rng.random(len(past)) < LET_IN))
    ways = {
        "learned from everyone": np.arange(len(past)),
        "learned only from the approved": given,
        # every loan let in on purpose stands for twenty that were not
        "approved, and 5% of the refused let in": np.r_[given, np.repeat(lucky, round(1 / LET_IN))],
    }
    y, x = new["bad"].to_numpy(), inputs(new)
    result = {
        "refused in the past": round(float(out_past.mean()), 4),
        "refused in the test": round(float(out_new.mean()), 4),
        "bad among the refused": round(float(y[out_new].mean()), 5),
        "bad among the approved": round(float(y[~out_new].mean()), 5),
        "let in": int(len(lucky)),
        "let in, bad": int(past["bad"].to_numpy()[lucky].sum()),
        "models": {},
    }
    for m in ("card", "boosting"):
        for way, at in ways.items():
            fit = past.iloc[at]
            p = make(m, chosen).fit(inputs(fit), fit["bad"].to_numpy()).predict(x)
            result["models"][f"{m}, {way}"] = {
                "auc, everyone": round(by_quarter(new, p), 4),
                "auc, the refused": round(by_quarter(new[out_new], p[out_new]), 4),
                "expected to seen, the refused": round(metrics.expected_to_seen(y[out_new], p[out_new]), 4),
                "expected to seen, the approved": round(metrics.expected_to_seen(y[~out_new], p[~out_new]), 4),
            }
    (RESULTS / "refused.json").write_text(json.dumps(result, indent=1) + "\n")
    return result
