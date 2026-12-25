"""The card and a small set of boosted trees as one JSON file that runs in a browser.

The card is the one of the test, unchanged. The trees are a smaller relative of the big model, trained on the same
loans. web/model.js computes exactly what predict() computes here.
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .card import BASE, FACTOR, INPUTS, NUMBERS, ODDS, WORDS
from .config import TEST, WEB
from .models import Boosting, BoostSettings, inputs, make
from .tune import between, by_quarter, known

FILE = WEB / "model.json"
# the best small setting on the loans of 2015, from results/tuning.json
SMALL = BoostSettings(
    n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=800, colsample_bytree=0.4, subsample=1.0,
    reg_lambda=1.0,
)  # fmt: skip


def _flat(node: dict, out: list) -> int:
    """A tree as a list of [input, limit or codes, left, right] or [value]; returns the position of the node."""
    at = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[at] = [round(node["leaf_value"], 5)]
    else:
        limit = node["threshold"]
        if node["decision_type"] == "==":
            limit = [int(v) for v in str(limit).split("||")]
        left, right = _flat(node["left_child"], out), _flat(node["right_child"], out)
        out[at] = [node["split_feature"], limit, left, right]
    return at


def flat(booster: lgb.Booster) -> list[list]:
    trees = []
    for t in booster.dump_model()["tree_info"]:
        nodes: list = []
        _flat(t["tree_structure"], nodes)
        trees.append(nodes)
    return trees


def train(d: pd.DataFrame, chosen: dict) -> dict:
    past = known(d, TEST[0])
    x, y = inputs(past), past["bad"].to_numpy()
    card = make("card", chosen).fit(x, y)
    trees = Boosting(SMALL, directed=True).fit(x, y)
    rules = {}
    for n in INPUTS:
        rules[n] = {"points": [int(p) for p in card.points[n]], "usual": round(card.usual[n], 3)} | card.rules[n]
    return {
        "about": f"Loans to small businesses in the United States, approved {past['approved'].min():%Y-%m-%d} to "
        f"{past['approved'].max():%Y-%m-%d}. A demonstration, not a credit decision and not financial advice.",
        "inputs": INPUTS,
        "limits": {c: [round(float(v), 2) for v in past[c].quantile([0.001, 0.5, 0.999])] for c in NUMBERS},
        "words": {c: trees.words[c] for c in WORDS},
        # below the second value lie the riskiest 20% of the training loans
        "scores": [int(v) for v in np.quantile(card.score(x), [0.01, 0.2, 0.5, 0.99])],
        "usual share of bad loans": round(float(y.mean()), 5),
        "card": {"start": card.start, "base": BASE, "odds": ODDS, "factor": float(FACTOR), "rules": rules},
        "trees": flat(trees.model.booster_),
    }


def write(d: pd.DataFrame, chosen: dict) -> dict:
    """Train, store, and say how good both are on the test loans, computed by the browser's own arithmetic."""
    model = train(d, chosen)
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    new = between(d, *TEST).reset_index(drop=True)
    some = new.sample(min(len(new), 60_000), random_state=0).sort_index()
    got = [predict(model, r) for r in inputs(some).to_dict("records")]
    out = {"loans": len(some), "file kB": round(FILE.stat().st_size / 1000)}
    for m in ("card", "trees"):
        out[f"auc, {m}"] = round(by_quarter(some, np.array([g[m] for g in got])), 4)
    return out


def _missing(v) -> bool:
    return v is None or v != v


def _group(rule: dict, v) -> int:
    if "cuts" in rule:
        v = rule["middle"] if _missing(v) else v
        return sum(v > c for c in rule["cuts"])
    return rule["of"].get(v, rule["rest"])


def _walk(nodes: list, row: list) -> float:
    n = nodes[0]
    while len(n) > 1:
        v, limit = row[n[0]], n[1]
        n = nodes[n[2] if (v in limit if isinstance(limit, list) else v <= limit) else n[3]]
    return n[0]


def predict(model: dict, loan: dict) -> dict:
    """Score, both chances, and the points of every input. Plain Python; web/model.js does the same."""
    card, points = model["card"], {}
    for n in model["inputs"]:
        rule = card["rules"][n]
        points[n] = rule["points"][_group(rule, loan[n])]
    score = card["start"] + sum(points.values())
    row = []
    for n in model["inputs"]:
        if n in model["words"]:
            row.append(model["words"][n].index(loan[n]) if loan[n] in model["words"][n] else -1)
        else:
            row.append(model["limits"][n][1] if _missing(loan[n]) else loan[n])
    odds = sum(_walk(t, row) for t in model["trees"])
    against = {n: card["rules"][n]["usual"] - p for n, p in points.items()}
    return {
        "score": score,
        "card": float(1 / (1 + card["odds"] * np.exp((score - card["base"]) / card["factor"]))),
        "trees": float(1 / (1 + np.exp(-odds))),
        "points": points,
        "reasons": [n for n in sorted(against, key=lambda n: -against[n])[:3] if against[n] > 0],
    }


def outside(model: dict, loan: dict) -> list[str]:
    """Inputs beyond what the model has seen; its answer means little there."""
    far = [n for n, (low, _, high) in model["limits"].items() if not _missing(loan[n]) and not low <= loan[n] <= high]
    return far + [n for n, words in model["words"].items() if loan[n] not in words]


def load() -> dict:
    return json.loads(FILE.read_text())
