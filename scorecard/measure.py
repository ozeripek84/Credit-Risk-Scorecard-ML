"""The test: 19 quarters, forecast once with frozen settings."""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import metrics
from .card import INPUTS
from .config import HORIZON, RESULTS, TEST
from .models import Boosting, BoostSettings, inputs, make
from .tune import between, known, settings

APPROVED = 0.8  # share of the applications that are approved in the money table
DRAWS = 1000
YEARS = range(TEST[0].year, TEST[1].year + 1)
MODELS = ["one rule", "card", "boosting", "boosting, directed", "boosting, 10,000 loans"]
AGAIN = ", every year"
# written down in the plan: these get an interval
COMPARISONS = [
    ("boosting", "card"),
    ("boosting" + AGAIN, "card" + AGAIN),
    ("boosting", "boosting, directed"),
    ("card" + AGAIN, "card"),
    ("boosting" + AGAIN, "boosting"),
]
WITH_FOUNDATION = [("TabICLv2", "boosting, 10,000 loans"), ("TabICLv2", "boosting")]


# an invented application, for the page that shows the reasons
EXAMPLE = {
    "amount": 150_000.0, "guaranteed": 0.85, "rate_gap": 1.0, "jobs": 2.0, "fixed_rate": "no", "revolving": "no",
    "collateral": "yes", "franchise": "no", "owner": "corporation", "business_age": "startup",
    "programme": "general", "sector": "food and hotels", "state": "FL",
}  # fmt: skip


class Draws:
    """The same redrawn loans for every model: weights of the loans in each quarter."""

    def __init__(self, d: pd.DataFrame, n: int = DRAWS, seed: int = 0):
        q = d["approved"].dt.to_period("Q").astype(str).to_numpy()
        self.quarters = list(np.unique(q))
        self.at = [np.flatnonzero(q == k) for k in self.quarters]
        self.y, self.n, self.seed = d["bad"].to_numpy(), n, seed

    def weights(self):
        """(quarter number, loans, weights); the first set of weights is the data as it is."""
        rng = np.random.default_rng(self.seed)
        for k, at in enumerate(self.at):
            w = rng.multinomial(len(at), np.full(len(at), 1 / len(at)), self.n)
            yield k, at, np.vstack([np.ones(len(at), int), w])

    def aucs(self, forecasts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """(1 + n, quarters) per model. Equal scores count half."""
        out = {m: np.empty((self.n + 1, len(self.at))) for m in forecasts}
        for k, at, w in self.weights():
            bad = self.y[at] == 1
            for m, p in forecasts.items():
                _, level = np.unique(p[at], return_inverse=True)
                size = level.max() + 1
                b = _per_level(w[:, bad], level[bad], size)
                g = _per_level(w[:, ~bad], level[~bad], size)
                below = np.cumsum(g, axis=1) - g
                out[m][:, k] = (b * (below + g / 2)).sum(1) / np.maximum(b.sum(1) * g.sum(1), 1)
        return out

    def sums(self, value: np.ndarray) -> np.ndarray:
        """Redrawn sums of a value per loan, over all quarters."""
        return np.sum([w @ value[at] for _, at, w in self.weights()], axis=0)


def _per_level(w: np.ndarray, level: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((size, w.shape[0]))
    np.add.at(out, level, w.T)
    return out.T


def interval(v: np.ndarray, digits: int = 4) -> list[float]:
    """The value itself, then the 95% interval."""
    return [round(float(t), digits) for t in (v[0], *np.quantile(v[1:], [0.025, 0.975]))]


def approved(d: pd.DataFrame, p: np.ndarray, share: float = APPROVED) -> np.ndarray:
    q, out = d["approved"].dt.to_period("Q").to_numpy(), np.zeros(len(d), bool)
    for k in np.unique(q):
        at = np.flatnonzero(q == k)
        out[at] = metrics.approve(p[at], share)
    return out


def forecasts(d: pd.DataFrame, new: pd.DataFrame, chosen: dict) -> tuple[dict, dict, dict]:
    """Every model twice: trained once on the first day of the test, and trained again every January."""
    out, costs, first = {}, {}, {}
    xn, year = inputs(new), new["approved"].dt.year.to_numpy()
    for name in MODELS:
        again = name in ("card", "boosting")
        out[name + AGAIN] = np.empty(len(new))
        for y in YEARS if again else [YEARS[0]]:
            past = known(d, pd.Timestamp(y, 1, 1))
            began = time.perf_counter()
            model = make(name, chosen).fit(inputs(past), past["bad"].to_numpy())
            middle = time.perf_counter()
            if y == YEARS[0]:
                out[name], first[name] = model.predict(xn), model
                per = (time.perf_counter() - middle) / len(new) * 1000
                costs[name] = {"loans": len(past), "training": round(middle - began, 2), "per 1,000": round(per, 4)}
            if again:
                at = year == y
                out[name + AGAIN][at] = model.predict(xn[at])
        if not again:
            del out[name + AGAIN]
        print(name, costs[name], flush=True)
    return out, costs, first


def scores(new: pd.DataFrame, fs: dict, draws: Draws, aucs: dict) -> dict:
    y, lost, amount = (new[c].to_numpy() for c in ("bad", "lost", "amount"))
    rows = {}
    for m, p in fs.items():
        ok = approved(new, p)
        rows[m] = {
            "auc": interval(aucs[m].mean(1)),
            "expected to seen": round(metrics.expected_to_seen(y, p), 4),
            "ece": round(metrics.ece(y, p), 5),
            "log loss": round(metrics.log_loss(y, p), 5),
            "bad among approved": round(float(y[ok].mean()), 5),
            "charged off among approved": round(float(lost[ok].sum())),
            "lent": round(float(amount[ok].sum())),
        }
    return rows


def compared(new, fs, draws, aucs, pairs) -> list[dict]:
    lost, out = new["lost"].to_numpy(), []
    for a, b in pairs:
        money = draws.sums(np.where(approved(new, fs[a]), lost, 0) - np.where(approved(new, fs[b]), lost, 0))
        gain = (aucs[a] - aucs[b]).mean(1)
        out.append({"a": a, "b": b, "auc": interval(gain), "charged off": interval(money, 0)})
    return out


def over_time(d, new, fs, first, draws, aucs) -> list[dict]:
    past = known(d, TEST[0])
    xp, y = inputs(past), new["bad"].to_numpy()
    of_past = {m: first[m].predict(xp) for m in ("card", "boosting")}
    rows = []
    for k, (quarter, at) in enumerate(zip(draws.quarters, draws.at, strict=True)):
        end = pd.Period(quarter, "Q").end_time.normalize()
        x = inputs(new.iloc[at])
        moved = {c: round(metrics.psi(xp[c], x[c]), 4) for c in INPUTS}
        row = {
            "quarter": quarter,
            "loans": len(at),
            "bad": int(y[at].sum()),
            "known on": f"{end + pd.DateOffset(months=HORIZON):%Y-%m-%d}",
            "psi of inputs": moved,
            "psi of the raw rate": round(metrics.psi(past["rate"], new["rate"].iloc[at]), 4),
            "psi of the score": {m: round(metrics.psi(p, fs[m][at]), 4) for m, p in of_past.items()},
        }
        for m in ("card", "boosting", "card" + AGAIN, "boosting" + AGAIN):
            row[m] = {
                "auc": round(float(aucs[m][0, k]), 4),
                "expected to seen": round(metrics.expected_to_seen(y[at], fs[m][at]), 4),
            }
        rows.append(row)
    return rows


def groups(new: pd.DataFrame, fs: dict) -> dict:
    """Both models, trained once, for parts of the test loans. Parts with fewer than 50 bad loans are left out."""
    out = {}
    size = pd.cut(new["amount"], [0, 50_000, 350_000, np.inf], labels=["to 50,000", "to 350,000", "above 350,000"])
    parts = {c: new[c].astype(str) for c in ("business_age", "owner", "programme", "sector")} | {"amount": size}
    for c, v in parts.items():
        for w in v.value_counts().index:
            at = (v == w).to_numpy()
            t = new[at]
            if t["bad"].sum() >= 50:
                out[f"{c}: {w}"] = {"loans": len(t), "bad": round(float(t["bad"].mean()), 5)} | {
                    m: {
                        "auc": round(metrics.auc(t["bad"], fs[m][at]), 4),
                        "expected to seen": round(metrics.expected_to_seen(t["bad"], fs[m][at]), 4),
                    }
                    for m in ("card", "boosting")
                }
    return out


def reasons(new: pd.DataFrame, first: dict, fs: dict) -> dict:
    """The three inputs that speak most against a loan that both models would refuse. Do they name the same ones?"""
    refused = ~approved(new, fs["card"]) & ~approved(new, fs["boosting"])
    x = inputs(new[refused])
    top = {}
    for m in ("card", "boosting"):
        against = first[m].against(x)[INPUTS].to_numpy()
        order = np.argsort(-against, axis=1, kind="stable")[:, :3]
        top[m] = [set(r[a[r] > 0]) for r, a in zip(order, against, strict=True)]
        top[m + " first"] = order[:, 0]
    shared = np.array([len(a & b) for a, b in zip(top["card"], top["boosting"], strict=True)])
    named = {
        m: {INPUTS[i]: round(float(np.mean(top[m + " first"] == i)), 4) for i in np.unique(top[m + " first"])}
        for m in ("card", "boosting")
    }
    return {
        "refused by both": int(refused.sum()),
        "same first reason": round(float(np.mean(top["card first"] == top["boosting first"])), 4),
        "reasons in common": round(float(shared.mean()), 4),
        "at least two in common": round(float((shared >= 2).mean()), 4),
        "first reason": named,
    }


def example(first: dict) -> dict:
    """One invented application: both chances, and what speaks most against it in each model."""
    x, out = inputs(pd.DataFrame([EXAMPLE])), {"application": EXAMPLE}
    for m in ("card", "boosting"):
        against = first[m].against(x).iloc[0].sort_values(ascending=False, kind="stable")
        top = {c: round(float(v), 3) for c, v in against.head(3).items() if v > 0}
        out[m] = {"chance": round(float(first[m].predict(x)[0]), 5), "against": top}
    return out | {"score": int(first["card"].score(x)[0])}


def leaks(d, new, chosen, draws) -> dict:
    """What a study gets that reads a column written after the loan went bad, and what a random split gives."""
    past, s = known(d, TEST[0]), BoostSettings(**chosen["boosting"])
    found = {}
    for title, extra in (("the term", ("term",)), ("the amount charged off", ("loss",))):
        x, xn = (inputs(t, extra, allow_leak=True) for t in (past, new))
        p = Boosting(s).fit(x, past["bad"]).predict(xn)
        ok = approved(new, p)
        found[title] = {
            "auc": round(float(np.mean([metrics.auc(draws.y[at], p[at]) for at in draws.at])), 4),
            "charged off among approved": round(float(new["lost"].to_numpy()[ok].sum())),
        }
    labelled = d[d["bad"].notna() & (d["approved"] <= TEST[1])]
    fold = np.random.default_rng(0).integers(0, 5, len(labelled))
    test, p = (labelled["approved"] >= TEST[0]).to_numpy(), np.empty(len(labelled))
    for k in range(5):
        fit = labelled[fold != k]
        p[fold == k] = Boosting(s).fit(inputs(fit), fit["bad"]).predict(inputs(labelled[fold == k]))
    found["a random split"] = {
        "auc": round(float(np.mean([metrics.auc(draws.y[at], p[test][at]) for at in draws.at])), 4),
        "expected to seen": round(metrics.expected_to_seen(draws.y, p[test]), 4),
    }
    return found


def shuffled(d, chosen) -> dict:
    past, out = known(d, TEST[0]), {}
    new, y = between(d, *TEST), np.random.default_rng(0).permutation(past["bad"].to_numpy())
    for m in ("card", "boosting"):
        p = make(m, chosen).fit(inputs(past), y).predict(inputs(new))
        out[m] = round(metrics.auc(new["bad"].to_numpy(), p), 4)
    return out


def run(d: pd.DataFrame) -> dict:
    chosen = settings()
    if not chosen["frozen"]:
        raise SystemExit("settings are not frozen yet: the test period stays closed")
    if (RESULTS / "test.json").exists():
        raise SystemExit("results/test.json exists: the test period is looked at once")
    new = between(d, *TEST).reset_index(drop=True)
    past = known(d, TEST[0])
    draws = Draws(new)
    fs, costs, first = forecasts(d, new, chosen)
    aucs = draws.aucs(fs)
    out = {
        "training": {"loans": len(past), "bad": int(past["bad"].sum()), "share": round(float(past["bad"].mean()), 5)},
        "test": {
            "loans": len(new),
            "bad": int(new["bad"].sum()),
            "share": round(float(new["bad"].mean()), 5),
            "lent": round(float(new["amount"].sum())),
            "charged off": round(float(new["lost"].sum())),
        },
        "models": scores(new, fs, draws, aucs),
        "comparisons": compared(new, fs, draws, aucs, COMPARISONS),
        "quarters": over_time(d, new, fs, first, draws, aucs),
        "groups": groups(new, fs),
        "reasons": reasons(new, first, fs),
        "example": example(first),
        "leaks": leaks(d, new, chosen, draws),
        "labels shuffled": shuffled(d, chosen),
        "costs": costs,
        "card": {"start": first["card"].start, "rows": first["card"].table()},
        "one rule": first["one rule"].rule[0],
    }
    (RESULTS / "test.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def afterwards(d: pd.DataFrame, shuffles: int = 20) -> dict:
    """Two questions that came up after the test was read. Nothing is chosen with the answers.

    Is the win of the trees different from zero in each year? And is 0.46 with shuffled labels just luck?
    """
    chosen = settings()
    new, past = between(d, *TEST).reset_index(drop=True), known(d, TEST[0])
    draws, rng = Draws(new), np.random.default_rng(1)
    fs, _, _ = forecasts(d, new, chosen)
    aucs = draws.aucs(fs)
    year = np.array([q[:4] for q in draws.quarters])
    pairs = {
        "trained once": ("boosting", "card"),
        "trained once, fixed directions": ("boosting, directed", "card"),
        "every year": ("boosting" + AGAIN, "card" + AGAIN),
    }
    out = {"win by year": {}, "labels shuffled": {}}
    for y in np.unique(year):
        out["win by year"][y] = {t: interval((aucs[a] - aucs[b])[:, year == y].mean(1)) for t, (a, b) in pairs.items()}
    x, xn, y = inputs(past), inputs(new), past["bad"].to_numpy()
    for m in ("card", "boosting"):
        got = [metrics.auc(draws.y, make(m, chosen).fit(x, rng.permutation(y)).predict(xn)) for _ in range(shuffles)]
        out["labels shuffled"][m] = {"times": shuffles, "mean": round(float(np.mean(got)), 4)}
        out["labels shuffled"][m] |= {"lowest": round(min(got), 4), "highest": round(max(got), 4)}
    (RESULTS / "afterwards.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def foundation(d: pd.DataFrame, good_per_quarter: int = 1000) -> dict:
    """TabICLv2 is slow, so it is asked about every bad loan and 1,000 good ones per quarter. The AUC allows that."""
    chosen = settings()
    if not chosen["frozen"]:
        raise SystemExit("settings are not frozen yet: the test period stays closed")
    if (RESULTS / "foundation.json").exists():
        raise SystemExit("results/foundation.json exists: the test period is looked at once")
    new, past = between(d, *TEST), known(d, TEST[0])
    good = new[new["bad"] == 0]
    good = good.groupby(good["approved"].dt.to_period("Q"), group_keys=False).sample(good_per_quarter, random_state=0)
    some = pd.concat([new[new["bad"] == 1], good]).sort_values("approved", kind="stable").reset_index(drop=True)
    fs, costs = {}, {}
    for m in ("boosting", "boosting, 10,000 loans", "TabICLv2"):
        began = time.perf_counter()
        model = make(m, chosen).fit(inputs(past), past["bad"].to_numpy())
        middle = time.perf_counter()
        fs[m] = model.predict(inputs(some))
        per = (time.perf_counter() - middle) / len(some) * 1000
        costs[m] = {"reads or trains": round(middle - began, 1), "per 1,000": round(per, 3)}
        print(m, costs[m], flush=True)
    draws = Draws(some)
    aucs = draws.aucs(fs)
    out = {
        "loans": len(some),
        "bad": int(some["bad"].sum()),
        "auc": {m: interval(a.mean(1)) for m, a in aucs.items()},
        "comparisons": [{"a": a, "b": b, "auc": interval((aucs[a] - aucs[b]).mean(1))} for a, b in WITH_FOUNDATION],
        "costs": costs,
    }
    (RESULTS / "foundation.json").write_text(json.dumps(out, indent=1) + "\n")
    return out
