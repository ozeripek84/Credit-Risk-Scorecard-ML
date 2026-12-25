"""The scorecard: every input is cut into groups, every group gets whole points, the points are added up.

The printed card is the model. The probability is computed from the rounded points, so a person with the card and a
pencil gets the same answer as the program.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

BASE, ODDS, DOUBLE = 600, 50, 20  # 600 points mean 50 good loans for one bad; 20 points more double that
FACTOR = DOUBLE / np.log(2)
NUMBERS = ["amount", "guaranteed", "rate_gap", "jobs"]
WORDS = [
    "fixed_rate", "revolving", "collateral", "franchise", "owner", "business_age", "programme", "sector", "state",
]  # fmt: skip
INPUTS = NUMBERS + WORDS
RISING = {"rate_gap": 1, "jobs": -1}  # +1: more never means less risk


@dataclass(frozen=True)
class CardSettings:
    groups: int = 6  # at most this many per input
    smallest: float = 0.05  # share of the loans in the smallest group
    alpha: float = 1.0  # pull on the weights of the logistic regression; larger is simpler


def _cuts(x: np.ndarray, y: np.ndarray, s: CardSettings, direction: int = 0) -> list[float]:
    """Borders between groups: a small tree finds them, and neighbours that break the direction are merged."""
    tree = DecisionTreeClassifier(max_leaf_nodes=s.groups, min_samples_leaf=s.smallest, random_state=0)
    tree.fit(x[:, None], y)
    cuts = sorted(float(t) for t in tree.tree_.threshold[tree.tree_.children_left != -1])
    while direction and cuts:
        at = np.searchsorted(cuts, x, side="left")
        share = np.array([y[at == i].mean() for i in range(len(cuts) + 1)])
        wrong = np.flatnonzero(np.diff(share) * direction < 0)
        if not len(wrong):
            break
        cuts.pop(int(wrong[0]))
    return cuts


class Scorecard:
    """`numbers`, `words` and `rising` name the inputs; the defaults are those of the loans."""

    def __init__(self, settings: CardSettings = CardSettings(), numbers=NUMBERS, words=WORDS, rising=RISING):
        self.s, self.numbers, self.names, self.rising = settings, set(numbers), [*numbers, *words], rising

    def _group(self, name: str, column: pd.Series) -> np.ndarray:
        rule = self.rules[name]
        if name in self.numbers:
            x = column.fillna(rule["middle"]).to_numpy(float)
            return np.searchsorted(rule["cuts"], x, side="left")
        return column.map(rule["of"]).fillna(rule["rest"]).to_numpy(int)

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> Scorecard:
        y, self.rules, woe = np.asarray(y, float), {}, {}
        good, bad = (y == 0).sum(), (y == 1).sum()
        for name in self.names:
            if name in self.numbers:
                middle = float(x[name].median())
                values = x[name].fillna(middle).to_numpy(float)
                self.rules[name] = {"middle": middle, "cuts": _cuts(values, y, self.s, self.rising.get(name, 0))}
            else:
                # words are put in the order of their risk (pulled to the average when rare), then grouped like numbers
                t = pd.DataFrame({"w": x[name].to_numpy(), "y": y}).groupby("w")["y"].agg(["sum", "count"])
                risk = (t["sum"] + 100 * y.mean()) / (t["count"] + 100)
                cuts = _cuts(x[name].map(risk).to_numpy(float), y, self.s)
                of = {w: int(np.searchsorted(cuts, r, side="left")) for w, r in risk.items()}
                self.rules[name] = {"of": of, "rest": int(np.searchsorted(cuts, y.mean(), side="left"))}
            at = self._group(name, x[name])
            n = max(at.max(), len(self.rules[name].get("cuts", []))) + 1
            n = max(n, max(self.rules[name].get("of", {"": 0}).values()) + 1)
            g, b = (np.bincount(at, weights=(y == k).astype(float), minlength=n) + 0.5 for k in (0, 1))
            woe[name] = np.log((g / good) / (b / bad))  # above zero: safer than the average
        z = np.column_stack([woe[n][self._group(n, x[n])] for n in self.names])
        lr = LogisticRegression(alpha=self.s.alpha, max_iter=1000).fit(z, 1 - y)
        weight = np.clip(lr.coef_[0], 0, None)  # a negative weight would turn a group against its own record
        lr_base = float(lr.intercept_[0])
        start = BASE + FACTOR * (lr_base - np.log(ODDS))
        self.points, self.start = {}, 0
        for name, w in zip(self.names, weight, strict=True):
            self.points[name] = np.rint(FACTOR * w * woe[name]).astype(int)
        self.start = int(np.rint(start))
        share = {n: np.bincount(self._group(n, x[n]), minlength=len(self.points[n])) / len(y) for n in self.names}
        self.usual = {n: float(share[n] @ self.points[n]) for n in self.names}  # the points of an average loan
        return self

    def parts(self, x: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({n: self.points[n][self._group(n, x[n])] for n in self.names}, index=x.index)

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.start + self.parts(x).sum(axis=1).to_numpy()

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return probability(self.score(x))

    def against(self, x: pd.DataFrame) -> pd.DataFrame:
        """How much each input speaks against a loan, in points below an average loan."""
        return pd.Series(self.usual) - self.parts(x)

    def table(self) -> list[dict]:
        """The card as rows: input, group in words, points."""
        rows = []
        for n in self.names:
            rule, points = self.rules[n], self.points[n]
            for i, p in enumerate(points):
                if n in self.numbers:
                    low = rule["cuts"][i - 1] if i else None
                    high = rule["cuts"][i] if i < len(rule["cuts"]) else None
                    rows.append({"input": n, "above": low, "up_to": high, "points": int(p)})
                elif words := sorted(w for w, g in rule["of"].items() if g == i):
                    rows.append({"input": n, "words": words, "points": int(p)})
        return rows


def probability(score: np.ndarray) -> np.ndarray:
    return 1 / (1 + ODDS * np.exp((np.asarray(score, float) - BASE) / FACTOR))
