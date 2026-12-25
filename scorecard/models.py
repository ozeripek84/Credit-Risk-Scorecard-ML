"""The rivals of the card. Every model has fit(x, y) and predict(x), and predict returns the chance of a bad loan."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .card import INPUTS, NUMBERS, RISING, WORDS, CardSettings, Scorecard, _cuts


class LeakError(ValueError):
    """An input was asked for that was not known at approval."""


def inputs(d: pd.DataFrame, extra: tuple[str, ...] = (), allow_leak: bool = False) -> pd.DataFrame:
    """The only way from loans to model inputs. What was not known at approval is refused."""
    if extra and not allow_leak:
        raise LeakError(f"not known at approval: {', '.join(extra)}")
    return d[[*INPUTS, *extra]]


class OneRule:
    """The single input that separates best in training, in groups."""

    def fit(self, x, y):
        y, best = np.asarray(y, float), -1.0
        for name in INPUTS:
            card = CardSettings()
            if name in NUMBERS:
                mid = float(x[name].median())
                v = x[name].fillna(mid).to_numpy(float)
                cuts = _cuts(v, y, card)
                at = np.searchsorted(cuts, v, side="left")
                rule = (name, mid, cuts, None)
            else:
                levels = x[name].value_counts().index
                of = {w: i for i, w in enumerate(levels)}
                at = x[name].map(of).to_numpy(int)
                rule = (name, None, None, of)
            n = np.bincount(at)
            share = (np.bincount(at, weights=y) + 100 * y.mean()) / (n + 100)
            spread = float(n @ (share - y.mean()) ** 2)
            if spread > best:
                best, self.rule, self.share, self.mean = spread, rule, share, float(y.mean())
        return self

    def predict(self, x):
        name, mid, cuts, of = self.rule
        if of is None:
            return self.share[np.searchsorted(cuts, x[name].fillna(mid).to_numpy(float), side="left")]
        return x[name].map(lambda w: self.share[of[w]] if w in of else self.mean).to_numpy(float)


@dataclass(frozen=True)
class BoostSettings:
    n_estimators: int = 400
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 200
    colsample_bytree: float = 0.6
    subsample: float = 0.8
    reg_lambda: float = 10.0


class Boosting:
    def __init__(self, settings: BoostSettings = BoostSettings(), directed: bool = False):
        self.s, self.directed = settings, directed

    def _frame(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        for c in self.words:
            x[c] = pd.Categorical(x[c], categories=self.words[c])
        return x

    def fit(self, x, y):
        self.words = {c: sorted(x[c].unique()) for c in WORDS if c in x}
        rules = [RISING.get(c, 0) for c in x] if self.directed else None
        self.model = lgb.LGBMClassifier(
            **asdict(self.s), subsample_freq=1, monotone_constraints=rules, random_state=0, n_jobs=4, verbose=-1
        ).fit(self._frame(x), np.asarray(y, int))
        return self

    def predict(self, x):
        return self.model.predict_proba(self._frame(x))[:, 1]

    def against(self, x) -> pd.DataFrame:
        """How much each input pushes the risk of a loan up, in log odds against an average loan (SHAP values)."""
        got = self.model.booster_.predict(self._frame(x), pred_contrib=True)
        return pd.DataFrame(got[:, :-1], columns=list(x), index=x.index)


def draw(y: np.ndarray, rows: int, bad_share: float = 0.3, seed: int = 0) -> np.ndarray:
    """Rows for a model with a short memory: bad loans are rare, so more of them are taken than there are."""
    rng, y = np.random.default_rng(seed), np.asarray(y)
    bad, good = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n = min(len(bad), int(rows * bad_share))
    return np.sort(np.r_[rng.choice(bad, n, replace=False), rng.choice(good, min(len(good), rows - n), replace=False)])


def back_to_scale(p: np.ndarray, seen: float, true: float) -> np.ndarray:
    """Undo the extra bad loans of draw(): the odds are multiplied by a known number."""
    odds = p / (1 - p) * (true / (1 - true)) / (seen / (1 - seen))
    return odds / (1 + odds)


class Sampled:
    """Any model on `rows` past loans, with the chance put back to the scale of all loans."""

    def __init__(self, model, rows: int = 10_000):
        self.model, self.rows = model, rows

    def fit(self, x, y):
        y = np.asarray(y, float)
        at = draw(y, self.rows)
        self.seen, self.true = y[at].mean(), y.mean()
        self.model.fit(x.iloc[at], y[at])
        return self

    def predict(self, x):
        return back_to_scale(np.clip(self.model.predict(x), 1e-6, 1 - 1e-6), self.seen, self.true)


class Foundation:
    """TabICLv2: nothing is trained, it reads past loans as examples and answers."""

    def fit(self, x, y):
        from tabicl import TabICLClassifier

        self.codes = {c: {w: i for i, w in enumerate(sorted(x[c].unique()))} for c in WORDS}
        self.model = TabICLClassifier(device="cpu", random_state=0).fit(self._frame(x), np.asarray(y, int))
        return self

    def _frame(self, x):
        return x.assign(**{c: x[c].map(of).fillna(-1).astype(int) for c, of in self.codes.items()})

    def predict(self, x, batch: int = 5000):
        parts = [self.model.predict_proba(self._frame(x.iloc[i : i + batch])) for i in range(0, len(x), batch)]
        return np.concatenate(parts)[:, 1]


def make(name: str, chosen: dict):
    boost = BoostSettings(**chosen.get("boosting", {}))
    return {
        "one rule": lambda: OneRule(),
        "card": lambda: Scorecard(CardSettings(**chosen.get("card", {}))),
        "boosting": lambda: Boosting(boost),
        "boosting, directed": lambda: Boosting(boost, directed=True),
        "boosting, 10,000 loans": lambda: Sampled(Boosting(boost)),
        "TabICLv2": lambda: Sampled(Foundation()),
    }[name]()
