import numpy as np
import pandas as pd
import pytest

from scorecard import card, data, metrics, models


@pytest.fixture(scope="module")
def sets(raw):
    d = data.tidy(raw)
    d = d[d["bad"].notna()]
    cut = int(len(d) * 0.7)
    return d.iloc[:cut], d.iloc[cut:]


@pytest.fixture(scope="module")
def fitted(sets):
    past, _ = sets
    return {
        n: models.make(n, {}).fit(models.inputs(past), past["bad"])
        for n in ("one rule", "card", "boosting", "boosting, directed", "boosting, 10,000 loans")
    }


def test_every_model_ranks_better_than_chance_and_gives_chances(sets, fitted):
    _, new = sets
    for name, m in fitted.items():
        p = m.predict(models.inputs(new))
        assert ((p > 0) & (p < 1)).all(), name
        assert metrics.auc(new["bad"], p) > 0.55, name


def test_the_card_on_paper_is_the_model(sets, fitted):
    """Add up the printed points by hand and get the same score."""
    _, new = sets
    c, x = fitted["card"], models.inputs(new).head(50)
    rows = c.table()
    for (_, loan), score in zip(x.iterrows(), c.score(x), strict=True):
        total = c.start
        for name in card.INPUTS:
            for row in (r for r in rows if r["input"] == name):
                if "words" in row:
                    hit = loan[name] in row["words"]
                else:
                    v = loan[name]
                    v = c.rules[name]["middle"] if pd.isna(v) else v
                    hit = (row["above"] is None or v > row["above"]) and (row["up_to"] is None or v <= row["up_to"])
                total += row["points"] * hit
        assert total == score


def test_twenty_points_double_the_odds():
    p = card.probability(np.array([600, 620]))
    assert (1 - p[0]) / p[0] == pytest.approx(50) and (1 - p[1]) / p[1] == pytest.approx(100)


def test_a_higher_rate_never_lowers_the_risk_where_that_is_promised(sets, fitted):
    _, new = sets
    x = models.inputs(new).head(40)
    for name in ("card", "boosting, directed"):
        p = np.stack([fitted[name].predict(x.assign(rate_gap=g)) for g in np.linspace(-4, 6, 25)])
        assert (np.diff(p, axis=0) >= -1e-9).all(), name


def test_what_was_not_known_at_approval_is_refused(sets):
    with pytest.raises(models.LeakError):
        models.inputs(sets[0], extra=("term",))


def test_the_scale_comes_back_after_drawing_more_bad_loans():
    y = np.r_[np.ones(500), np.zeros(49_500)]
    at = models.draw(y, 1000)
    assert y[at].mean() == pytest.approx(0.3)
    assert models.back_to_scale(np.array([0.3]), 0.3, 0.01)[0] == pytest.approx(0.01)


def test_measures():
    rng = np.random.default_rng(0)
    y, p = (rng.random(4000) < 0.2).astype(float), rng.random(4000)
    pairs = (p[y == 1][:, None] > p[y == 0][None, :]).mean()
    assert metrics.auc(y, p) == pytest.approx(pairs)
    assert metrics.auc(y, y) == 1 and metrics.expected_to_seen(y, np.full(4000, y.mean())) == pytest.approx(1)
    assert metrics.psi(p, rng.random(4000)) < 0.02 < 0.25 < metrics.psi(p, p**4)
    assert (
        metrics.approve(p, 0.8).sum() == 3200 and p[metrics.approve(p, 0.8)].max() < p[~metrics.approve(p, 0.8)].min()
    )
