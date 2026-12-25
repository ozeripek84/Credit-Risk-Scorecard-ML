"""The whole test on the invented loan book."""

import json

import numpy as np
import pandas as pd
import pytest

from scorecard import data, fairness, measure, metrics, refused, tune

SMALL = {"n_estimators": 40, "min_child_samples": 20}


@pytest.fixture(scope="module")
def results(raw, tmp_path_factory):
    path, patch = tmp_path_factory.mktemp("results"), pytest.MonkeyPatch()
    for module in (tune, measure, refused, fairness):
        patch.setattr(module, "RESULTS", path)
    patch.setattr(tune, "SETTINGS", path / "settings.json")
    patch.setattr(measure, "DRAWS", 50)
    d = data.tidy(raw)
    with pytest.raises(SystemExit, match="not frozen"):
        measure.run(d)
    (path / "settings.json").write_text(json.dumps({"frozen": True, "card": {}, "boosting": SMALL}))
    yield d, measure.run(d), refused.run(d), path
    patch.undo()


def test_the_test_runs_once(results):
    d, *_ = results
    with pytest.raises(SystemExit, match="looked at once"):
        measure.run(d)


def test_every_quarter_and_every_model_is_there(results):
    _, r, *_ = results
    assert len(r["quarters"]) == 19 and r["quarters"][-1]["known on"] == "2026-09-30"
    assert set(r["models"]) == {*measure.MODELS, "card, every year", "boosting, every year"}
    for m in r["models"].values():
        assert m["auc"][1] <= m["auc"][0] + 0.02 and m["auc"][0] - 0.02 <= m["auc"][2]


def test_retraining_only_uses_outcomes_that_were_known(results):
    d, *_ = results
    for year in measure.YEARS:
        past = tune.known(d, pd.Timestamp(year, 1, 1))
        done = past["approved"] + pd.DateOffset(months=36)
        assert (done < pd.Timestamp(year, 1, 1)).all() and past["bad"].notna().all()


def test_the_leaks_jump_and_shuffled_labels_do_not(results):
    _, r, *_ = results
    fair = r["models"]["boosting"]["auc"][0]
    assert r["leaks"]["the amount charged off"]["auc"] > 0.95 > fair
    assert r["leaks"]["the term"]["auc"] > fair + 0.1
    assert all(abs(v - 0.5) < 0.12 for v in r["labels shuffled"].values())


def test_redrawn_auc_is_the_auc(results):
    d, *_ = results
    new = tune.between(d, *measure.TEST).reset_index(drop=True)
    p = np.random.default_rng(1).integers(0, 9, len(new)) + 2.0 * new["bad"].to_numpy()
    draws = measure.Draws(new, n=3)
    got = draws.aucs({"p": p})["p"][0]
    assert got == pytest.approx([metrics.auc(draws.y[at], p[at]) for at in draws.at])


def test_the_refused_are_riskier_and_every_way_is_measured(results):
    *_, r, _ = results
    assert 0.2 < r["refused in the past"] < 0.75 and len(r["models"]) == 6


def test_the_measure_of_fairness_reacts(results, monkeypatch):
    rng, n = np.random.default_rng(0), 3000
    raw = pd.DataFrame({k: rng.normal(size=n) for k in fairness.NAMES})
    raw["X2"], raw["X5"] = rng.integers(1, 3, n), rng.integers(21, 60, n)
    raw["Y"] = (rng.random(n) < 0.2 + 0.2 * (raw["X6"] > 0.5)).astype(int)
    r = fairness.run(fairness.tidy(raw))
    gap = lambda m: abs(np.diff([r["models"][m]["groups"][g]["approved"] for g in ("women", "men")])[0])  # noqa: E731
    assert gap("boosting, made unfair on purpose") > gap("boosting") + 0.1
    assert 0.4 < r["guessing from the other inputs, auc"]["women"] < 0.6
