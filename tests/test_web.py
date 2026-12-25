"""The browser and Python must give the same numbers, and both must be the card and the trees that were trained."""

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from scorecard import data, webmodel
from scorecard.config import ROOT, TEST
from scorecard.models import Boosting, inputs, make
from scorecard.tune import known


@pytest.fixture(scope="module")
def trained(raw):
    d = data.tidy(raw)
    past = known(d, TEST[0])
    return d, past, json.loads(json.dumps(webmodel.train(d, {})))


@pytest.fixture(scope="module", params=["just trained", "in the repository"])
def model(request, trained):
    if request.param == "just trained":
        return trained[2]
    if not webmodel.FILE.exists():
        pytest.skip("web/model.json is not there yet")
    return webmodel.load()


def random_loans(model, n=300):
    rng, out = np.random.default_rng(0), []
    for _ in range(n):
        loan = {c: float(rng.uniform(low, high * 1.2)) for c, (low, _, high) in model["limits"].items()}
        out.append(loan | {c: str(rng.choice([*w, "never seen"])) for c, w in model["words"].items()})
    return out


def run_js(model, script: str, payload):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    head = f"import * as m from '{(ROOT / 'web' / 'model.js').as_uri()}';import fs from 'fs';"
    head += "const [model, loans] = JSON.parse(fs.readFileSync(0));"
    r = subprocess.run(
        ["node", "--input-type=module", "-e", head + script],
        input=json.dumps([model, payload]), capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_javascript_and_python_agree(model):
    loans = random_loans(model)
    theirs = run_js(model, "console.log(JSON.stringify(loans.map((l) => m.predict(model, l))));", loans)
    for ours, js in zip((webmodel.predict(model, x) for x in loans), theirs, strict=True):
        assert (ours["score"], ours["points"], ours["reasons"]) == (js["score"], js["points"], js["reasons"])
        assert abs(ours["card"] - js["card"]) < 1e-12 and abs(ours["trees"] - js["trees"]) < 1e-12


def test_values_never_seen_are_reported(model):
    loan = random_loans(model, 1)[0] | {"amount": 1e9, "state": "never seen"}
    got = run_js(model, "console.log(JSON.stringify(m.outside(model, loans)));", loan)
    assert got == webmodel.outside(model, loan) and {"amount", "state"} <= set(got)


def test_the_file_is_the_trained_models(trained):
    """The plain walk through the JSON gives what the card and LightGBM themselves give."""
    _, past, model = trained
    x, y = inputs(past), past["bad"].to_numpy()
    some = x[x[list(model["limits"])].notna().all(axis=1)].head(400)
    got = pd.DataFrame([webmodel.predict(model, r) for r in some.to_dict("records")])
    card = make("card", {}).fit(x, y)
    assert (got["score"].to_numpy() == card.score(some)).all()
    np.testing.assert_allclose(got["card"], card.predict(some))
    trees = Boosting(webmodel.SMALL, directed=True).fit(x, y)
    np.testing.assert_allclose(got["trees"], trees.predict(some), rtol=2e-3)


def test_a_higher_rate_never_lowers_the_risk(model):
    low, _, high = model["limits"]["rate_gap"]
    for loan in random_loans(model, 20):
        got = [webmodel.predict(model, loan | {"rate_gap": v}) for v in np.linspace(low, high, 12)]
        for m in ("card", "trees"):
            assert (np.diff([g[m] for g in got]) >= -1e-12).all()
