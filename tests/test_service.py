import json

import pytest
from fastapi.testclient import TestClient

from scorecard import data, service, webmodel

GOOD = {"amount": 150_000, "guaranteed": 0.85, "rate_gap": 1.0, "jobs": 5}


@pytest.fixture(scope="module")
def client(raw):
    model = json.loads(json.dumps(webmodel.train(data.tidy(raw), {})))
    before, service.model = service.model, lambda: model
    yield TestClient(service.app)
    service.model = before


def test_a_loan_gets_a_score_with_reasons(client):
    r = client.post("/score", json=GOOD | {"business_age": "startup"}).json()
    assert 0 < r["chance_card"] < 1 and 0 < r["chance_trees"] < 1
    assert "business_age" in r["reasons"]
    better = client.post("/score", json=GOOD | {"business_age": "existing"}).json()
    assert better["score"] > r["score"] and better["chance_card"] < r["chance_card"]


@pytest.mark.parametrize("wrong", [{"amount": -5}, {"guaranteed": 85}, {"jobs": "many"}, {"term": 37}, {"loss": 10}])
def test_impossible_values_and_later_knowledge_are_refused(client, wrong):
    assert client.post("/score", json=GOOD | wrong).status_code == 422


def test_an_unknown_state_is_answered_with_a_warning(client):
    assert any(w.startswith("state") for w in client.post("/score", json=GOOD | {"state": "ZZ"}).json()["warnings"])
