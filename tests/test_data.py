import io
import json

import numpy as np
import pandas as pd
import pytest

from scorecard import audit, config, data


@pytest.fixture(scope="module")
def loans(raw):
    return data.tidy(raw)


def test_names_and_addresses_are_not_even_parsed(raw):
    got = data.read(io.BytesIO(raw.to_csv(index=False).encode("latin1")), data.KEEP)
    assert not set(got) & set(data.PERSONAL)
    assert not any("Jane" in str(v) or "Main Street" in str(v) for v in got.head(50).to_numpy().ravel())


def test_the_kept_table_has_only_known_columns(loans):
    known = "approved amount guaranteed rate rate_gap jobs fixed_rate revolving collateral franchise owner"
    known += " business_age programme sector state term charged_off loss bad lost"
    assert set(loans) == set(known.split())


def test_young_loans_have_no_label(loans):
    young = loans["approved"] > config.AS_OF - pd.DateOffset(months=config.HORIZON)
    assert young.any() and loans.loc[young, "bad"].isna().all() and loans.loc[~young, "bad"].notna().all()


def test_a_late_charge_off_is_not_bad_and_an_early_one_is():
    d = pd.DataFrame(
        {
            "approved": pd.to_datetime(["2015-01-10"] * 3),
            "charged_off": pd.to_datetime(["2018-01-10", "2018-01-11", None]),
            "loss": [10.0, 10.0, 0.0],
        }
    )
    assert data.label(d)["bad"].tolist() == [1.0, 0.0, 0.0]
    assert d["lost"].tolist() == [10.0, 0.0, 0.0]


def test_the_split_uses_only_outcomes_that_were_known():
    assert config.known_until(config.TEST[0]) == config.VALIDATION[1]
    assert config.known_until(config.VALIDATION[0]) == pd.Timestamp("2011-12-31")
    assert config.known_until(config.AS_OF + pd.Timedelta(days=1)) == config.TEST[1]


def test_the_relative_rate_looks_only_at_the_month_before(loans):
    month = loans["approved"].dt.to_period("M")
    at = month == pd.Period("2015-06")
    usual = loans.loc[month == pd.Period("2015-05"), "rate"].median()
    assert np.allclose(loans.loc[at, "rate_gap"], loans.loc[at, "rate"] - usual)


def test_the_audit_finds_a_column_that_is_written_after_the_outcome(raw):
    old = raw.copy()
    old["LoanStatus"] = "EXEMPT"
    new = old.copy()
    gone = np.arange(len(new)) % 10 == 0
    new.loc[gone, ["LoanStatus", "TermInMonths"]] = ["CHGOFF", "37"]
    for t in (old, new):
        t.index = data.hashed_key(t)
    got = audit.compare(old, new)["groups"]
    assert got["charged off in between"]["TermInMonths"] > 0.9
    assert got["charged off in between"]["GrossApproval"] == 0
    assert got["still running"]["TermInMonths"] == 0


def test_another_spelling_of_the_same_value_is_no_change(raw):
    """The snapshot of March writes 25000, TRUE and 10/1/2009 where September writes 25000.0, Y and 2009-10-01."""
    new = raw.copy()
    new["LoanStatus"] = "EXEMPT"
    old = new.copy()
    for c in ("GrossApproval", "SBAGuaranteedApproval", "JobsSupported", "TermInMonths"):
        old[c] = pd.to_numeric(old[c]).map(lambda v: f"{v:.10g}")
        new[c] = pd.to_numeric(new[c]).map(lambda v: f"{float(v)}")
    for c in ("RevolverStatus", "CollateralInd"):
        old[c] = old[c].map({"Y": "TRUE", "N": "FALSE"})
    old["ApprovalDate"] = pd.to_datetime(old["ApprovalDate"]).map(lambda t: f"{t.month}/{t.day}/{t.year}")
    for t in (old, new):
        t.index = data.hashed_key(t)
    got = audit.compare(old, new)["groups"]["still running"]
    assert got.pop("loans") == len(raw)
    assert set(got.values()) == {0.0}


def test_the_audit_writes_counts_only(raw, tmp_path, monkeypatch, capsys):
    """No name, no address and no key made from them may leave the memory."""
    monkeypatch.setattr(audit, "RESULTS", tmp_path)
    monkeypatch.setattr(audit, "fetch", lambda snapshot, columns: raw[columns].copy())
    printed = json.dumps(audit.run()) + capsys.readouterr().out
    written = "".join(p.read_text() for p in tmp_path.iterdir())
    for text in (printed, written):
        assert "Jane" not in text and "MAIN STREET" not in text.upper() and "12345" not in text
        assert not any(str(k) in text for k in data.hashed_key(raw)[:500])


def test_small_letters_in_the_header_are_the_same_columns(raw):
    text = raw.rename(columns=str.lower).to_csv(index=False).encode("latin1")
    assert list(data.read(io.BytesIO(text), data.KEEP)) == data.KEEP
