import io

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
