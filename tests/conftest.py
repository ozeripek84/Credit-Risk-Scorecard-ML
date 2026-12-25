"""An invented loan book in the format of the source, names included."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    rng, n = np.random.default_rng(0), 6000
    approved = pd.Timestamp("2009-10-01") + pd.to_timedelta(rng.integers(0, 6200, n), unit="D")
    rate = 5 + 3 * rng.random(n) + np.where(approved > "2022-06-01", 4, 0)
    age = rng.choice(["Startup, Loan Funds will Open Business", "Existing, 5 or more years"], n)
    risk = 1 / (1 + np.exp(4.2 - 1.2 * np.char.startswith(age, "Startup") - 0.5 * (rate % 4)))
    charged = rng.random(n) < 2 * risk
    months = rng.integers(8, 80, n)
    off = approved + pd.to_timedelta(months * 30.44, unit="D")
    charged &= off <= pd.Timestamp("2026-09-30")
    amount = rng.integers(5, 2000, n) * 1000.0
    term = np.where(charged, months + rng.integers(1, 30, n), rng.choice([60, 84, 120], n))
    day = lambda t: pd.Series(t).dt.strftime("%Y-%m-%d")  # noqa: E731
    d = pd.DataFrame(
        {
            "BorrName": [f"Jane Doe {i}" for i in range(n)],
            "BorrStreet": [f"{i} Main Street" for i in range(n)],
            "BorrCity": "Springfield",
            "BorrZip": "12345",
            "ApprovalDate": day(approved),
            "GrossApproval": amount,
            "SBAGuaranteedApproval": amount * rng.choice([0.5, 0.75, 0.85], n),
            "InitialInterestRate": rate.round(2),
            "FixedorVariableInterestInd": rng.choice(["F", "V"], n),
            "RevolverStatus": rng.choice(["Y", "N"], n),
            "CollateralInd": rng.choice(["Y", "N"], n),
            "BusinessType": rng.choice(["CORPORATION", "INDIVIDUAL"], n),
            "BusinessAge": age,
            "ProcessingMethod": rng.choice(["SBA Express Program", "7a General"], n),
            "NaicsCode": rng.choice(["722511", "236118", "541110"], n),
            "FranchiseCode": np.where(rng.random(n) < 0.1, "S0122", None),
            "ProjectState": rng.choice(["CA", "TX", "NY", "OH"], n),
            "JobsSupported": rng.integers(0, 40, n),
            "TermInMonths": term,
            "LoanStatus": np.where(charged, "CHGOFF", np.where(rng.random(n) < 0.1, "CANCLD", "P I F")),
            "PaidInFullDate": None,
            "ChargeOffDate": day(off).where(charged),
            "GrossChargeOffAmount": np.where(charged, amount * 0.6, 0.0),
        }
    )
    return d.astype({c: "string" for c in d}).astype(object).where(d.notna(), None)
