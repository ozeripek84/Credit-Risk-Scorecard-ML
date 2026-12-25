"""Download the loans, drop who borrowed, and work out what was known when.

The source names the borrowers. For a sole owner that is the name of a person, so names and addresses are dropped
while the file is read and never reach the disk.
"""

from __future__ import annotations

import io
import zlib

import httpx
import numpy as np
import pandas as pd

from .config import AS_OF, BASE, DATA, FILES, HORIZON, SNAPSHOT

# What is kept. Everything else in the source, names and addresses first of all, is not even parsed.
AT_APPROVAL = [
    "ApprovalDate", "GrossApproval", "SBAGuaranteedApproval", "InitialInterestRate", "FixedorVariableInterestInd",
    "RevolverStatus", "CollateralInd", "BusinessType", "BusinessAge", "ProcessingMethod", "NaicsCode",
    "FranchiseCode", "ProjectState", "JobsSupported",
]  # fmt: skip
SUSPECT = ["TermInMonths"]  # says it is known at approval, but is written again later: see audit.py
OUTCOME = ["LoanStatus", "PaidInFullDate", "ChargeOffDate", "GrossChargeOffAmount"]
KEEP = AT_APPROVAL + SUSPECT + OUTCOME
PERSONAL = ["BorrName", "BorrStreet", "BorrCity", "BorrZip"]  # only ever read to be hashed, in audit.py


def pieces(name: str):
    """The file in pieces, held in memory only."""
    with httpx.stream("GET", f"{BASE}/{name}", timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        yield from r.iter_bytes(1 << 20)


def read(source, columns: list[str]) -> pd.DataFrame:
    """Only `columns` are parsed. Older snapshots spell the same names in small letters."""
    names = {c.lower(): c for c in columns}
    wanted = lambda c: c.lower() in names  # noqa: E731
    d = pd.read_csv(source, usecols=wanted, dtype=str, encoding="latin1", on_bad_lines="error")
    d.columns = [names[c.lower()] for c in d]
    if missing := set(columns) - set(d):
        raise ValueError(f"the source has no column {sorted(missing)}")
    return d[columns]


def fetch(snapshot: str = SNAPSHOT, columns: list[str] | None = None) -> pd.DataFrame:
    parts = []
    for name in FILES:
        buffer = io.BytesIO()
        for chunk in pieces(name.format(snapshot)):
            buffer.write(chunk)
        buffer.seek(0)
        parts.append(read(buffer, columns or KEEP))
    return pd.concat(parts, ignore_index=True)


AGES = {
    "Startup, Loan Funds will Open Business": "startup",
    "New, Less than 1 Year old": "new",
    "New Business or 2 years or less": "new",
    "Less than 3 years old but at least 2": "existing",
    "Less than 4 years old but at least 3": "existing",
    "Less than 5 years old but at least 4": "existing",
    "Existing, 5 or more years": "existing",
    "Existing or more than 2 years old": "existing",
    "Change of Ownership": "new owner",
}
METHODS = {
    "SBA Express Program": "express",
    "Preferred Lenders Program": "preferred lender",
    "7a General": "general",
    "Certified Lenders Program": "general",
    "Small Loan Advantage Initiative": "community",
    "Community Advantage Initiative": "community",
    "Community Express": "community",
    "Rural Loan Initiative": "community",
    "Patriot Express Loans": "express",
}
SECTORS = {
    "11": "farming", "21": "mining and energy", "22": "mining and energy", "23": "construction",
    "31": "manufacturing", "32": "manufacturing", "33": "manufacturing", "42": "wholesale", "44": "retail",
    "45": "retail", "48": "transport", "49": "transport", "51": "information", "52": "finance",
    "53": "real estate", "54": "professional services", "56": "support services", "61": "education",
    "62": "health", "71": "leisure", "72": "food and hotels", "81": "personal services",
}  # fmt: skip


def tidy(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per loan that was paid out, with inputs in plain units and the outcome with its dates."""
    status = raw["LoanStatus"].str.replace(" ", "")
    raw = raw[~status.isin(["CANCLD", "COMMIT"]) & status.notna()]  # never paid out: no risk was taken
    number = lambda c: pd.to_numeric(raw[c], errors="coerce")  # noqa: E731
    date = lambda c: pd.to_datetime(raw[c], errors="coerce")  # noqa: E731
    approved = date("ApprovalDate")
    out = pd.DataFrame(
        {
            "approved": approved,
            "amount": number("GrossApproval"),
            "guaranteed": number("SBAGuaranteedApproval") / number("GrossApproval"),
            "rate": number("InitialInterestRate"),
            "jobs": number("JobsSupported"),
            "fixed_rate": np.where(raw["FixedorVariableInterestInd"].eq("F"), "yes", "no"),
            "revolving": np.where(raw["RevolverStatus"].isin(["Y", "1"]), "yes", "no"),
            "collateral": np.where(raw["CollateralInd"].eq("Y"), "yes", "no"),
            "franchise": np.where(raw["FranchiseCode"].notna(), "yes", "no"),
            "owner": raw["BusinessType"].str.lower().fillna("corporation"),
            "business_age": raw["BusinessAge"].map(AGES).fillna("unknown"),
            "programme": raw["ProcessingMethod"].str.strip().map(METHODS).fillna("other"),
            "sector": raw["NaicsCode"].str[:2].map(SECTORS).fillna("other"),
            "state": raw["ProjectState"].fillna("??"),
            "term": number("TermInMonths"),
            "charged_off": date("ChargeOffDate"),
            "loss": number("GrossChargeOffAmount").fillna(0.0),
        }
    )
    out = out[out["approved"].notna() & (out["amount"] > 0)].sort_values("approved", kind="stable")
    return add_relative_rate(out.reset_index(drop=True)).pipe(label)


def add_relative_rate(d: pd.DataFrame) -> pd.DataFrame:
    """The rate against the usual rate of the month before, because the general level moved from 6% to 10.5%."""
    month = d["approved"].dt.to_period("M")
    usual = d.groupby(month)["rate"].median()
    before = usual.reindex(pd.period_range(usual.index.min() - 1, usual.index.max(), freq="M")).shift(1)
    d["rate_gap"] = d["rate"] - month.map(before).astype(float)
    return d


def label(d: pd.DataFrame, as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    """1: charged off within the horizon. 0: the whole horizon passed without that. Empty: too young to say."""
    end = d["approved"] + pd.DateOffset(months=HORIZON)
    bad = d["charged_off"].notna() & (d["charged_off"] <= end)
    d["bad"] = np.where(end > as_of, np.nan, bad.astype(float))
    d["lost"] = np.where(bad, d["loss"], 0.0)
    return d


def download() -> pd.DataFrame:
    DATA.mkdir(exist_ok=True)
    d = tidy(fetch())
    d.to_parquet(DATA / "loans.parquet", compression="zstd")
    return d


def load() -> pd.DataFrame:
    path = DATA / "loans.parquet"
    if not path.exists():
        raise FileNotFoundError("no data yet; run: uv run scorecard download")
    return pd.read_parquet(path)


def hashed_key(raw: pd.DataFrame) -> np.ndarray:
    """A number that is the same for the same loan in two snapshots. It stays in memory and is never stored."""
    day = pd.to_datetime(raw["ApprovalDate"], errors="coerce", format="mixed").dt.strftime("%Y%m%d").fillna("")
    text = day + "|" + raw[PERSONAL].fillna("").agg("|".join, axis=1).str.upper().str.replace(r"\s+", " ", regex=True)
    return np.array([zlib.crc32(t.encode()) << 32 | zlib.adler32(t.encode()) for t in text])
