"""Is a column really known at approval? Compare the same loans in two snapshots of the source.

If a column only changes for loans that were charged off in between, it was written with knowledge of the outcome.
A model that reads it predicts the past.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import OLD_SNAPSHOT, RESULTS, SNAPSHOT
from .data import AT_APPROVAL, KEEP, PERSONAL, SUSPECT, fetch, hashed_key

COLUMNS = [c for c in AT_APPROVAL + SUSPECT if c != "ApprovalDate"]  # the date is part of the key

GROUPS = {"still running": "EXEMPT", "paid back in between": "PIF", "charged off in between": "CHGOFF"}
FLAGS = ["RevolverStatus", "CollateralInd"]


def keyed(snapshot: str) -> pd.DataFrame:
    raw = fetch(snapshot, KEEP + PERSONAL)
    key = hashed_key(raw)
    raw = raw.drop(columns=PERSONAL)
    raw.index = key
    return raw[~raw.index.duplicated(keep=False)]


def plain(t: pd.DataFrame) -> pd.DataFrame:
    """The same value in the same form: 60, 60.0 and "60 " are no change, and neither are TRUE and Y."""
    out = {}
    for c in COLUMNS:
        text = t[c].fillna("").astype(str).str.strip().str.upper()
        if c in FLAGS:
            text = text.replace({"TRUE": "Y", "1": "Y", "FALSE": "N", "0": "N"})
        number = pd.to_numeric(text, errors="coerce").astype(float)
        out[c] = text.where(number.isna(), number.round(4).astype(str))
    return pd.DataFrame(out, index=t.index)


def same_loans(old: pd.DataFrame, new: pd.DataFrame, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The loans that were running in the old snapshot and are `end` in the new one, in the same order."""
    both = old.index.intersection(new.index)
    a, b = old.loc[both], new.loc[both]
    status = lambda t: t["LoanStatus"].str.replace(" ", "")  # noqa: E731
    mask = status(a).eq("EXEMPT") & status(b).eq(end)
    return a[mask], b[mask]


def compare(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    both = int(len(old.index.intersection(new.index)))
    out = {"loans": [len(old), len(new)], "loans matched": both, "groups": {}}
    for name, end in GROUPS.items():
        a, b = same_loans(old, new, end)
        x, y = plain(a), plain(b)
        out["groups"][name] = {"loans": len(a)} | {c: round(float((x[c] != y[c]).mean()), 4) for c in COLUMNS}
    return out


def whole_years(d: pd.DataFrame) -> dict:
    """The trace in a single snapshot: loans are written for whole years, unless someone changed the term."""
    status = d["LoanStatus"].str.replace(" ", "")
    term = pd.to_numeric(d["TermInMonths"], errors="coerce")
    return {
        s: {
            "loans": int((status == s).sum()),
            "whole years": round(float(np.mean(term[status == s] % 12 == 0)), 4),
        }
        for s in ("PIF", "EXEMPT", "CHGOFF")
    }


def still_whole_years(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Share of the loans whose term is in whole years, in both snapshots."""
    whole = lambda t: round(float((pd.to_numeric(t["TermInMonths"], errors="coerce") % 12 == 0).mean()), 4)  # noqa: E731
    out = {}
    for name, end in GROUPS.items():
        out[name] = [whole(t) for t in same_loans(old, new, end)]
    return out


def what_term_became(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """The loans charged off in between: is the new term longer or shorter, and is it near the age at charge-off?"""
    a, b = same_loans(old, new, "CHGOFF")
    was, now = (pd.to_numeric(t["TermInMonths"], errors="coerce") for t in (a, b))
    date = lambda c: pd.to_datetime(b[c], errors="coerce", format="mixed")  # noqa: E731
    age = (date("ChargeOffDate") - date("ApprovalDate")).dt.days / 30.44
    share = lambda m: round(float(m.mean()), 4)  # noqa: E731
    return {
        "loans": len(a),
        "shorter": share(now < was),
        "longer": share(now > was),
        "old term within 6 months of the age at charge-off": share((was - age).abs() <= 6),
        "new term within 6 months of the age at charge-off": share((now - age).abs() <= 6),
        "median term, old and new": [float(was.median()), float(now.median())],
        "median age at charge-off": round(float(age.median()), 1),
    }


def moves(old: pd.DataFrame, new: pd.DataFrame, columns=("BusinessAge", "BusinessType", "ProcessingMethod")) -> dict:
    """For the loans charged off in between: from which word to which, and how many."""
    a, b = same_loans(old, new, "CHGOFF")
    x, y, out = plain(a), plain(b), {}
    for c in columns:
        at = x[c] != y[c]
        out[c] = (x[c][at].replace("", "(empty)") + " -> " + y[c][at].replace("", "(empty)")).value_counts().to_dict()
    return out


def run() -> dict:
    old, new = keyed(OLD_SNAPSHOT), keyed(SNAPSHOT)
    out = {"old": OLD_SNAPSHOT, "new": SNAPSHOT} | compare(old, new)
    out |= {"whole years, March and September": still_whole_years(old, new), "moves": moves(old, new)}
    out |= {"charged off in between": what_term_became(old, new), "term in whole years": whole_years(new)}
    (RESULTS / "audit.json").write_text(json.dumps(out, indent=1) + "\n")
    return out
