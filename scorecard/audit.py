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


def keyed(snapshot: str) -> pd.DataFrame:
    raw = fetch(snapshot, KEEP + PERSONAL)
    key = hashed_key(raw)
    raw = raw.drop(columns=PERSONAL)
    raw.index = key
    return raw[~raw.index.duplicated(keep=False)]


def plain(t: pd.DataFrame) -> pd.DataFrame:
    """The same value in the same form: 60, 60.0 and "60 " are no change."""
    out = {}
    for c in COLUMNS:
        text = t[c].fillna("").astype(str).str.strip().str.upper()
        number = pd.to_numeric(text, errors="coerce")
        out[c] = text.where(number.isna(), number.round(4).astype(str))
    return pd.DataFrame(out, index=t.index)


def compare(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    both = old.index.intersection(new.index)
    a, b = old.loc[both], new.loc[both]
    status = lambda t: t["LoanStatus"].str.replace(" ", "")  # noqa: E731
    was, now = status(a), status(b)
    groups = {
        "still running": was.eq("EXEMPT") & now.eq("EXEMPT"),
        "paid back in between": was.eq("EXEMPT") & now.eq("PIF"),
        "charged off in between": was.eq("EXEMPT") & now.eq("CHGOFF"),
    }
    out = {"loans": [len(old), len(new)], "loans matched": int(len(both)), "groups": {}}
    for name, mask in groups.items():
        x, y = plain(a[mask]), plain(b[mask])
        out["groups"][name] = {"loans": int(mask.sum())} | {c: round(float((x[c] != y[c]).mean()), 4) for c in COLUMNS}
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


def run() -> dict:
    old, new = keyed(OLD_SNAPSHOT), keyed(SNAPSHOT)
    out = {"old": OLD_SNAPSHOT, "new": SNAPSHOT} | compare(old, new) | {"term in whole years": whole_years(new)}
    (RESULTS / "audit.json").write_text(json.dumps(out, indent=1) + "\n")
    return out
