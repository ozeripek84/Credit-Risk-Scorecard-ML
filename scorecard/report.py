"""Build README.md and the papers in docs/ from their templates and the result files.

Every number in those pages comes from results/*.json. `scorecard report --check` rebuilds them in memory and ends
with exit code 1 when a page differs, so a number changed by hand cannot survive the tests.
"""

from __future__ import annotations

import json
import re

from .config import RESULTS, ROOT

DOCS = ROOT / "docs"
PAGES = {
    DOCS / "README.template.md": ROOT / "README.md",
    DOCS / "RESULTS.template.md": DOCS / "RESULTS.md",
    DOCS / "MODEL_CARD.template.md": DOCS / "MODEL_CARD.md",
    DOCS / "TECHNICAL_FILE.template.md": DOCS / "TECHNICAL_FILE.md",
}
NAMES = {
    "one rule": "One rule: the amount",
    "card": "Scorecard",
    "boosting": "Boosted trees",
    "boosting, directed": "Boosted trees, fixed directions",
    "boosting, 10,000 loans": "Boosted trees on 10,000 loans",
    "card, every year": "Scorecard, trained again every January",
    "boosting, every year": "Boosted trees, trained again every January",
    "TabICLv2": "TabICLv2, reads 10,000 loans",
}
AGAIN = ", every year"
PAIRS = {
    ("boosting", "card"): "Trees against the card",
    ("boosting" + AGAIN, "card" + AGAIN): "The same, both trained again every January",
    ("boosting", "boosting, directed"): "Free trees against trees with fixed directions",
    ("card" + AGAIN, "card"): "Card: trained again every January against once",
    ("boosting" + AGAIN, "boosting"): "Trees: trained again every January against once",
    ("TabICLv2", "boosting, 10,000 loans"): "TabICLv2 against trees on the same 10,000 loans",
    ("TabICLv2", "boosting"): "TabICLv2 against trees on all loans",
}
INPUT = {
    "amount": "Amount, US dollars",
    "guaranteed": "Share guaranteed by the state",
    "rate_gap": "Rate above the usual rate, points",
    "jobs": "People who work there",
    "fixed_rate": "Fixed rate",
    "revolving": "Revolving credit line",
    "collateral": "Collateral",
    "franchise": "Franchise",
    "owner": "Legal form",
    "business_age": "Age of the business",
    "programme": "Programme",
    "sector": "Sector",
    "state": "State",
}
MOVED, WRONG = 0.1, (0.8, 1.25)  # the usual first warning of the PSI, and when a forecast counts as off


def results() -> dict:
    r = {p.stem: json.loads(p.read_text()) for p in RESULTS.glob("*.json")}
    quarters, models = r["test"]["quarters"], r["test"]["models"]
    off = lambda m: [q["quarter"] for q in quarters if not WRONG[0] <= q[m]["expected to seen"] <= WRONG[1]]  # noqa: E731
    r["quarter"] = {q["quarter"]: q | {"share": q["bad"] / q["loans"]} for q in quarters}
    ages = [q["psi of inputs"]["business_age"] for q in quarters]
    r["found"] = {
        "age shift": [min(ages), max(ages)],
        "best on validation": {
            m: max(t["auc"] for t in r["tuning"]["trials"] if t["model"] == m) for m in ("card", "boosting")
        },
        "trees over foundation": -r["foundation"]["comparisons"][1]["auc"][0],
        "directed gain": -r["test"]["comparisons"][2]["auc"][0],
        "random gain": round(r["test"]["leaks"]["a random split"]["auc"] - models["boosting"]["auc"][0], 4),
        "women less men": {
            m: v["groups"]["women"]["approved"] - v["groups"]["men"]["approved"]
            for m, v in r["fairness"]["models"].items()
        },
        "win": [round(v, 4) for v in r["test"]["comparisons"][0]["auc"]],
        "quarters": len(quarters),
        "off, card": len(off("card")),
        "off, boosting": len(off("boosting")),
        "off, card, every year": len(off("card, every year")),
        "off, boosting, every year": len(off("boosting, every year")),
        "psi alarms, card": sum(q["psi of the score"]["card"] > MOVED for q in quarters),
        "psi alarms, boosting": sum(q["psi of the score"]["boosting"] > MOVED for q in quarters),
        "trees win in quarters": sum(q["boosting"]["auc"] > q["card"]["auc"] for q in quarters),
        "saved": models["card"]["charged off among approved"] - models["boosting"]["charged off among approved"],
        "term gain": round(r["test"]["leaks"]["the term"]["auc"] - models["boosting"]["auc"][0], 4),
    }
    return r


def grid(head: list[str], rows: list[list[str]]) -> str:
    line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"  # noqa: E731
    return "\n".join([line(head), line([":--"] + ["--:"] * (len(head) - 1)), *(line(r) for r in rows)])


def pct(v: float, digits: int = 1) -> str:
    return f"{100 * v:.{digits}f}%"


def million(v: float, sign: str = "") -> str:
    return f"{v / 1e6:{sign},.0f}"


def table_main(r: dict) -> str:
    rows, models = [], r["test"]["models"]
    for m in sorted(models, key=list(NAMES).index):
        v = models[m]
        a, low, high = v["auc"]
        rows.append(
            [NAMES[m], f"{a:.3f} ({low:.3f} to {high:.3f})", f"{v['expected to seen']:.2f}"]
            + [pct(v["bad among approved"], 2), million(v["charged off among approved"])]
        )
    head = ["Model", "AUC (95% interval)", "Expected / seen", "Bad among approved", "Charged off, USD million"]
    return grid(head, rows)


def table_comparisons(r: dict) -> str:
    rows = []
    for c in r["test"]["comparisons"] + r["foundation"]["comparisons"]:
        a, low, high = c["auc"]
        verdict = "not shown" if low <= 0 <= high else ("better" if a > 0 else "worse")
        money = "not measured"
        if "charged off" in c:
            m, lo, hi = c["charged off"]
            money = f"{million(m, '+')} ({million(lo, '+')} to {million(hi, '+')})"
        rows.append([PAIRS[c["a"], c["b"]]] + [f"{a:+.4f} ({low:+.4f} to {high:+.4f})", verdict, money])
    return grid(["Comparison", "AUC, difference", "Verdict", "Charged off, USD million"], rows)


def table_years(r: dict) -> str:
    rows = []
    for y, v in r["afterwards"]["win by year"].items():
        cells = [f"{a:+.3f} ({low:+.3f} to {high:+.3f})" for a, low, high in v.values()]
        rows.append([y if y != "2023" else "2023, to September", *cells])
    return grid(["Win of the trees over the card, AUC", *(k[0].upper() + k[1:] for k in v)], rows)


def table_foundation(r: dict) -> str:
    rows = []
    for m, (a, low, high) in r["foundation"]["auc"].items():
        c = r["foundation"]["costs"][m]
        rows.append(
            [NAMES[m], f"{a:.3f} ({low:.3f} to {high:.3f})", f"{c['reads or trains']:.1f}", f"{c['per 1,000']:.2f}"]
        )
    return grid(["Model", "AUC (95% interval)", "Training, seconds", "Seconds per 1,000 loans"], rows)


def table_quarters(r: dict) -> str:
    rows = []
    for q in r["test"]["quarters"]:
        most = max(q["psi of inputs"], key=q["psi of inputs"].get)
        rows.append(
            [q["quarter"], f"{q['loans']:,}", pct(q["bad"] / q["loans"], 2)]
            + [f"{q[m]['auc']:.3f}" for m in ("card", "boosting")]
            + [f"{q[m]['expected to seen']:.2f}" for m in ("card", "boosting", "card, every year")]
            + [f"{q['psi of the score']['card']:.2f}", f"{most.replace('_', ' ')} {q['psi of inputs'][most]:.2f}"]
        )
    head = ["Quarter", "Loans", "Bad", "Card AUC", "Trees AUC", "Card exp./seen", "Trees exp./seen"]
    head += ["Card, yearly, exp./seen", "Shift of the score", "Input that moved most"]
    return grid(head, rows)


def table_card(r: dict) -> str:
    rows, last = [["Start", "", str(r["test"]["card"]["start"])]], None
    number = lambda n, v: f"{v:,.0f}" if n in ("amount", "jobs") else f"{v:.2f}"  # noqa: E731
    for c in r["test"]["card"]["rows"]:
        n = c["input"]
        if "words" in c:
            group = ", ".join(c["words"])
        elif c["above"] is None:
            group = "all" if c["up_to"] is None else f"up to {number(n, c['up_to'])}"
        elif c["up_to"] is None:
            group = f"above {number(n, c['above'])}"
        else:
            group = f"{number(n, c['above'])} to {number(n, c['up_to'])}"
        rows.append([INPUT[n] if n != last else "", group, f"{c['points']:+d}"])
        last = n
    line = lambda cells: "| " + " | ".join(cells) + " |"  # noqa: E731
    return "\n".join([line(["Input", "Group", "Points"]), "| :-- | :-- | --: |", *map(line, rows)])


def table_audit_short(r: dict) -> str:
    """The four columns that changed most for the loans that went bad."""
    lines = table_audit(r).splitlines()
    return "\n".join(lines[:6])


def table_audit(r: dict) -> str:
    g = r["audit"]["groups"]
    rows = []
    for c in g["still running"]:
        if c != "loans":
            rows.append([f"`{c}`"] + [pct(v[c], 2) for v in g.values()])
    rows.sort(key=lambda t: -float(t[-1].rstrip("%")))
    return grid(["Column changed between March and September", *(f"{n} ({v['loans']:,})" for n, v in g.items())], rows)


def table_leaks(r: dict) -> str:
    t, b = r["test"]["leaks"], r["test"]["models"]["boosting"]
    s = r["afterwards"]["labels shuffled"]
    luck = lambda m: f"{s[m]['mean']:.3f} ({s[m]['lowest']:.3f} to {s[m]['highest']:.3f})"  # noqa: E731
    rows = [
        ["Boosted trees as used", f"{b['auc'][0]:.3f}", "the reference"],
        ["The final term added", f"{t['the term']['auc']:.3f}", "looks like a better model and is not one"],
        ["The amount charged off added", f"{t['the amount charged off']['auc']:.3f}", "must look absurdly good"],
        ["Test loans mixed into training at random", f"{t['a random split']['auc']:.3f}", "what a careless split says"],
        ["Labels shuffled, card, 20 times", luck("card"), "0.5 on average"],
        ["Labels shuffled, trees, 20 times", luck("boosting"), "0.5 on average"],
    ]
    return grid(["Control", "AUC", "What to expect"], rows)


def table_reasons(r: dict) -> str:
    e = r["test"]["example"]
    pairs = list(zip(e["card"]["against"].items(), e["boosting"]["against"].items(), strict=False))
    rows = [
        [str(i + 1), f"{INPUT[a]}: {_said(e, a)} ({va:.0f} points)", f"{INPUT[b]}: {_said(e, b)} ({vb:+.2f} log odds)"]
        for i, ((a, va), (b, vb)) in enumerate(pairs)
    ]
    head = [
        "",
        f"Scorecard, chance {pct(e['card']['chance'])}",
        f"Boosted trees, chance {pct(e['boosting']['chance'])}",
    ]
    return grid(head, rows)


def _said(e: dict, name: str) -> str:
    v = e["application"][name]
    return v if isinstance(v, str) else f"{v:,.0f}" if name in ("amount", "jobs") else f"{v:g}"


def table_groups(r: dict) -> str:
    rows = [
        [g.replace("_", " "), f"{v['loans']:,}", pct(v["bad"], 2)]
        + [f"{v[m][k]:.{d}f}" for m in ("card", "boosting") for k, d in (("auc", 3), ("expected to seen", 2))]
        for g, v in r["test"]["groups"].items()
    ]
    head = ["Loans", "Number", "Bad", "Card AUC", "Card exp./seen", "Trees AUC", "Trees exp./seen"]
    return grid(head, rows)


def table_refused(r: dict) -> str:
    rows = []
    for m, v in r["refused"]["models"].items():
        rows.append(
            [NAMES["card"] + m[4:] if m.startswith("card") else NAMES["boosting"] + m[8:]]
            + [f"{v['auc, everyone']:.3f}", f"{v['auc, the refused']:.3f}"]
            + [f"{v['expected to seen, the approved']:.2f}", f"{v['expected to seen, the refused']:.2f}"]
        )
    head = ["Model", "AUC, everyone", "AUC, the refused", "Expected / seen, approved", "Expected / seen, refused"]
    return grid(head, rows)


def table_fairness_short(r: dict) -> str:
    rows = []
    for m, v in r["fairness"]["models"].items():
        g = v["groups"]
        rows.append([m[0].upper() + m[1:], f"{v['auc']:.3f}", *(pct(g[k]["approved"]) for k in g)])
    head = ["Share approved", "AUC", *(k for k in r["fairness"]["models"]["card"]["groups"])]
    return grid(head, rows)


def table_fairness(r: dict) -> str:
    rows = []
    for m, v in r["fairness"]["models"].items():
        for g, w in v["groups"].items():
            rows.append(
                [m[0].upper() + m[1:] if g == "women" else "", g, pct(w["bad"]), pct(w["approved"])]
                + [pct(w["refused although good"]), f"{w['auc']:.3f}", f"{w['expected to seen']:.2f}"]
            )
    head = ["Model", "Group", "Bad", "Approved", "Refused although good", "AUC", "Expected / seen"]
    return grid(head, rows)


def table_costs(r: dict) -> str:
    rows = [
        [NAMES[m], f"{c['loans']:,}", f"{c['training']:.1f}", f"{c['per 1,000'] * 1000:.1f}"]
        for m, c in r["test"]["costs"].items()
    ]
    return grid(["Model", "Loans read", "Training, seconds", "Milliseconds per 1,000 loans"], rows)


TABLES = {n[6:]: f for n, f in list(globals().items()) if n.startswith("table_")}


def render(template: str, r: dict) -> str:
    """{{table:main}} becomes a table; {{test|models|card|auc|0:.3f}} becomes a number; !m gives USD million."""

    def fill(m: re.Match) -> str:
        key = m[1].strip()
        if key.startswith("table:"):
            return TABLES[key[6:]](r)
        path, _, fmt = key.partition(":")
        v = r
        for part in path.split("|"):
            v = v[int(part)] if isinstance(v, list) else v[part]
        return million(v) if fmt == "million" else format(v, fmt)

    return re.sub(r"\{\{(.+?)\}\}", fill, template)


def build(check: bool = False) -> bool:
    """Write the pages, or with `check` only say whether they are what the result files say."""
    r, same = results(), True
    for template, page in PAGES.items():
        text = render(template.read_text(), r)
        if not check:
            page.write_text(text)
        elif not page.exists() or page.read_text() != text:
            print(f"{page.name} does not match the result files; run: uv run scorecard report")
            same = False
    return same
