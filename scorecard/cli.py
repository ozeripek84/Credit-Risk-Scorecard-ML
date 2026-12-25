"""Command line of the project."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="scorecard", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch the loans (440 MB, no account) and keep them without names")
    sub.add_parser("audit", help="which columns change after a loan went bad?")
    sub.add_parser("tune", help="choose the settings on the loans of 2015 and freeze them")
    sub.add_parser("doubtful", help="how good are the models without the two doubtful columns? (loans of 2015)")
    sub.add_parser("test", help="the 19 quarters of the test; runs once")
    sub.add_parser("afterwards", help="two questions that came up after the test was read")
    sub.add_parser("foundation", help="the ready-made table model on a part of the test; runs once")
    sub.add_parser("refused", help="simulation: what if the refused loans are never seen?")
    sub.add_parser("fairness", help="do age and sex leak into a model? (another data set)")
    sub.add_parser("web", help="write web/model.json: the card and small trees, for the browser and the service")
    sub.add_parser("serve", help="start the web service on port 8000")
    q = sub.add_parser("quality", help="ends with exit code 1 when the card got worse")
    q.add_argument("--floor", type=float, required=True)
    r = sub.add_parser("report", help="write README.md and the papers from the result files")
    r.add_argument("--check", action="store_true", help="write nothing; exit code 1 when a page differs")
    a = p.parse_args(argv)

    if a.command == "serve":
        import uvicorn

        return uvicorn.run("scorecard.service:app", port=8000)

    from . import audit, config, data, fairness, measure, quality, refused, report, tune, webmodel

    config.RESULTS.mkdir(exist_ok=True)

    if a.command == "download":
        d = data.download()
        print(f"{len(d):,} loans, {d['bad'].notna().sum():,} with a known outcome, {d['bad'].mean():.2%} of them bad")
    elif a.command == "audit":
        print(json.dumps(audit.run(), indent=1))
    elif a.command == "tune":
        print(tune.tune(data.load()))
    elif a.command == "doubtful":
        print(json.dumps(tune.doubtful(data.load()), indent=1))
    elif a.command == "fairness":
        print(json.dumps(fairness.run(), indent=1))
    elif a.command == "web":
        got = webmodel.write(data.load(), tune.settings())
        (config.RESULTS / "web.json").write_text(json.dumps(got, indent=1) + "\n")
        print(json.dumps(got, indent=1))
    elif a.command == "quality":
        if not quality.check(data.load(), a.floor):
            raise SystemExit("below the floor")
    elif a.command == "report":
        if not report.build(check=a.check):
            raise SystemExit(1)
    elif a.command in ("test", "afterwards", "foundation", "refused"):
        run = {
            "test": measure.run,
            "afterwards": measure.afterwards,
            "foundation": measure.foundation,
            "refused": refused.run,
        }[a.command]
        print(json.dumps(run(data.load()), indent=1)[:4000])


if __name__ == "__main__":
    main()
