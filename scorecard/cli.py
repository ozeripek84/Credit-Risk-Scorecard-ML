"""Command line of the project."""

from __future__ import annotations

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="scorecard", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch the loans (440 MB, no account) and keep them without names")
    sub.add_parser("audit", help="which columns change after a loan went bad?")
    a = p.parse_args(argv)

    from . import audit, data

    if a.command == "download":
        d = data.download()
        print(f"{len(d):,} loans, {d['bad'].notna().sum():,} with a known outcome, {d['bad'].mean():.2%} of them bad")
    elif a.command == "audit":
        print(json.dumps(audit.run(), indent=1))


if __name__ == "__main__":
    main()
