# Credit-Risk-Scorecard-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not financial
advice.

Banks still judge many loans with a scorecard: a page of points that a person can add up. Boosted trees promise better
answers and are hard to explain. On {{test|training|loans:,}} loans to small businesses and a test of
{{test|test|loans:,}} later ones: how much do the trees win, does the win last, and can the papers be written that the EU AI Act
asks of high-risk systems?

These are loans to **businesses**. The Act's point on creditworthiness speaks of natural persons, so the
[technical file](docs/TECHNICAL_FILE.md) is an exercise along its headings, not a claim to comply.

TODO-HEADLINE

## The column that knew the answer

TODO-TERM

{{table:audit_short}}

## Results

{{found|quarters}} quarters, January 2019 to September 2023, run once after the settings were frozen
([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Bad means charged off within 36 months; the models learned only
from loans whose outcome was known on the day of training. AUC: how often a bad loan gets a higher risk than a good one of the same
quarter; 0.5 is chance. The last two columns approve the safest 80% of each quarter.

{{table:main}}

{{table:comparisons}}

*Intervals: loans drawn again 1,000 times within each quarter. "Not shown" means that the interval includes zero.*

TODO-WIN

### Over time

![AUC and level by quarter](docs/quarters.png)

TODO-TIME

### Why was this one refused?

An invented application: 150,000 dollars for a new restaurant in Florida with two jobs, one point above the usual rate. Score
{{test|example|score:d}}.

{{table:reasons}}

TODO-REASONS

### A ready-made table model

{{table:foundation}}

*All {{foundation|bad:,}} bad loans of the test and 1,000 good ones per quarter, because it is slow. So these values differ a
little from the table above.*

TODO-FOUNDATION

### Loans that were refused

{{table:refused}}

TODO-REFUSED

### Age and sex

{{table:fairness}}

TODO-FAIRNESS

### Controls

{{table:leaks}}

TODO-CONTROLS

## Try it

```bash
uv sync
uv run scorecard serve        # http://127.0.0.1:8000/docs; uses the model in web/
uv run scorecard download     # 440 MB from the agency, no account; names are dropped while reading
uv run scorecard audit        # which columns changed after a loan went bad?
```

The heavy runs are in `experiments.yml`. CI turns red when a number on this page is not the measured one; `quality.yml` trains the
card again from the raw source and turns red when it got worse. [web/](web) runs in a browser, and a test holds JavaScript and
Python to the same numbers. [Try it here](https://ozeripek84.github.io/live/credit-risk-scorecard/).

## Decisions, and what did not work

TODO-DECISIONS

## Limits

- Only loans that were given are in the data, and only what the agency publishes: no income, no cash flow, no credit history. A bank
  knows more, so its models are better than these.
- Bad means charged off within three years. Later losses do not count.
- The number of jobs is what the lender wrote; the agency says that it does not check it.
- The audit compares two snapshots half a year apart. A column that was changed before March and never since would escape it.
- The table on age and sex comes from credit cards in Taiwan in 2005 and says nothing about these loans.

## Data and sources

Loans: [US Small Business Administration](https://data.sba.gov/data.json), data set "7(a) & 504 FOIA", snapshots of 31 March and 30
September 2026, public domain. The files name the borrowers; for a sole owner that is a person. This project drops names and
addresses while reading, and nothing about a single loan is in this repository. Credit cards:
[UCI data set 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), CC BY 4.0, Yeh and Lien.
[TabICLv2](https://github.com/soda-inria/tabicl) is the ready-made model. Law:
[Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689), Annexes III and IV, with the later dates of
[Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744). The code is MIT. Use and limits:
[model card](docs/MODEL_CARD.md).
