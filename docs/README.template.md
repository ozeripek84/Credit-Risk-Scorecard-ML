# Credit-Risk-Scorecard-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not financial advice.

## Purpose

**The problem.** A bank wants to know, before it pays, how likely a loan to a small business is to be lost. **The data** is every 7(a) loan that the US Small Business Administration guaranteed since October 2009, public and free. **The method** is a comparison under the bank's real conditions: a readable scorecard against boosted trees, trained only on what was known on the day, tested once on later loans. **What it is for:** to show a credit model from the raw data to the papers, with the mistakes that make such models look better than they are.

## In short

Banks still judge many loans with a scorecard: a page of points that a person can add up. Boosted trees promise better answers and are hard to explain. On {{test|training|loans:,}} loans to small businesses and a test of {{test|test|loans:,}} later ones: how much do the trees win, does the win last, and can the papers be written that the EU AI Act asks of high-risk systems?

These are loans to **businesses**. The Act's point on creditworthiness speaks of natural persons, so the [technical file](docs/TECHNICAL_FILE.md) is an exercise along its headings, not a claim to comply.

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: exploring the data, scaling, the imbalanced target, the models from KNN to LightGBM, and the metrics. Run from top to bottom on GitHub Actions. To open it yourself: `uv run --with jupyterlab jupyter lab walkthrough.ipynb`.

**The trees win on average and lose in the end.** Trained once, they reach an AUC of {{test|models|boosting|auc|0:.3f}}, the card {{test|models|card|auc|0:.3f}}. With the safest 80% approved, that is {{found|saved:million}} of {{test|models|card|charged off among approved:million}} million dollars less charged off in under five years. But the win was largest in 2020, and in 2023 the card was the better one.

**Neither model knows the level.** In the last quarter {{quarter|2023Q3|share:.1%}} of the loans went bad, and both had expected fewer than half of them. The usual alarm for drifting inputs was silent. It had been loudest two years before, when the level was right.

## The column that knew the answer

The agency's dictionary calls `TermInMonths` the "length of loan term", and a term is agreed before any money is paid. Yet {{audit|term in whole years|PIF|whole years:.0%}} of the repaid loans run for whole years, and only {{audit|term in whole years|CHGOFF|whole years:.0%}} of the charged-off ones. So I compared the same {{audit|loans matched:,}} loans in two snapshots, half a year apart.

{{table:audit_short}}

Of the loans charged off in between, {{audit|groups|charged off in between|TermInMonths:.0%}} had a new term, nearly always a shorter one. And it had begun earlier: in March, while they still counted as running, only {{audit|whole years, March and September|charged off in between|0:.0%}} of them had whole years, against {{audit|whole years, March and September|still running|0:.0%}} of the others. Someone writes the term again when a loan goes wrong.

A model that reads it predicts the past. With the term the trees reach an AUC of **{{test|leaks|the term|auc:.3f}}** instead of {{test|models|boosting|auc|0:.3f}}, and the money charged off falls on paper from {{test|models|boosting|charged off among approved:million}} to {{test|leaks|the term|charged off among approved:million}} million. No bank would see any of it. The code refuses the column, and a test keeps it so. The other columns changed for fewer than 1% of the loans. I read those changes: new names for the same programme, an "unanswered" that became empty, a corrected legal form. They stay.

## Results

{{found|quarters}} quarters, January 2019 to September 2023, run once after the settings were frozen ([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Bad means charged off within 36 months; the models learned only from loans whose outcome was known on the day of training. AUC: how often a bad loan gets a higher risk than a good one of the same quarter; 0.5 is chance. The last two columns approve the safest 80% of each quarter.

{{table:main}}

{{table:comparisons}}

*Intervals: loans drawn again 1,000 times within each quarter. "Not shown" means that the interval includes zero.*

Rules made the trees better, not worse. With fixed directions (a higher rate never lowers the risk, more jobs never raise it) they gain {{found|directed gain:.3f}} over the free ones, and the answer is easier to defend. Training again every January brings the card {{test|comparisons|3|auc|0:.3f}} and the trees {{test|comparisons|4|auc|0:.3f}}.

### Over time

![AUC and level by quarter](docs/quarters.png)

{{table:years}}

*Asked after the test was read, so it explains and decides nothing.*

I do not know why the trees fall behind in 2023. Training again every year and fixed directions both make it milder, and neither turns it.

The order of the loans holds through a pandemic and a steep rise of interest rates. The level does not. In 2020 the agency itself paid instalments of these loans, and few went bad: {{quarter|2020Q3|card|expected to seen:.1f}} were expected for every one seen. In 2023 rates were high, and it was {{quarter|2023Q3|card|expected to seen:.2f}}. Training again each year does not cure it ({{quarter|2023Q3|card, every year|expected to seen:.2f}}), because the truth about a loan comes three years late.

The shift of the score (PSI) gave no warning. It passed 0.1 in {{found|psi alarms, card}} of {{found|quarters}} quarters. The loudest was 2021 Q3 ({{quarter|2021Q3|psi of the score|card:.2f}}), when a law had raised the state's guarantee and the level was right ({{quarter|2021Q3|card|expected to seen:.2f}}). In 2023 Q3 it read {{quarter|2023Q3|psi of the score|card:.2f}}. PSI sees new applicants, not a new economy.

### Why was this one refused?

An invented application: 150,000 dollars for a new restaurant in Florida with two jobs, one point above the usual rate. Score {{test|example|score:d}}.

{{table:reasons}}

Of the {{test|reasons|refused by both:,}} test loans that both models would refuse, the first reason is the same for {{test|reasons|same first reason:.0%}}, and at least two of the three are the same for {{test|reasons|at least two in common:.0%}}. I had expected less than half. The chances differ more than the reasons, as the example shows. Both first look at the amount: small loans go bad more often.

### A ready-made table model

{{table:foundation}}

*All {{foundation|bad:,}} bad loans of the test and 1,000 good ones per quarter, because the ready-made model is slow. So these values differ a little from the table above.*

TabICLv2 is not trained; it reads 10,000 past loans as examples and answers. With the same loans it is as good as the trees ({{foundation|comparisons|0|auc|0:+.3f}}, not shown to differ). The trees may read all {{test|training|loans:,}}, and then they are ahead by {{found|trees over foundation:.3f}}. They answer 1,000 loans in {{foundation|costs|boosting|per 1,000:.2f}} seconds, TabICLv2 in {{foundation|costs|TabICLv2|per 1,000:.0f}}.

### Loans that were refused

A bank sees how a loan ends only if it gives the loan. A simulation: a made-up old rule refuses the riskiest, the models learn from the rest, and then they are judged on everyone, which no bank can do. They expect only half of the bad loans among the refused ({{refused|models|card, learned only from the approved|expected to seen, the refused:.2f}}), so they would let them in too cheaply. Letting 5% in on purpose repairs much of the card and not the trees, which follow the {{refused|let in, bad}} bad loans that this brings too closely. All numbers are in the [full tables](docs/RESULTS.md#loans-that-were-refused). The plan said that the rule refuses 30%; whole points tie, so it was {{refused|refused in the past:.0%}} of the past and {{refused|refused in the test:.0%}} of the test.

### Age and sex

{{table:fairness_short}}

The loans say nothing about age or sex, so this part uses other data: 30,000 credit card holders in Taiwan. Neither sex nor age, education or marriage goes into the first two models. The other columns still give them away a little: from them one can guess who is a woman with an AUC of {{fairness|guessing from the other inputs, auc|women:.2f}} and who is under 30 with {{fairness|guessing from the other inputs, auc|under 30:.2f}}. Women are approved more often and default less often. Showing the trees sex and age wins nothing in AUC and widens the gap between women and men from {{found|women less men|boosting:.1%}} to {{found|women less men|boosting that sees sex and age:.1%}} of approvals. The last model is unfair on purpose; the measure sees it.

### Controls

{{table:leaks}}

With one shuffle the card had {{test|labels shuffled|card:.3f}}, which looked odd, so I shuffled 20 times. Amount orders these loans so strongly that a card made of noise is often far from 0.5, on either side.

## Try it

```bash
uv sync
uv run scorecard serve        # http://127.0.0.1:8000/docs; uses the model in web/
uv run scorecard download     # 440 MB from the agency, no account; names are dropped while reading
uv run scorecard audit        # which columns changed after a loan went bad?
```

The heavy runs are in `experiments.yml`. CI turns red when a number on this page is not the measured one; `quality.yml` trains the card again from the raw source and turns red when it got worse. [web/](web) runs in a browser, and a test holds JavaScript and Python to the same numbers. [Try it here](https://ozeripek84.github.io/live/credit-risk-scorecard/).

## Decisions, and what did not work

- **Two snapshots instead of trust in a dictionary.** That found the term. My first comparison said that five columns had changed for every loan. The older file writes 25000 and TRUE, the newer one 25000.0 and Y. That is a test now.
- **The rate as a distance.** The usual rate went from about 6% to over 10%. The models see how far a loan lies above the usual rate of the month before. It also hides the new level from the alarm.
- **An alarm that always rings.** The age of the business is recorded in other words since 2018, so its shift is between {{found|age shift|0:.1f}} and {{found|age shift|1:.1f}} in every quarter, ten times the usual limit, from the first day of the test.
- **Points that say zero.** The card gives no points for the number of jobs and nearly none for the legal form. I left the lines in; an applicant may ask.
- **Tuned alike.** 18 settings of the card and 40 of the trees on the loans of 2015. There the card was ahead, {{found|best on validation|card:.4f}} to {{found|best on validation|boosting:.4f}}; the test said otherwise.

## Limits

- Only loans that were given are in the data, and only what the agency publishes: no income, no cash flow, no credit history. A bank knows more, so its models are better than these.
- Bad means charged off within three years. Later losses do not count.
- The number of jobs is what the lender wrote; the agency says that it does not check it.
- The audit compares two snapshots half a year apart. A column that was changed before March and never since would escape it.
- The table on age and sex comes from credit cards in Taiwan in 2005 and says nothing about these loans.

## Data and sources

Loans: [US Small Business Administration](https://data.sba.gov/data.json), data set "7(a) & 504 FOIA", snapshots of 31 March and 30 September 2026, public domain. The files name the borrowers; for a sole owner that is a person. This project drops names and addresses while reading, and nothing about a single loan is in this repository. Credit cards: [UCI data set 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), CC BY 4.0, Yeh and Lien. [TabICLv2](https://github.com/soda-inria/tabicl) is the ready-made model. Law: [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689), Annexes III and IV, with the later dates of [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744). The code is MIT. Use and limits: [model card](docs/MODEL_CARD.md).
