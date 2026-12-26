# Credit-Risk-Scorecard-ML

An independent portfolio project with public data. It is not a system or the data of any employer, and it is not financial advice.

## Purpose

**The problem.** A bank wants to know, before it pays, how likely a loan to a small business is to be lost. **The data** is every 7(a) loan that the US Small Business Administration guaranteed since October 2009, public and free. **The method** is a comparison under the bank's real conditions: a readable scorecard against boosted trees, trained only on what was known on the day, tested once on later loans. **What it is for:** to show a credit model from the raw data to the papers, with the mistakes that make such models look better than they are.

## In short

Banks still judge many loans with a scorecard: a page of points that a person can add up. Boosted trees promise better answers and are hard to explain. On 279,242 loans to small businesses and a test of 207,794 later ones: how much do the trees win, does the win last, and can the papers be written that the EU AI Act asks of high-risk systems?

These are loans to **businesses**. The Act's point on creditworthiness speaks of natural persons, so the [technical file](docs/TECHNICAL_FILE.md) is an exercise along its headings, not a claim to comply.

**[Walkthrough notebook](walkthrough.ipynb)**: the project as a lesson, step by step: exploring the data, scaling, the imbalanced target, the models from KNN to LightGBM, and the metrics. Run from top to bottom on GitHub Actions. To open it yourself: `uv run --with jupyterlab jupyter lab walkthrough.ipynb`.

**The trees win on average and lose in the end.** Trained once, they reach an AUC of 0.786, the card 0.767. With the safest 80% approved, that is 21 of 328 million dollars less charged off in under five years. But the win was largest in 2020, and in 2023 the card was the better one.

**Neither model knows the level.** In the last quarter 3.0% of the loans went bad, and both had expected fewer than half of them. The usual alarm for drifting inputs was silent. It had been loudest two years before, when the level was right.

## The column that knew the answer

The agency's dictionary calls `TermInMonths` the "length of loan term", and a term is agreed before any money is paid. Yet 87% of the repaid loans run for whole years, and only 15% of the charged-off ones. So I compared the same 789,227 loans in two snapshots, half a year apart.

| Column changed between March and September | still running (222,051) | paid back in between (15,167) | charged off in between (2,828) |
| :-- | --: | --: | --: |
| `TermInMonths` | 1.56% | 1.54% | 19.13% |
| `BusinessType` | 0.02% | 0.03% | 0.57% |
| `BusinessAge` | 0.03% | 0.00% | 0.57% |
| `ProcessingMethod` | 0.32% | 0.67% | 0.50% |

Of the loans charged off in between, 19% had a new term, nearly always a shorter one. And it had begun earlier: in March, while they still counted as running, only 65% of them had whole years, against 87% of the others. Someone writes the term again when a loan goes wrong.

A model that reads it predicts the past. With the term the trees reach an AUC of **0.954** instead of 0.786, and the money charged off falls on paper from 306 to 51 million. No bank would see any of it. The code refuses the column, and a test keeps it so. The other columns changed for fewer than 1% of the loans. I read those changes: new names for the same programme, an "unanswered" that became empty, a corrected legal form. They stay.

## Results

19 quarters, January 2019 to September 2023, run once after the settings were frozen ([plan](docs/ANALYSIS_PLAN.md), [settings](results/settings.json)). Bad means charged off within 36 months; the models learned only from loans whose outcome was known on the day of training. AUC: how often a bad loan gets a higher risk than a good one of the same quarter; 0.5 is chance. The last two columns approve the safest 80% of each quarter.

| Model | AUC (95% interval) | Expected / seen | Bad among approved | Charged off, USD million |
| :-- | --: | --: | --: | --: |
| One rule: the amount | 0.720 (0.711 to 0.728) | 0.77 | 1.16% | 373 |
| Scorecard | 0.767 (0.758 to 0.775) | 0.78 | 0.98% | 328 |
| Boosted trees | 0.786 (0.777 to 0.794) | 0.75 | 0.95% | 306 |
| Boosted trees, fixed directions | 0.789 (0.781 to 0.798) | 0.80 | 0.93% | 300 |
| Boosted trees on 10,000 loans | 0.776 (0.767 to 0.784) | 0.75 | 0.98% | 317 |
| Scorecard, trained again every January | 0.780 (0.772 to 0.788) | 0.90 | 0.95% | 312 |
| Boosted trees, trained again every January | 0.796 (0.787 to 0.804) | 0.87 | 0.92% | 289 |

| Comparison | AUC, difference | Verdict | Charged off, USD million |
| :-- | --: | --: | --: |
| Trees against the card | +0.0187 (+0.0138 to +0.0232) | better | -21 (-27 to -16) |
| The same, both trained again every January | +0.0156 (+0.0111 to +0.0200) | better | -22 (-28 to -17) |
| Free trees against trees with fixed directions | -0.0039 (-0.0053 to -0.0026) | worse | +7 (+4 to +10) |
| Card: trained again every January against once | +0.0130 (+0.0107 to +0.0156) | better | -16 (-20 to -12) |
| Trees: trained again every January against once | +0.0100 (+0.0078 to +0.0126) | better | -17 (-22 to -13) |
| TabICLv2 against trees on the same 10,000 loans | +0.0010 (-0.0029 to +0.0049) | not shown | not measured |
| TabICLv2 against trees on all loans | -0.0084 (-0.0123 to -0.0046) | worse | not measured |

*Intervals: loans drawn again 1,000 times within each quarter. "Not shown" means that the interval includes zero.*

Rules made the trees better, not worse. With fixed directions (a higher rate never lowers the risk, more jobs never raise it) they gain 0.004 over the free ones, and the answer is easier to defend. Training again every January brings the card 0.013 and the trees 0.010.

### Over time

![AUC and level by quarter](docs/quarters.png)

| Win of the trees over the card, AUC | Trained once | Trained once, fixed directions | Every year |
| :-- | --: | --: | --: |
| 2019 | +0.028 (+0.018 to +0.038) | +0.033 (+0.023 to +0.043) | +0.028 (+0.018 to +0.038) |
| 2020 | +0.043 (+0.028 to +0.057) | +0.047 (+0.033 to +0.061) | +0.032 (+0.018 to +0.046) |
| 2021 | +0.018 (+0.008 to +0.028) | +0.021 (+0.011 to +0.031) | +0.009 (+0.000 to +0.019) |
| 2022 | +0.013 (+0.007 to +0.021) | +0.017 (+0.010 to +0.024) | +0.013 (+0.006 to +0.019) |
| 2023, to September | -0.018 (-0.024 to -0.012) | -0.014 (-0.019 to -0.008) | -0.009 (-0.015 to -0.004) |

*Asked after the test was read, so it explains and decides nothing.*

I do not know why the trees fall behind in 2023. Training again every year and fixed directions both make it milder, and neither turns it.

The order of the loans holds through a pandemic and a steep rise of interest rates. The level does not. In 2020 the agency itself paid instalments of these loans, and few went bad: 2.3 were expected for every one seen. In 2023 rates were high, and it was 0.46. Training again each year does not cure it (0.57), because the truth about a loan comes three years late.

The shift of the score (PSI) gave no warning. It passed 0.1 in 6 of 19 quarters. The loudest was 2021 Q3 (0.43), when a law had raised the state's guarantee and the level was right (1.04). In 2023 Q3 it read 0.05. PSI sees new applicants, not a new economy.

### Why was this one refused?

An invented application: 150,000 dollars for a new restaurant in Florida with two jobs, one point above the usual rate. Score 583.

|  | Scorecard, chance 3.5% | Boosted trees, chance 7.1% |
| :-- | --: | --: |
| 1 | State: FL (12 points) | Share guaranteed by the state: 0.85 (+0.48 log odds) |
| 2 | Amount, US dollars: 150,000 (10 points) | State: FL (+0.46 log odds) |
| 3 | Rate above the usual rate, points: 1 (10 points) | Amount, US dollars: 150,000 (+0.37 log odds) |

Of the 30,935 test loans that both models would refuse, the first reason is the same for 66%, and at least two of the three are the same for 97%. I had expected less than half. The chances differ more than the reasons, as the example shows. Both first look at the amount: small loans go bad more often.

### A ready-made table model

| Model | AUC (95% interval) | Training, seconds | Seconds per 1,000 loans |
| :-- | --: | --: | --: |
| Boosted trees | 0.786 (0.777 to 0.795) | 7.4 | 0.02 |
| Boosted trees on 10,000 loans | 0.777 (0.767 to 0.786) | 0.4 | 0.01 |
| TabICLv2, reads 10,000 loans | 0.778 (0.768 to 0.787) | 4.3 | 64.66 |

*All 3,392 bad loans of the test and 1,000 good ones per quarter, because the ready-made model is slow. So these values differ a little from the table above.*

TabICLv2 is not trained; it reads 10,000 past loans as examples and answers. With the same loans it is as good as the trees (+0.001, not shown to differ). The trees may read all 279,242, and then they are ahead by 0.008. They answer 1,000 loans in 0.02 seconds, TabICLv2 in 65.

### Loans that were refused

A bank sees how a loan ends only if it gives the loan. A simulation: a made-up old rule refuses the riskiest, the models learn from the rest, and then they are judged on everyone, which no bank can do. They expect only half of the bad loans among the refused (0.50), so they would let them in too cheaply. Letting 5% in on purpose repairs much of the card and not the trees, which follow the 174 bad loans that this brings too closely. All numbers are in the [full tables](docs/RESULTS.md#loans-that-were-refused). The plan said that the rule refuses 30%; whole points tie, so it was 45% of the past and 26% of the test.

### Age and sex

| Share approved | AUC | women | men | under 30 | 30 and older |
| :-- | --: | --: | --: | --: | --: |
| Card | 0.765 | 81.2% | 78.2% | 77.8% | 81.0% |
| Boosting | 0.782 | 81.5% | 77.6% | 77.7% | 81.1% |
| Boosting that sees sex and age | 0.782 | 82.1% | 76.8% | 79.0% | 80.5% |
| Boosting, made unfair on purpose | 0.771 | 77.4% | 84.0% | 77.4% | 81.2% |

The loans say nothing about age or sex, so this part uses other data: 30,000 credit card holders in Taiwan. Neither sex nor age, education or marriage goes into the first two models. The other columns still give them away a little: from them one can guess who is a woman with an AUC of 0.60 and who is under 30 with 0.66. Women are approved more often and default less often. Showing the trees sex and age wins nothing in AUC and widens the gap between women and men from 3.9% to 5.2% of approvals. The last model is unfair on purpose; the measure sees it.

### Controls

| Control | AUC | What to expect |
| :-- | --: | --: |
| Boosted trees as used | 0.786 | the reference |
| The final term added | 0.954 | looks like a better model and is not one |
| The amount charged off added | 0.989 | must look absurdly good |
| Test loans mixed into training at random | 0.813 | what a careless split says |
| Labels shuffled, card, 20 times | 0.508 (0.452 to 0.559) | 0.5 on average |
| Labels shuffled, trees, 20 times | 0.510 (0.441 to 0.578) | 0.5 on average |

With one shuffle the card had 0.459, which looked odd, so I shuffled 20 times. Amount orders these loans so strongly that a card made of noise is often far from 0.5, on either side.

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
- **An alarm that always rings.** The age of the business is recorded in other words since 2018, so its shift is between 1.0 and 1.8 in every quarter, ten times the usual limit, from the first day of the test.
- **Points that say zero.** The card gives no points for the number of jobs and nearly none for the legal form. I left the lines in; an applicant may ask.
- **Tuned alike.** 18 settings of the card and 40 of the trees on the loans of 2015. There the card was ahead, 0.7140 to 0.7134; the test said otherwise.

## Limits

- Only loans that were given are in the data, and only what the agency publishes: no income, no cash flow, no credit history. A bank knows more, so its models are better than these.
- Bad means charged off within three years. Later losses do not count.
- The number of jobs is what the lender wrote; the agency says that it does not check it.
- The audit compares two snapshots half a year apart. A column that was changed before March and never since would escape it.
- The table on age and sex comes from credit cards in Taiwan in 2005 and says nothing about these loans.

## Data and sources

Loans: [US Small Business Administration](https://data.sba.gov/data.json), data set "7(a) & 504 FOIA", snapshots of 31 March and 30 September 2026, public domain. The files name the borrowers; for a sole owner that is a person. This project drops names and addresses while reading, and nothing about a single loan is in this repository. Credit cards: [UCI data set 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), CC BY 4.0, Yeh and Lien. [TabICLv2](https://github.com/soda-inria/tabicl) is the ready-made model. Law: [Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689), Annexes III and IV, with the later dates of [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744). The code is MIT. Use and limits: [model card](docs/MODEL_CARD.md).
