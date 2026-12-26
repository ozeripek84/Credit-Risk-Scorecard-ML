# Technical file, along the headings of Annex IV

**An exercise, not a certificate.** The EU AI Act counts systems that judge the creditworthiness of *natural persons* as high-risk (Annex III, point 5(b)). This scorecard judges loans to businesses, so it is not clearly within that point; for a sole owner the line is thin. The file shows what the nine headings of [Annex IV](https://eur-lex.europa.eu/eli/reg/2024/1689) ask of a model like this one, and where this project has nothing to offer. It does not say that anything here complies with the Act.

**Dates.** The rules for high-risk systems of Annex III were to apply from 2 August 2026. [Regulation (EU) 2026/1744](https://eur-lex.europa.eu/eli/reg/2026/1744) moved that to **2 December 2027**. It also lets small companies fill in a simplified form, which the Commission has yet to provide.

| Annex IV | Heading | Here |
| :-- | :-- | :-- |
| 1 | General description | written below |
| 2 | Elements and development | written below, with the code |
| 3 | Monitoring, functioning, control | written below |
| 4 | Why these measures | written below |
| 5 | Risk management (Article 9) | a list of risks; no process, because nobody runs one |
| 6 | Changes through the lifecycle | the git history |
| 7 | Harmonised standards | none applied |
| 8 | EU declaration of conformity | none; there is no provider and no product |
| 9 | Monitoring after release (Article 72) | a plan, tried out on five years of past loans |

## 1. General description

**Purpose.** To estimate the chance that a loan to a small business in the United States is charged off within 36 months after approval, and to say which inputs speak against it. **Not for**: real credit decisions, prices, capital rules, private persons, or loans outside this programme.

**Forms.** A command line, a small web service (`POST /score`) and a file that runs in a browser. The service and the browser read `web/model.json`. **Hardware**: any computer; the file has 41 kB. **Interface**: thirteen inputs; the answer is the score, the chance, the points of every input, up to three reasons and warnings for values that were not seen in training.

## 2. Elements and development

**Design.** Every input is cut into groups by a small tree, every group gets whole points from a logistic regression, and the points are added. 600 points mean 50 good loans for one bad one; 20 points more double that. Whole points may cost a little accuracy (not measured); in return a person can check the answer with a pencil. The whole card is in [RESULTS.md](RESULTS.md#the-card).

**Data.** The 7(a) loan file of the US Small Business Administration, recorded on 30 September 2026, public domain. Training: 279,242 loans whose outcome was known on 1 January 2019, 1.59% of them bad. Test: 207,794 loans approved from January 2019 to September 2023, 1.63% bad.

**Labels.** Bad means charged off within 36 months. Loans younger than that have no label. Cancelled loans are left out. **Cleaning.** Names and addresses are dropped while the file is read. An input that changes after a loan has gone bad is refused by the code; how that was found is in the [README](../README.md).

**Validation and testing.** The plan was committed before any training ([ANALYSIS_PLAN.md](ANALYSIS_PLAN.md)). The settings were chosen on the loans of 2015 and frozen; the test was run once. **Discriminatory impact**: the loans say nothing about age or sex. The check runs on another data set, so it shows a method, not a finding about this card.

**Human oversight.** See 3. **Cybersecurity**: the service refuses unknown fields and impossible values and keeps nothing. It has no login and no limit on requests; it must not face the internet as it is.

## 3. Monitoring, functioning and control

**How good.**

| Model | AUC (95% interval) | Expected / seen | Bad among approved | Charged off, USD million |
| :-- | --: | --: | --: | --: |
| One rule: the amount | 0.720 (0.711 to 0.728) | 0.77 | 1.16% | 373 |
| Scorecard | 0.767 (0.758 to 0.775) | 0.78 | 0.98% | 328 |
| Boosted trees | 0.786 (0.777 to 0.794) | 0.75 | 0.95% | 306 |
| Boosted trees, fixed directions | 0.789 (0.781 to 0.798) | 0.80 | 0.93% | 300 |
| Boosted trees on 10,000 loans | 0.776 (0.767 to 0.784) | 0.75 | 0.98% | 317 |
| Scorecard, trained again every January | 0.780 (0.772 to 0.788) | 0.90 | 0.95% | 312 |
| Boosted trees, trained again every January | 0.796 (0.787 to 0.804) | 0.87 | 0.92% | 289 |

**What it cannot do.** It has only seen loans that were given; what it says about people who used to be refused is a guess ([simulation](RESULTS.md#loans-that-were-refused)). It does not know the general economy: in the last quarter of the test it expected fewer than half of the bad loans that came (0.46 for every one seen).

**The person.** The score is an opinion. A person decides, sees the three reasons, can overrule, and has to write down why. A warning about values never seen means: do not use the score. A share of overruled cases that rises is a sign that the card is out of date.

**Data that goes in.** Limits of every input are stored with the model and checked on every request.

## 4. Why these measures

The order of the loans (AUC) decides who is refused, so it is measured within each quarter; across quarters it would reward a model for knowing which year was bad. The ratio of expected to seen bad loans tells whether the level is right, and a price or a reserve needs the level. The money charged off among the approved 80% puts both into dollars. The AUC alone would have hidden the largest problem of the test, a wrong level.

## 5. Risks

| Risk | What is done | What is left |
| :-- | :-- | :-- |
| An input knows the outcome | two snapshots compared, input refused, test in CI | columns that never changed between the snapshots |
| The level is wrong after a shock | monitoring below | the truth comes three years late |
| Refused applicants are misjudged | simulation, no claim | needs loans let in on purpose |
| An input stands in for age or sex | method shown on other data | not testable on these loans |
| A person trusts the score blindly | reasons, warnings, a written reason to overrule | needs training of staff |

## 6. Changes

Every version is a commit. The settings in `results/settings.json` are frozen; a new choice needs a new test period, because this one has been looked at.

## 9. Monitoring after release

Each quarter: the shift of the score and of every input (PSI) against the training loans; the share of loans refused; the share overruled. Each January: train again on what is known by then, compare with the card in use, change only if the interval of the difference excludes zero. As soon as outcomes arrive: expected against seen.

How that plan would have done in the test: badly for the level, well for the order. The shift of the score passed the usual limit of 0.1 in 6 of 19 quarters, and not in one of the last eight, in which the level went from right to half of the truth. The yearly training helped the order and not the level. So the plan needs one thing more that this data cannot give: the share of loans that are 30 or 60 days late, which is known after months and not after three years.
