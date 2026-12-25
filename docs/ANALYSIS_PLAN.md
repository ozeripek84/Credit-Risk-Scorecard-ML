# Analysis plan

Written and committed before any model was trained. The git history shows the order.

## Question

How much does a complex model win over a scorecard that a person can read, does the win last, and can the papers that a
regulator asks for be made from this model?

## Data and label

Loans to small businesses under the 7(a) programme of the US Small Business Administration, as recorded on 30 September
2026. A loan is **bad** if it was charged off within 36 months after approval. A loan that is younger than 36 months on
that day has **no label**; it is not counted as good. Loans that were cancelled or never paid out are left out.

Before anything is trained, `scorecard audit` compares the same loans in two snapshots (31 March and 30 September 2026). A
column that changes when a loan is charged off was not known at approval and may not be used. The term of the loan is
the suspect: in a small sample, 10% of the charged-off loans and 87% of the repaid ones ran for whole years.

## Periods

| Period | Approved | Use |
| :-- | :-- | :-- |
| Training | from 2009-10-01 | ends 36 months before the day on which the model is used |
| Validation | 2015-01-01 to 2015-12-31 | every setting; trained on loans approved up to 2011-12-31 |
| Test | 2019-01-01 to 2023-09-30 | run once, after the settings are frozen |

The outcome of the last validation loan was known on 31 December 2018, one day before the test begins. So nothing in the
test uses what a bank could not have known. In the test every model runs in two ways: trained once on 1 January 2019 and
never again, and trained again every January on what is known by then.

## Models

1. One rule: the single input that separates best in training, in groups.
2. The scorecard: groups, logistic regression, whole points. The printed card is the model, rounding included.
3. Gradient boosting, free and with fixed directions (a higher rate never lowers the risk, more jobs never raise it).
4. TabICLv2, a ready-made model for tables, which reads 10,000 past loans; next to it, boosting on the same rows.

## Measures

1. The main measure is the AUC within each quarter, averaged over the 19 quarters. The second is the ratio of
   bad loans expected to bad loans seen; then log loss.
2. Money: in each quarter the safest 80% are approved. What counts is the amount charged off among them.
3. Seven comparisons get an interval: loans are drawn again 1,000 times within each quarter. Boosting against the
   card, frozen and retrained; boosting free against fixed directions; TabICLv2 against boosting on the same rows and on all rows;
   the card and boosting retrained against frozen. An interval that includes zero is reported as "not shown".
4. Drift: the population stability index (PSI) of the score and of each input, against the training loans. The question
   is whether it rises before the results get worse. The results are known three years later.

## Side studies

- **Loans that were refused** are not in the data. A made-up old rule refuses 30% of the past; a model learns only from the
  rest and is judged on everyone. This is a simulation, not a solution.
- **Reasons**: the three inputs that speak most against an application, from the card and from boosting. How often do they
  agree?
- **Fairness**: a second data set (credit cards in Taiwan, UCI, 30,000 people), because the loans say nothing about age or
  sex. The two sets are never mixed.

## Controls

Labels shuffled: AUC near 0.5. The term added: the AUC must jump, and the check of inputs must stop it. Amount charged
off added: near 1. A random split instead of time: how much it flatters. The protected attribute given to the model:
the measure of fairness must react.

## Expectations, so that surprises are visible

- Boosting wins over the card, by less than 0.03 AUC.
- The win shrinks over the years; the frozen boosting model ages faster than the card.
- The relief payments of 2020 and 2021 make every model expect too many bad loans, and the rise of interest rates makes it
  expect too few afterwards. The PSI does not see this, because the applications do not change.
- The two models name the same first reason in fewer than half of the cases.
