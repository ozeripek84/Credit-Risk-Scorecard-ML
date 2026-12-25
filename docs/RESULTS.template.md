# All tables

Built from [results/](../results) by `scorecard report`. The words are in the [README](../README.md).

## The card

Start with the first number, add the points of every line that fits. 600 points mean 50 good loans for one bad one; 20 points more halve the risk. Trained on loans whose outcome was known on 1 January 2019.

{{table:card}}

## Quarter by quarter

Both models trained once, on 1 January 2019. "Expected / seen": bad loans expected for every one that came. The shift of the score (PSI) compares the applications with the training loans; it needs no outcome, so it is known at once. The outcome is known 36 months later.

{{table:quarters}}

## Parts of the test

Parts with at least 50 bad loans; the AUC runs over all quarters together.

{{table:groups}}

## Which columns changed after a loan went bad

The same loans on 31 March and on 30 September 2026.

{{table:audit}}

## Loans that were refused

A simulation. A made-up old rule, a small card with four inputs from the first year of loans, refuses the riskiest 30%. The models learn from the rest and are judged on everyone, which no bank can do.

{{table:refused}}

## Age and sex

Credit card holders in Taiwan, another data set. The safest 80% are approved. "Refused although good": of the people who paid, the share that was refused.

{{table:fairness}}

## Costs

{{table:costs}}

{{table:foundation}}

*GitHub Actions, four processor cores, no graphics card.*
