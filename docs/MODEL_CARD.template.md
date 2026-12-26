# Model card

**What.** A scorecard for loans to small businesses, with boosted trees next to it for comparison. Answer: the chance of a charge-off within 36 months, as points and as a probability.

**For.** Showing how a readable model is built, tested over time and documented. **Not for** real credit decisions, prices, capital rules, private persons or other countries. Not financial advice.

**Data.** Loans under the 7(a) programme of the US Small Business Administration, public domain. Trained on {{test|training|loans:,}} loans approved from October 2009 to December 2015; tested on {{test|test|loans:,}} loans approved from January 2019 to September 2023. Names and addresses are never stored.

**How good, in the test.**

{{table:main}}

**Over time.** The order holds, the level does not: {{quarter|2020Q3|card|expected to seen:.1f}} bad loans expected for every one seen in the third quarter of 2020, {{quarter|2023Q3|card|expected to seen:.2f}} three years later. [Every quarter](RESULTS.md#quarter-by-quarter).

**Groups.** The card orders community loans and education worst, and real estate and preferred lenders best.

{{table:groups}}

*Loans of the test in groups, card trained once. AUC over all quarters together.*

**Known weaknesses.**

- It only knows loans that were given.
- The level of the chance is wrong when the economy changes; the order holds better.
- The card refuses nothing for good reasons it cannot see: no income, no cash flow, no credit history is in the data.
- Age and sex are not in the data, so unequal treatment cannot be measured here.
- Bad means charged off. A loan that was late and recovered counts as good.

**In the browser.** `web/model.json`, {{web|file kB:.0f}} kB: the card unchanged (AUC {{web|auc, card:.3f}}) and a smaller set of trees (AUC {{web|auc, trees:.3f}}), on {{web|loans:,}} test loans drawn at random.
