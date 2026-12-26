# Model card

**What.** A scorecard for loans to small businesses, with boosted trees next to it for comparison. Answer: the chance of a charge-off within 36 months, as points and as a probability.

**For.** Showing how a readable model is built, tested over time and documented. **Not for** real credit decisions, prices, capital rules, private persons or other countries. Not financial advice.

**Data.** Loans under the 7(a) programme of the US Small Business Administration, public domain. Trained on 279,242 loans approved from October 2009 to December 2015; tested on 207,794 loans approved from January 2019 to September 2023. Names and addresses are never stored.

**How good, in the test.**

| Model | AUC (95% interval) | Expected / seen | Bad among approved | Charged off, USD million |
| :-- | --: | --: | --: | --: |
| One rule: the amount | 0.720 (0.711 to 0.728) | 0.77 | 1.16% | 373 |
| Scorecard | 0.767 (0.758 to 0.775) | 0.78 | 0.98% | 328 |
| Boosted trees | 0.786 (0.777 to 0.794) | 0.75 | 0.95% | 306 |
| Boosted trees, fixed directions | 0.789 (0.781 to 0.798) | 0.80 | 0.93% | 300 |
| Boosted trees on 10,000 loans | 0.776 (0.767 to 0.784) | 0.75 | 0.98% | 317 |
| Scorecard, trained again every January | 0.780 (0.772 to 0.788) | 0.90 | 0.95% | 312 |
| Boosted trees, trained again every January | 0.796 (0.787 to 0.804) | 0.87 | 0.92% | 289 |

**Over time.** The order holds, the level does not: 2.3 bad loans expected for every one seen in the third quarter of 2020, 0.46 three years later. [Every quarter](RESULTS.md#quarter-by-quarter).

**Groups.** The card orders community loans and education worst, and real estate and preferred lenders best.

| Loans | Number | Bad | Card AUC | Card exp./seen | Trees AUC | Trees exp./seen |
| :-- | --: | --: | --: | --: | --: | --: |
| business age: existing | 108,283 | 1.61% | 0.760 | 0.69 | 0.766 | 0.64 |
| business age: startup | 35,092 | 1.63% | 0.742 | 0.59 | 0.774 | 0.98 |
| business age: new | 30,090 | 2.63% | 0.783 | 0.89 | 0.785 | 0.68 |
| business age: new owner | 24,268 | 0.45% | 0.710 | 0.88 | 0.715 | 1.21 |
| business age: unknown | 10,061 | 1.75% | 0.726 | 1.77 | 0.742 | 1.11 |
| owner: corporation | 193,444 | 1.62% | 0.776 | 0.76 | 0.782 | 0.74 |
| owner: individual | 11,828 | 1.93% | 0.713 | 0.95 | 0.724 | 0.81 |
| programme: preferred lender | 102,327 | 1.11% | 0.814 | 0.48 | 0.817 | 0.75 |
| programme: express | 85,460 | 2.37% | 0.727 | 0.96 | 0.720 | 0.74 |
| programme: general | 14,828 | 0.71% | 0.728 | 0.61 | 0.725 | 1.02 |
| programme: community | 2,827 | 4.35% | 0.604 | 0.55 | 0.580 | 0.61 |
| sector: food and hotels | 27,016 | 1.30% | 0.782 | 0.75 | 0.784 | 1.01 |
| sector: retail | 26,983 | 1.66% | 0.799 | 0.88 | 0.794 | 0.74 |
| sector: construction | 24,786 | 2.00% | 0.683 | 0.82 | 0.715 | 0.72 |
| sector: personal services | 18,864 | 1.63% | 0.796 | 0.77 | 0.802 | 0.71 |
| sector: health | 18,803 | 0.88% | 0.790 | 0.67 | 0.804 | 0.74 |
| sector: professional services | 18,083 | 1.82% | 0.759 | 0.80 | 0.764 | 0.65 |
| sector: manufacturing | 13,918 | 0.85% | 0.791 | 0.91 | 0.808 | 1.00 |
| sector: transport | 13,906 | 3.19% | 0.745 | 0.70 | 0.738 | 0.66 |
| sector: support services | 11,367 | 1.64% | 0.741 | 0.92 | 0.771 | 0.94 |
| sector: wholesale | 9,183 | 2.15% | 0.776 | 0.64 | 0.785 | 0.61 |
| sector: leisure | 6,797 | 1.62% | 0.707 | 0.72 | 0.733 | 0.74 |
| sector: real estate | 5,518 | 1.56% | 0.811 | 0.40 | 0.827 | 0.50 |
| sector: finance | 4,278 | 1.22% | 0.771 | 0.64 | 0.779 | 0.60 |
| sector: education | 2,976 | 1.88% | 0.679 | 0.88 | 0.697 | 0.73 |
| amount: to 350,000 | 85,886 | 1.81% | 0.689 | 0.59 | 0.704 | 0.74 |
| amount: above 350,000 | 72,067 | 0.25% | 0.679 | 1.03 | 0.707 | 1.30 |
| amount: to 50,000 | 49,841 | 3.34% | 0.671 | 0.93 | 0.675 | 0.70 |

*Loans of the test in groups, card trained once. AUC over all quarters together.*

**Known weaknesses.**

- It only knows loans that were given.
- The level of the chance is wrong when the economy changes; the order holds better.
- The card refuses nothing for good reasons it cannot see: no income, no cash flow, no credit history is in the data.
- Age and sex are not in the data, so unequal treatment cannot be measured here.
- Bad means charged off. A loan that was late and recovered counts as good.

**In the browser.** `web/model.json`, 41 kB: the card unchanged (AUC 0.774) and a smaller set of trees (AUC 0.793), on 60,000 test loans drawn at random.
