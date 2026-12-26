# All tables

Built from [results/](../results) by `scorecard report`. The words are in the [README](../README.md).

## The card

Start with the first number, add the points of every line that fits. 600 points mean 50 good loans for one bad one; 20 points more halve the risk. Trained on loans whose outcome was known on 1 January 2019.

| Input | Group | Points |
| :-- | :-- | --: |
| Start |  | 606 |
| Amount, US dollars | up to 12,650 | -18 |
|  | 12,650 to 25,350 | -11 |
|  | 25,350 to 75,050 | -3 |
|  | 75,050 to 139,950 | +3 |
|  | 139,950 to 150,250 | -4 |
|  | 150,250 to 288,350 | +10 |
|  | 288,350 to 381,250 | +16 |
|  | above 381,250 | +31 |
| Share guaranteed by the state | up to 0.50 | -1 |
|  | 0.50 to 0.85 | +9 |
|  | 0.85 to 0.85 | -6 |
|  | above 0.85 | -1 |
| Rate above the usual rate, points | up to -0.76 | +15 |
|  | -0.76 to -0.04 | +10 |
|  | -0.04 to 0.05 | +4 |
|  | 0.05 to 1.00 | +0 |
|  | 1.00 to 1.74 | -7 |
|  | 1.74 to 3.25 | -12 |
|  | above 3.25 | -13 |
| People who work there | up to 8 | +0 |
|  | 8 to 10 | +0 |
|  | 10 to 16 | +0 |
|  | 16 to 26 | +0 |
|  | 26 to 44 | +0 |
|  | above 44 | +0 |
| Fixed rate | yes | +6 |
|  | no | -1 |
| Revolving credit line | no | +0 |
|  | yes | +0 |
| Collateral | yes | +3 |
|  | no | -5 |
| Franchise | yes | +0 |
|  | no | +0 |
| Legal form | corporation, partnership | +0 |
|  | individual | -1 |
| Age of the business | existing | +3 |
|  | startup | -3 |
|  | unknown | -5 |
|  | new | -7 |
| Programme | preferred lender | +10 |
|  | general | +9 |
|  | express, other | -2 |
|  | community | -7 |
| Sector | farming, health, real estate | +16 |
|  | finance, manufacturing, mining and energy | +7 |
|  | personal services | +0 |
|  | professional services | +0 |
|  | leisure, support services | -1 |
|  | construction, information | -2 |
|  | education, food and hotels, wholesale | -3 |
|  | other, retail, transport | -6 |
| State | AK, CT, DC, HI, MA, ME, MT, ND, NH, RI, VI, WV | +16 |
|  | ID, MI, NM, PA, WA, WI | +9 |
|  | MN, MP, NJ, NY, VT, WY | +5 |
|  | AR, CO, FM, GA, IA, IL, KY, LA, MD, OH, OR | +0 |
|  | AZ, IN, MO, NC, NE, TN, UT, VA | -2 |
|  | AL, CA, MS, PR, SD | -5 |
|  | OK, TX | -6 |
|  | DE, FL, GU, KS, NV, SC | -11 |

## Quarter by quarter

Both models trained once, on 1 January 2019. "Expected / seen": bad loans expected for every one that came. The shift of the score (PSI) compares the applications with the training loans; it needs no outcome, so it is known at once. The outcome is known 36 months later.

| Quarter | Loans | Bad | Card AUC | Trees AUC | Card exp./seen | Trees exp./seen | Card, yearly, exp./seen | Shift of the score | Input that moved most |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 2019Q1 | 10,084 | 1.48% | 0.725 | 0.743 | 0.99 | 0.90 | 0.99 | 0.03 | business age 1.56 |
| 2019Q2 | 12,239 | 1.62% | 0.720 | 0.731 | 0.90 | 0.82 | 0.90 | 0.02 | business age 1.59 |
| 2019Q3 | 11,806 | 1.48% | 0.727 | 0.777 | 0.97 | 0.86 | 0.97 | 0.05 | business age 1.74 |
| 2019Q4 | 10,392 | 1.05% | 0.794 | 0.827 | 1.32 | 1.17 | 1.32 | 0.06 | business age 1.80 |
| 2020Q1 | 8,765 | 1.15% | 0.738 | 0.783 | 1.25 | 1.11 | 1.34 | 0.03 | business age 1.62 |
| 2020Q2 | 6,935 | 0.69% | 0.806 | 0.853 | 1.59 | 1.47 | 1.70 | 0.17 | business age 0.96 |
| 2020Q3 | 10,372 | 0.40% | 0.781 | 0.820 | 2.28 | 2.53 | 2.50 | 0.30 | business age 1.66 |
| 2020Q4 | 7,613 | 0.79% | 0.797 | 0.838 | 1.49 | 1.50 | 1.62 | 0.15 | business age 1.44 |
| 2021Q1 | 8,549 | 0.67% | 0.815 | 0.848 | 1.40 | 1.53 | 1.77 | 0.33 | guaranteed 1.75 |
| 2021Q2 | 12,084 | 0.64% | 0.818 | 0.830 | 1.42 | 1.55 | 1.76 | 0.36 | guaranteed 2.16 |
| 2021Q3 | 16,928 | 0.80% | 0.774 | 0.790 | 1.04 | 1.14 | 1.33 | 0.43 | guaranteed 2.18 |
| 2021Q4 | 7,792 | 1.50% | 0.756 | 0.768 | 0.96 | 0.90 | 1.14 | 0.05 | business age 1.29 |
| 2022Q1 | 10,088 | 1.44% | 0.780 | 0.804 | 0.89 | 0.86 | 1.05 | 0.09 | business age 1.32 |
| 2022Q2 | 11,903 | 1.99% | 0.737 | 0.760 | 0.69 | 0.66 | 0.83 | 0.06 | business age 1.18 |
| 2022Q3 | 11,993 | 2.45% | 0.738 | 0.739 | 0.58 | 0.55 | 0.71 | 0.04 | business age 1.23 |
| 2022Q4 | 11,496 | 2.60% | 0.768 | 0.774 | 0.57 | 0.53 | 0.69 | 0.04 | business age 1.21 |
| 2023Q1 | 11,775 | 2.84% | 0.761 | 0.755 | 0.51 | 0.49 | 0.62 | 0.02 | business age 1.05 |
| 2023Q2 | 12,656 | 3.03% | 0.784 | 0.761 | 0.46 | 0.44 | 0.56 | 0.03 | business age 1.02 |
| 2023Q3 | 14,324 | 3.01% | 0.752 | 0.726 | 0.46 | 0.45 | 0.57 | 0.05 | business age 1.12 |

## Parts of the test

Parts with at least 50 bad loans; the AUC runs over all quarters together.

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

## Which columns changed after a loan went bad

The same loans on 31 March and on 30 September 2026.

| Column changed between March and September | still running (222,051) | paid back in between (15,167) | charged off in between (2,828) |
| :-- | --: | --: | --: |
| `TermInMonths` | 1.56% | 1.54% | 19.13% |
| `BusinessType` | 0.02% | 0.03% | 0.57% |
| `BusinessAge` | 0.03% | 0.00% | 0.57% |
| `ProcessingMethod` | 0.32% | 0.67% | 0.50% |
| `SBAGuaranteedApproval` | 0.03% | 0.02% | 0.28% |
| `RevolverStatus` | 0.17% | 0.08% | 0.25% |
| `NaicsCode` | 0.02% | 0.01% | 0.18% |
| `FranchiseCode` | 0.01% | 0.00% | 0.04% |
| `GrossApproval` | 0.00% | 0.00% | 0.00% |
| `InitialInterestRate` | 0.00% | 0.00% | 0.00% |
| `FixedorVariableInterestInd` | 0.00% | 0.00% | 0.00% |
| `CollateralInd` | 0.01% | 0.01% | 0.00% |
| `ProjectState` | 0.00% | 0.00% | 0.00% |
| `JobsSupported` | 0.01% | 0.00% | 0.00% |

## Loans that were refused

A simulation. A made-up old rule, a small card with four inputs from the first year of loans, refuses the riskiest 30%. The models learn from the rest and are judged on everyone, which no bank can do.

| Model | AUC, everyone | AUC, the refused | Expected / seen, approved | Expected / seen, refused |
| :-- | --: | --: | --: | --: |
| Scorecard, learned from everyone | 0.767 | 0.689 | 0.62 | 0.93 |
| Scorecard, learned only from the approved | 0.742 | 0.598 | 0.79 | 0.50 |
| Scorecard, approved, and 5% of the refused let in | 0.751 | 0.654 | 0.61 | 0.85 |
| Boosted trees, learned from everyone | 0.786 | 0.698 | 0.81 | 0.69 |
| Boosted trees, learned only from the approved | 0.750 | 0.618 | 0.85 | 0.51 |
| Boosted trees, approved, and 5% of the refused let in | 0.736 | 0.576 | 0.74 | 0.60 |

## Age and sex

Credit card holders in Taiwan, another data set. The safest 80% are approved. "Refused although good": of the people who paid, the share that was refused.

| Model | Group | Bad | Approved | Refused although good | AUC | Expected / seen |
| :-- | --: | --: | --: | --: | --: | --: |
| Card | women | 20.8% | 81.2% | 10.8% | 0.765 | 1.04 |
|  | men | 24.2% | 78.2% | 12.3% | 0.764 | 0.96 |
|  | under 30 | 22.8% | 77.8% | 12.8% | 0.771 | 1.06 |
|  | 30 and older | 21.8% | 81.0% | 10.7% | 0.763 | 0.98 |
| Boosting | women | 20.8% | 81.5% | 10.3% | 0.782 | 1.03 |
|  | men | 24.2% | 77.6% | 12.4% | 0.780 | 0.96 |
|  | under 30 | 22.8% | 77.7% | 12.6% | 0.785 | 1.04 |
|  | 30 and older | 21.8% | 81.1% | 10.4% | 0.781 | 0.98 |
| Boosting that sees sex and age | women | 20.8% | 82.1% | 9.8% | 0.782 | 1.01 |
|  | men | 24.2% | 76.8% | 13.1% | 0.780 | 0.99 |
|  | under 30 | 22.8% | 79.0% | 11.5% | 0.784 | 1.00 |
|  | 30 and older | 21.8% | 80.5% | 10.9% | 0.781 | 1.00 |
| Boosting, made unfair on purpose | women | 20.8% | 77.4% | 13.9% | 0.782 | 1.54 |
|  | men | 24.2% | 84.0% | 7.6% | 0.780 | 0.96 |
|  | under 30 | 22.8% | 77.4% | 13.1% | 0.779 | 1.37 |
|  | 30 and older | 21.8% | 81.2% | 10.7% | 0.768 | 1.25 |

## Costs

| Model | Loans read | Training, seconds | Milliseconds per 1,000 loans |
| :-- | --: | --: | --: |
| One rule: the amount | 279,242 | 1.2 | 0.0 |
| Scorecard | 279,242 | 4.6 | 2.9 |
| Boosted trees | 279,242 | 9.2 | 16.8 |
| Boosted trees, fixed directions | 279,242 | 9.2 | 16.9 |
| Boosted trees on 10,000 loans | 279,242 | 0.4 | 11.9 |

| Model | AUC (95% interval) | Training, seconds | Seconds per 1,000 loans |
| :-- | --: | --: | --: |
| Boosted trees | 0.786 (0.777 to 0.795) | 7.4 | 0.02 |
| Boosted trees on 10,000 loans | 0.777 (0.767 to 0.786) | 0.4 | 0.01 |
| TabICLv2, reads 10,000 loans | 0.778 (0.768 to 0.787) | 4.3 | 64.66 |

*GitHub Actions, four processor cores, no graphics card.*
