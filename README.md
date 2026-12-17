# Who should get the e-mail? A/B testing and uplift modelling on a real campaign

![ci](https://github.com/WenleiZheng/uplift-email-campaign/actions/workflows/ci.yml/badge.svg)

**In short:** both e-mails raise visits (men's +7.7 pp, women's +4.5 pp). For the women's e-mail, half the list carries about 86% of the effect, but a one-line rule ("bought women's items last year") ranks as well as five uplift models. For the men's e-mail there is nothing reliable to target.

End-to-end causal analysis of a randomised e-mail experiment: validity checks, effect estimates with confidence intervals, variance reduction (CUPED and regression adjustment), then uplift models that rank customers by how much the e-mail changes their behaviour, evaluated with Qini curves against random targeting and against a one-line business rule.

The meta-learners (S, T, X, DR) and the Qini metric are implemented here on top of scikit-learn, and checked on synthetic data where the true effect is known.

## Question

An e-mail campaign raised visits on average. Is the effect the same for everyone, and if not, can a model find the customers worth e-mailing better than a simple rule?

## Data

[Hillstrom's MineThatData e-mail challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html): 64,000 customers who bought in the last 12 months, randomly assigned to three arms of about 21,300 each: an e-mail featuring men's merchandise, one featuring women's merchandise, or no e-mail. Outcomes over the following two weeks: site visit, purchase (conversion) and spend. Covariates are all measured before the send: recency, past-year spend (`history`), whether the customer bought men's or women's items, new-customer flag, zip type and purchase channel.

The file is downloaded and checksum-verified by the pipeline; it is not stored in this repository.

## Method

1. **Validity.** Sample-ratio-mismatch test on the arm sizes; covariate balance (standardised mean differences).
2. **Average effects.** Difference in means with Welch standard errors for each e-mail vs control on the three outcomes, Holm correction across the six tests, percentile bootstrap for spend (very skewed: 99% zeros).
3. **Variance reduction.** CUPED with past-year spend, and Lin's (2013) regression adjustment with all covariates and HC2 robust errors.
4. **Uplift models** for the visit outcome, each e-mail vs control separately: T-learner with logistic regression, and S-, T-, X- and DR-learners with gradient-boosted trees. Fixed hyperparameters (shallow, strongly regularised), no tuning. Propensity is known by design.
5. **Baseline rule.** Rank customers by one flag: bought that category (men's or women's) last year.
6. **Evaluation** on a 30% hold-out (stratified by arm and outcome): Qini curve, Qini coefficient (area between the curve and random targeting) with a bootstrap interval, share of the total effect captured by the top 30% and 50%, and observed uplift per fifth of predicted uplift. The split and the fit are repeated with 20 other seeds.

## Results

### 1. The experiment is valid and both e-mails work

Arm sizes match the 1/3 design (chi-square p = 0.90) and every covariate is balanced (largest |SMD| = 0.014).

| Arm | Outcome | Control | Treated | Difference (95% CI) | Relative | p (Holm) |
|---|---|---|---|---|---|---|
| Men's e-mail | visit | 10.62% | 18.28% | +7.66 pp (7.00 to 8.32) | +72% | <0.001 |
| Men's e-mail | conversion | 0.57% | 1.25% | +0.68 pp (0.50 to 0.86) | +119% | <0.001 |
| Men's e-mail | spend | $0.65 | $1.42 | +$0.77 ($0.49 to $1.05) | +118% | <0.001 |
| Women's e-mail | visit | 10.62% | 15.14% | +4.52 pp (3.89 to 5.16) | +43% | <0.001 |
| Women's e-mail | conversion | 0.57% | 0.88% | +0.31 pp (0.15 to 0.47) | +54% | <0.001 |
| Women's e-mail | spend | $0.65 | $1.08 | +$0.42 ($0.17 to $0.68) | +65% | 0.001 |

![Average effects](figures/effects.png)

The men's e-mail beats the women's e-mail head to head on visits (+3.14 pp, 95% CI 2.43 to 3.84). On spend the gap is +$0.35 (0.03 to 0.66), a much weaker result. Bootstrap intervals for spend agree with the analytic ones (men's: $0.48 to $1.05).

### 2. CUPED does not help here, and the reason is measurable

| Outcome | corr(outcome, past-year spend) | Variance cut, CUPED | Variance cut, regression on all covariates |
|---|---|---|---|
| visit | 0.07 | 0.4% | 2.9% |
| conversion | 0.03 | 0.1% | 0.3% |
| spend | 0.02 | 0.0% | 0.2% |

CUPED removes a share of variance equal to the squared correlation between the outcome and the pre-experiment covariate. Past-year spend barely predicts what a customer does in a given two-week window, so there is almost nothing to remove. The method is implemented and tested (on simulated data with correlation 0.8 it cuts variance by 64%, as theory says); it just has no good covariate in this dataset. A pre-period measure of the same outcome (visits in the weeks before the send) would be the covariate to ask for.

### 3. The women's e-mail effect is concentrated in one segment; the men's e-mail effect is not

| Arm | Subgroup | Effect on visits if yes | if no | Gap | p (Holm) |
|---|---|---|---|---|---|
| Women's e-mail | bought women's items last year (55%) | +7.31 pp | +1.11 pp | +6.20 pp | <0.001 |
| Women's e-mail | bought men's items last year (55%) | +2.18 pp | +7.40 pp | -5.22 pp | <0.001 |
| Women's e-mail | new customer (50%) | +5.04 pp | +4.01 pp | +1.03 pp | 0.31 |
| Men's e-mail | bought men's items last year (55%) | +8.16 pp | +7.06 pp | +1.10 pp | 0.31 |
| Men's e-mail | bought women's items last year (55%) | +8.26 pp | +6.92 pp | +1.34 pp | 0.19 |
| Men's e-mail | new customer (50%) | +7.53 pp | +7.78 pp | -0.25 pp | 0.71 |

### 4. Uplift models beat random targeting for the women's e-mail, but not the one-line rule

Qini coefficients in percentage points; 0 = random targeting. Hold-out of about 12,800 customers per comparison.

**Women's e-mail vs no e-mail**

| Model | Qini, fixed split (95% CI) | Share of effect in top 30% | in top 50% | Qini over 20 repeated splits, mean ± sd |
|---|---|---|---|---|
| T-learner (logistic) | 1.05 (0.69 to 1.41) | 55% | 86% | 0.78 ± 0.14 |
| S-learner (GBM) | 0.86 (0.51 to 1.21) | 56% | 87% | 0.71 ± 0.15 |
| T-learner (GBM) | 0.64 (0.30 to 0.97) | 51% | 76% | 0.62 ± 0.14 |
| X-learner (GBM) | 0.79 (0.46 to 1.09) | 56% | 89% | 0.70 ± 0.15 |
| DR-learner (GBM) | 0.79 (0.45 to 1.11) | 52% | 85% | 0.70 ± 0.14 |
| Rule: bought women's items last year | 0.89 (0.60 to 1.17) | 51% | 86% | 0.77 ± 0.12 |
| Random targeting | 0 | 30% | 50% | 0 |

**Men's e-mail vs no e-mail**

| Model | Qini, fixed split (95% CI) | Share of effect in top 30% | in top 50% | Qini over 20 repeated splits, mean ± sd |
|---|---|---|---|---|
| T-learner (logistic) | 0.00 (-0.34 to 0.35) | 27% | 51% | 0.15 ± 0.11 |
| S-learner (GBM) | 0.30 (-0.05 to 0.64) | 41% | 54% | 0.20 ± 0.13 |
| T-learner (GBM) | 0.02 (-0.32 to 0.36) | 31% | 53% | 0.16 ± 0.15 |
| X-learner (GBM) | -0.14 (-0.50 to 0.22) | 27% | 47% | 0.12 ± 0.16 |
| DR-learner (GBM) | -0.02 (-0.37 to 0.34) | 25% | 50% | 0.07 ± 0.19 |
| Rule: bought men's items last year | 0.20 (-0.09 to 0.49) | 33% | 55% | 0.11 ± 0.15 |
| Random targeting | 0 | 30% | 50% | 0 |

![Qini curves](figures/qini.png)
![Observed uplift by predicted uplift](figures/uplift_bins.png)

### 5. How many customers to e-mail depends on what an e-mail costs

The data has no costs, so the cost is a parameter: the price of one e-mail as a share of the value of one extra visit (3% means a visit is worth about 33 e-mails). Net gain is in extra visits per 100 customers, after paying for the e-mails. Models send to customers whose predicted uplift exceeds the cost, so no cut-off is tuned on the hold-out. Each cell is measured on the 30% hold-out with the difference-in-means effect among the customers chosen, which is valid because assignment was random.

**Women's e-mail** (average effect 4.5 pp, so sending to everyone stops paying at a cost of 4.5%)

| E-mail cost (share of one extra visit's value) | Send to all | T-learner (logistic), send if predicted uplift > cost | Share sent | Rule: bought that category |
|---|---|---|---|---|
| 1% | +3.51 | +3.92 | 88% | +3.70 |
| 2% | +2.51 | +3.26 | 69% | +3.15 |
| 3% | +1.51 | +2.68 | 55% | +2.59 |
| 4% | +0.51 | +2.16 | 54% | +2.04 |
| 6% | -1.49 | +0.97 | 49% | +0.94 |

**Men's e-mail** (average effect 7.7 pp)

| E-mail cost (share of one extra visit's value) | Send to all | T-learner (logistic), send if predicted uplift > cost | Share sent | Rule: bought that category |
|---|---|---|---|---|
| 1% | +6.65 | +6.65 | 100% | +4.12 |
| 2% | +5.65 | +5.65 | 100% | +3.57 |
| 3% | +4.65 | +4.65 | 100% | +3.02 |
| 4% | +3.65 | +3.65 | 100% | +2.48 |
| 6% | +1.65 | +1.28 | 81% | +1.38 |

- For the women's e-mail, targeting matters once the cost is above about 2%: at 4% sending to all nets +0.5 visits per 100 customers, while the logistic model or the one-line rule nets about +2.1 (95% intervals for the model: 1.3 to 3.1). At 6% sending to all loses visits, and targeting still gains (about +1.0).
- The model and the rule are within each other's intervals at every cost level, as in the Qini results.
- For the men's e-mail, sending to all is the best or near-best policy up to a 4% cost, and the rule loses money against it because it drops half the list for no reason.
- These are visits, not revenue: the value per visit and the real cost per e-mail are needed to turn this into a profit figure.

## What the results show

- **Both e-mails cause more visits, purchases and spend**, and the experiment passes its validity checks. The men's e-mail is the stronger one.
- **For the women's e-mail, half the list carries almost all of the effect.** E-mailing the top 50% by predicted uplift keeps about 86% of the incremental visits. In the bottom fifth the observed effect is -2.0 pp (95% CI -4.7 to +0.8), so there is no evidence the e-mail does anything for those customers.
- **A one-line rule does as well as the models.** "Send the women's e-mail to customers who bought women's items last year" reaches a Qini of 0.77 over repeated splits, against 0.62 to 0.78 for the five learners; the differences are inside one standard deviation. The models rediscover this variable rather than finding something beyond it.
- **For the men's e-mail there is nothing reliable to target.** Every interval on the fixed split includes zero, and the subgroup gaps are small and not significant. The effect is broad, so the recommendation is to send it to everyone (if the e-mail is worth sending at all, which depends on costs not in the data).
- **More flexible models did not rank better.** The logistic T-learner is as good as or better than the boosted learners. With a 10 to 18% visit rate and a few points of uplift, the signal-to-noise ratio is low and flexibility mostly fits noise.

## Limitations (read before quoting the numbers)

- **Visits, not money.** Uplift models were trained on the visit outcome because conversions are rare (0.6 to 1.3%) and spend is 99% zeros. Targeting on visits is only useful if visits lead to revenue; the minimum detectable effect on spend with this sample is about $0.31 per customer, too coarse to compare targeting policies on spend.
- **No real cost data.** The dataset has no cost per e-mail or margin, so section 5 treats cost as a parameter and measures gains in visits, not money. "Top 50% keeps 86% of the effect" is a statement about visits.
- **Model noise is only partly captured.** The bootstrap interval covers hold-out sampling noise for one fitted model. The repeated splits vary the split and the fit, but they reuse the same 43,000 customers, so they are not independent and the ± sd understates the true uncertainty.
- **The model shown in the bin chart was chosen after seeing results** (highest mean Qini over repeated splits). The tables report every model.
- **No hyperparameter tuning.** Settings were fixed once. Tuning might change the ranking between learners; given the rule matches them, it is unlikely to change the conclusion.
- **Subgroup analysis was not pre-registered.** Three flags were tested per arm with Holm correction; the women's-items result is very strong (p < 0.001) and agrees with the hold-out evaluation, but it is still exploratory.
- **One campaign from 2008, two weeks of outcomes.** Nothing here says how the effect evolves with repeated sends or over a longer window.
- **Each e-mail is compared with control separately.** The question "which of the two e-mails should this customer get" (a multi-treatment policy) is not modelled.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest                               # 24 tests, synthetic data only, about 10 s
python scripts/run_analysis.py       # downloads the data, about 3 min on an M3 laptop
python scripts/run_analysis.py --quick   # fewer bootstrap draws and repeated splits
```

Outputs: `results/results.json` (every number above), `results/tables.md`, `figures/*.png`. Seed 42 for the fixed split; 2,000 bootstrap draws; 20 repeated splits.

## Layout

```
src/uplift/
  data.py        download with checksum, validation, features
  abtest.py      SRM, balance, difference in means, bootstrap, Holm, MDE, CUPED, regression adjustment
  models.py      S-, T-, X- and DR-learners
  metrics.py     Qini curve and coefficient, share of effect, uplift by bin, bootstrap
  synthetic.py   simulated experiment with a known heterogeneous effect (used by the tests)
  plots.py       figures
scripts/run_analysis.py   the whole pipeline
tests/                    checks against scipy, textbook values and the simulated ground truth
```

## What the tests verify

- The difference-in-means test agrees with scipy's Welch t-test, and A/A experiments reject at about 5%.
- CUPED keeps the estimate unbiased and cuts variance by the squared correlation; regression adjustment gives intervals with about 95% coverage.
- On simulated data with a known effect, the Qini curve ends at the average effect, the true-effect ranking scores above random and the reversed ranking below, and every learner recovers the true ranking (correlation above 0.6 with the true uplift).
- Tied scores (the 0/1 rule) give the same Qini whatever the row order.

## References

- Hillstrom, K. (2008). The MineThatData E-Mail Analytics and Data Mining Challenge.
- Radcliffe, N. (2007). Using control groups to target on predicted lift. *Direct Marketing Analytics Journal*.
- Deng, A., Xu, Y., Kohavi, R., Walker, T. (2013). Improving the sensitivity of online controlled experiments by utilizing pre-experiment data (CUPED). *WSDM*.
- Lin, W. (2013). Agnostic notes on regression adjustments to experimental data. *Annals of Applied Statistics*.
- Kunzel, S., Sekhon, J., Bickel, P., Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- Kennedy, E. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*.

## License

MIT, see [LICENSE](LICENSE).
