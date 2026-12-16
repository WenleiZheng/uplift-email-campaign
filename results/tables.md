## Average effects (each e-mail vs no e-mail)

| Arm | Outcome | Control | Treated | Difference (95% CI) | Relative | p (Holm) |
|---|---|---|---|---|---|---|
| Men's e-mail | visit | 10.62% | 18.28% | +7.66 pp (7.00 to 8.32) | +72% | <0.001 |
| Men's e-mail | conversion | 0.57% | 1.25% | +0.68 pp (0.50 to 0.86) | +119% | <0.001 |
| Men's e-mail | spend | $0.65 | $1.42 | +$0.77 ($0.49 to $1.05) | +118% | <0.001 |
| Women's e-mail | visit | 10.62% | 15.14% | +4.52 pp (3.89 to 5.16) | +43% | <0.001 |
| Women's e-mail | conversion | 0.57% | 0.88% | +0.31 pp (0.15 to 0.47) | +54% | <0.001 |
| Women's e-mail | spend | $0.65 | $1.08 | +$0.42 ($0.17 to $0.68) | +65% | 0.001 |

## Variance reduction from pre-experiment covariates

| Arm | Outcome | corr(outcome, history) | SE raw | SE CUPED (history) | Variance cut | SE regression-adjusted (all covariates) | Variance cut |
|---|---|---|---|---|---|---|---|
| Men's e-mail | visit | 0.067 | 0.00339 | 0.00338 | 0.4% | 0.00334 | 2.9% |
| Men's e-mail | conversion | 0.030 | 0.00092 | 0.00092 | 0.1% | 0.00092 | 0.3% |
| Men's e-mail | spend | 0.021 | 0.14525 | 0.14522 | 0.0% | 0.14507 | 0.2% |
| Women's e-mail | visit | 0.063 | 0.00323 | 0.00323 | 0.4% | 0.00319 | 2.8% |
| Women's e-mail | conversion | 0.026 | 0.00082 | 0.00082 | 0.1% | 0.00082 | 0.2% |
| Women's e-mail | spend | 0.020 | 0.13033 | 0.13031 | 0.0% | 0.13022 | 0.2% |

## Effect on visits by purchase history

| Arm | Subgroup | Share of customers | Effect if yes (95% CI) | Effect if no (95% CI) | Gap, yes - no | p (Holm) |
|---|---|---|---|---|---|---|
| Men's e-mail | bought men's items last year | 55% | +8.16 pp (7.24 to 9.08) | +7.06 pp (6.11 to 8.01) | +1.10 pp | 0.312 |
| Men's e-mail | bought women's items last year | 55% | +8.26 pp (7.34 to 9.17) | +6.92 pp (5.96 to 7.88) | +1.34 pp | 0.191 |
| Men's e-mail | new customer in the last year | 50% | +7.53 pp (6.68 to 8.38) | +7.78 pp (6.77 to 8.79) | -0.25 pp | 0.708 |
| Women's e-mail | bought men's items last year | 55% | +2.18 pp (1.33 to 3.02) | +7.40 pp (6.44 to 8.35) | -5.22 pp | <0.001 |
| Women's e-mail | bought women's items last year | 55% | +7.31 pp (6.41 to 8.22) | +1.11 pp (0.24 to 1.97) | +6.20 pp | <0.001 |
| Women's e-mail | new customer in the last year | 50% | +5.04 pp (4.23 to 5.86) | +4.01 pp (3.04 to 4.98) | +1.03 pp | 0.312 |

## Uplift models, Men's e-mail vs no e-mail, outcome = visit

Hold-out: 12,784 customers; average effect on the hold-out 7.65 pp. Qini is in percentage points (x100).

| Model | Qini, fixed split (95% bootstrap CI) | Share of effect in top 30% | in top 50% | Qini over repeated splits, mean ± sd | Splits with Qini > 0 |
|---|---|---|---|---|---|
| T-learner (logistic) | -0.000 (-0.343 to 0.353) | 27% | 51% | 0.153 ± 0.106 | 85% |
| S-learner (GBM) | 0.298 (-0.048 to 0.639) | 41% | 54% | 0.195 ± 0.132 | 90% |
| T-learner (GBM) | 0.022 (-0.317 to 0.363) | 31% | 53% | 0.162 ± 0.153 | 90% |
| X-learner (GBM) | -0.138 (-0.499 to 0.219) | 27% | 47% | 0.124 ± 0.162 | 70% |
| DR-learner (GBM) | -0.024 (-0.371 to 0.336) | 25% | 50% | 0.066 ± 0.190 | 50% |
| Rule: bought that category last year | 0.200 (-0.089 to 0.485) | 33% | 55% | 0.106 ± 0.152 | 70% |
| Random targeting | 0 | 30% | 50% | 0 | |

## Uplift models, Women's e-mail vs no e-mail, outcome = visit

Hold-out: 12,808 customers; average effect on the hold-out 4.51 pp. Qini is in percentage points (x100).

| Model | Qini, fixed split (95% bootstrap CI) | Share of effect in top 30% | in top 50% | Qini over repeated splits, mean ± sd | Splits with Qini > 0 |
|---|---|---|---|---|---|
| T-learner (logistic) | 1.049 (0.691 to 1.413) | 55% | 86% | 0.779 ± 0.144 | 100% |
| S-learner (GBM) | 0.858 (0.512 to 1.210) | 56% | 87% | 0.710 ± 0.151 | 100% |
| T-learner (GBM) | 0.636 (0.296 to 0.966) | 51% | 76% | 0.624 ± 0.139 | 100% |
| X-learner (GBM) | 0.787 (0.464 to 1.088) | 56% | 89% | 0.699 ± 0.145 | 100% |
| DR-learner (GBM) | 0.792 (0.454 to 1.111) | 52% | 85% | 0.702 ± 0.138 | 100% |
| Rule: bought that category last year | 0.886 (0.597 to 1.165) | 51% | 86% | 0.766 ± 0.119 | 100% |
| Random targeting | 0 | 30% | 50% | 0 | |
