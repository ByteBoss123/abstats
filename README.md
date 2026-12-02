# abstats

A small, tested Python package for designing, monitoring and analyzing online controlled experiments.
It depends only on NumPy and SciPy.

| Module | What it does |
|---|---|
| `design` | Sample size, minimum detectable effect (MDE) and power, with unequal allocation and planned CUPED variance reduction |
| `lift` | Absolute and relative lift with confidence intervals (Welch SE, delta method), from raw arrays or from per-arm SQL aggregates |
| `cuped` | CUPED variance reduction with one or more pre-experiment covariates |
| `sequential` | Group sequential testing with Lan-DeMets alpha spending (O'Brien-Fleming or Pocock type), any look schedule, crossing probabilities, max-sample-size inflation |
| `checks` | Sample ratio mismatch (SRM) test, pre-treatment covariate balance test (from raw data or warehouse SMDs), and a verdict of positive / negative / flat / inconclusive against a practical threshold |

```bash
pip install -e ".[dev]"
pytest
```

## Quick start

```python
import abstats as ab

# Design: users per arm to detect +5% relative on a 12% conversion rate
ab.sample_size_proportion(0.12, 0.05)               # (47034, 47034)

# Monitoring: boundaries for 5 looks, then check the z-statistics seen so far
ab.boundaries([0.2, 0.4, 0.6, 0.8, 1.0])            # [4.383, 3.100, 2.553, 2.254, 2.064]
ab.sequential_test([0.6, 1.4], [0.2, 0.4])          # stopped=False

# Analysis
r = ab.cuped(y_control, y_treatment, x_control, x_treatment)   # x = pre-period covariates
ab.srm_test([n_control, n_treatment]).mismatch
ab.classify(r.adjusted, practical_threshold=0.005).label
```

For warehouse data, run `sql/sufficient_stats.sql` (standard SQL: `COUNT`, `AVG`, `VAR_SAMP`) and pass each arm's row to `compare_from_stats`. The query has been run on BigQuery (sandbox project, Hillstrom table loaded from CSV) and on DuckDB. On BigQuery, lift, standard error and p-value from `compare_from_stats` match the in-memory Python result to within 1e-15 for spend and conversion in both treatment arms. The BigQuery output is saved in `results/bigquery_hillstrom.json`.

## Verification

All 26 tests pass (`pytest`). They include:

- **Type I error by simulation.** On 200,000 simulated null experiments with 5 unevenly spaced looks, the boundaries reject about 5% of the time for both spending functions. Peeking at |z| = 1.96 at the same looks rejects more than 10%.
- **Exactness.** The boundaries spend exactly alpha (0.05 to 1e-6). The first look equals 1.96/sqrt(t1). One look reproduces 1.96. The Pocock-type boundaries match published values (2.438, 2.427, 2.410, 2.397, 2.386).
- **Coverage.** Absolute and relative (delta-method) intervals reach their nominal coverage, and CUPED keeps a 5% false-positive rate.
- **CUPED.** The estimated variance reduction matches the theoretical rho squared, and with two covariates it recovers the true coefficients.

## Case study 1: Hillstrom email experiment (real RCT, 64,000 customers)

[`examples/hillstrom_case_study.py`](examples/hillstrom_case_study.py), with results in `results/hillstrom.json`.

- **SRM:** 21,306 / 21,307 / 21,387 across the three arms, p = 0.904. No mismatch.
- **Lift:** Both campaigns raised visits, conversion and spend, and every CI excludes zero. The Men's email raised conversion by +0.68 pp on a 0.573% baseline (95% CI +0.50 to +0.86 pp) and spend by +$0.77 per customer (CI +$0.49 to +$1.05).
- **CUPED (honest result):** Five pre-period covariates (past-year spend, recency, past category purchases, newbie flag) cut variance by only 0.07% to 2.5%. In this dataset, purchase history barely predicts the 2-week outcome, which is mostly zero. CUPED pays off when the pre-period metric and the outcome are strongly correlated, and this check tells you whether that holds before you plan around it.
- **Design check:** Detecting a +5% relative conversion change at this baseline would need about 1.12M users per arm.

## Case study 2: sequential monitoring (real landing-page test, 290,584 users)

[`examples/sequential_case_study.py`](examples/sequential_case_study.py), with results in `results/sequential.json`. The data are the Udacity e-commerce A/B test, with timestamps from Jan 2 to Jan 24, 2017. Cleaning removed 3,893 rows whose arm and page disagreed, plus 1 duplicate user. SRM p = 0.947.

![monitoring](docs/sequential_monitoring.png)

- **Replay:** The test was replayed in arrival order with 5 O'Brien-Fleming looks. No boundary was crossed. The final estimate was -0.16 pp (CI -0.39 to +0.08 pp, p = 0.19). Against a 0.5 pp practical threshold, the verdict is **flat**: the test was sensitive enough to rule out any effect that matters. The detectable effect at 80% power was 0.34 pp.
- **A/A on the real data:** The arm labels were shuffled 2,000 times, keeping each user's real timestamp and outcome. Naive daily peeking at |z| >= 1.96 (23 looks) declared a false winner **28.15%** of the time. O'Brien-Fleming boundaries over the same 23 daily looks gave 4.50%, and over 5 looks gave 5.15%. A single final test gave 5.10%.
- **Cost:** With 5 looks, the maximum sample size rises 3.8% under O'Brien-Fleming and 21.2% under Pocock.

## Case study 3: Criteo Uplift v2.1 in BigQuery (13,979,592 users)

[`sql/criteo_bigquery.sql`](sql/criteo_bigquery.sql) and [`examples/criteo_bigquery_case_study.py`](examples/criteo_bigquery_case_study.py), with results in `results/criteo.json`. The 297 MB file was pulled from the Hugging Face mirror (`criteo/criteo-uplift`, SHA-256 `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc`) into Cloud Storage and loaded into BigQuery. All per-user work runs in the warehouse. CUPED is fitted there too: each metric is regressed on the 12 features with BigQuery ML's exact normal-equation solver, pooled over both arms. Only per-arm aggregates leave BigQuery.

- **SRM:** 85.000% treated, matching the documented 85% split (p = 0.999).
- **Raw lift:** Visits rose from 3.820% to 4.854% (+1.03 pp, 95% CI +1.01 to +1.06, +27.1% relative). Conversions rose from 0.194% to 0.309% (+0.115 pp, CI +0.108 to +0.122, +59.4%).
- **CUPED would cut variance by 25.2% (visits) and 10.7% (conversions), but it also moved the estimate by 23.0 and 6.9 standard errors.** Under clean randomization, CUPED should change the variance, not the answer.
- **The balance check explains why.** All 12 features differ between arms far beyond chance (|SMD| up to 0.049, |z| from 6.9 to 65.2). A single clean randomization would give |z| around 1. So the pooled file does not behave like one randomized test, and CUPED's adjustment absorbs that imbalance into the estimate. The script reports the raw lift and flags it. Even the raw pooled lift should be read with this imbalance in mind.
- **Takeaway:** Variance reduction is only safe after a balance check passes. `abstats` now includes that check.

## Data

| Dataset | Source | SHA-256 |
|---|---|---|
| Hillstrom MineThatData E-Mail Analytics (2008) | GitHub mirror `W-Tran/uplift-modelling` | `27bab8c5d3669f26ec08ebb50a0a78317542f29501156f2e2af6781fab4cd7e2` |
| Criteo Uplift v2.1 (13,979,592 rows) | Hugging Face mirror `criteo/criteo-uplift`, loaded to BigQuery | `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc` |
| Udacity e-commerce A/B test `ab_data.csv` | GitHub mirror `nirupamaprv/Analyze-AB-test-Results` | `d56e2accec25e99ac21cb3d76c5df516dd19cc7a77c14c9014f94e1ea1301beb` |

The data files are not committed. Download them and pass their paths to the example scripts.

## Limitations

- Inference relies on large-sample normal approximations. It is not meant for very small tests or very rare events.
- Boundaries cover efficacy only (two-sided, symmetric). There are no futility boundaries and no bias-adjusted estimates after an early stop.
- The CUPED covariates must be measured before randomization, and they must be balanced across arms. Run `covariate_balance` or `balance_from_smd` first.

## References

Deng, Xu, Kohavi & Walker (2013), CUPED. Lan & DeMets (1983), alpha spending. Jennison & Turnbull (2000), *Group Sequential Methods with Applications to Clinical Trials*. Kohavi, Tang & Xu (2020), *Trustworthy Online Controlled Experiments*.
