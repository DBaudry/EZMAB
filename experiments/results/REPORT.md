# Paper experiment assessment

Saved repetition counts: [100]; review experiments are primarily capped at 2,000 pulls. Execution, agreement at a table checkpoint, and confirmation of an asymptotic finding are different conclusions.

| Paper | Executed cases | Blocked / missing / failed | Longest budget |
| --- | ---: | --- | ---: |
| cvar_2021 | 40 | {} | 10,000 |
| dirichlet_2021 | 9 | {} | 2,000 |
| extreme_2022 | 13 | {} | 2,000 |
| fast_nonparametric_2023 | 21 | {} | 2,000 |
| gradient_2025 | 21 | {} | 20,000 |
| limited_memory_2021 | 4 | {} | 2,000 |
| randomized_2023 | 22 | {} | 2,000 |
| revenue_2024 | 5 | {} | 2,000 |
| sda_2020 | 25 | {} | 20,000 |

## Numerical agreement

Table checks: {'within_3_combined_se': 44, 'not_comparable_horizon': 326, 'reference_uncertainty_unavailable': 16, 'outside_3_combined_se': 1}.

Matched checks use a descriptive three-combined-SE tolerance plus printed rounding. This is not an equivalence test or a multiple-comparison guarantee. Missing published variance is not treated as zero. See [all checks](numerical_checks.csv) and [machine-readable assessment](assessment.json).

| Case / policy | Paper target | Estimate ± MC SE |
| --- | ---: | ---: |
| sda_2020/exponential-1 / TS at 20000 | 48.2 | 34.8 ± 2.04 |

## Input and solver consistency checks

A shortened curve can still expose a discrepancy if it already exceeds a later printed cumulative regret. This screen assumes unchanged inputs and policy tuning; it is not a matched-horizon test.

| Case / policy | Review T / mean ± SE | Later paper T / mean |
| --- | --- | --- |
| fast_nonparametric_2023/beta-50 / KL-UCB | 2000 / 32.445 ± 0.146 | 10000 / 19.2 |
| cvar_2021/clipped-mixture-4-alpha-0.5 / B-CVTS | 2000 / 28.826 ± 1.012 | 10000 / 21.2 |

Dedicated full-horizon parameter diagnostics:

| Diagnostic | Same problem as paper prose | Paper target | Estimate ± SE | Descriptive comparison |
| --- | --- | ---: | --- | --- |
| clipped-mixture-4-paper-modes-diagnostic | True | 21.2 | 40.109 ± 1.478 | outside_3_combined_se |
| clipped-mixture-4-companion-modes-diagnostic | False | 21.2 | 21.564 ± 0.549 | within_3_combined_se |

The differing-input diagnostic cannot establish agreement with the prose's experiment. See [findings](FINDINGS.md) for the parameter discrepancy and the [deterministic confidence-solver counterexample](fast_nonparametric_2023/diagnostics/confidence-inversion.json).

Finite-horizon suffix-storage checks against the exact harmonic-number expectation:

| Case | T | Mean ± SE | Exact expectation | Descriptive check |
| --- | ---: | --- | ---: | --- |
| suffix-storage-pareto1 | 2000 | 8.170 ± 0.251 | 8.178 | within_3_se |
| suffix-storage-pareto3 | 2000 | 7.830 ± 0.250 | 8.178 | within_3_se |
| suffix-storage-exponential | 2000 | 8.110 ± 0.270 | 8.178 | within_3_se |
| suffix-storage-gaussian | 2000 | 7.800 ± 0.256 | 8.178 | within_3_se |

SGB Figure 1 failure rates at the matched 20,000 horizon:

| Learning rate | Paper failure fraction | Review fraction | Wilson 95% interval |
| --- | ---: | ---: | --- |
| eta=0.05 | 0.06% | 0.0% | 0.0%–3.7% |
| eta=0.1 | 0.50% | 0.0% | 0.0%–3.7% |
| eta=0.2 | 3.60% | 2.0% | 0.6%–7.0% |
| eta=0.5 | 15.50% | 18.0% | 11.7%–26.7% |

## Results that remain unverified

- The crop suites use distinct original and transformed empirical samples. All seven original means and all 21 published CVaRs were checked against the rounded paper values; input substitution is not needed.
- Every reduced final horizon below remains unverified against the final paper display. Early regret rankings do not establish logarithmic or polynomial asymptotics. This particularly affects SGB failure exponents, Extreme tail dominance, and robustness claims.
- Published runtime values cannot be reproduced across different hardware, Python implementations and concurrent instrumentation. Relative times are saved as observations, without a hardware-independent performance claim.
- Figures without numerical tables support qualitative comparison only; the rendered paper curves have not been treated as exact numerical observations. Paired review-budget regret differences and uncertainty are recorded in assessment.json.
- With 100 trajectories, heavy-tail means, 1%/99% quantiles and rare SGB failures may be dominated by a few runs. Standard-error and bootstrap summaries are descriptive in these regimes.
- Fast-paper source differences include highest-mean leader ties, exact KL root inversion, and FIMED lower tangents retained across leadership changes. These can shift finite-time rankings relative to the supplement; they are documented in the suite inventory.

## Execution failures

None.

## Exhaustive case coverage

A short budget is an inconclusive reproduction, not evidence that the paper result is false.

| Paper / case | Status | Saved horizons | Final paper horizon matched |
| --- | --- | --- | --- |
| [revenue_2024/sinha-instance](revenue_2024/sinha-instance/T2000/metadata.json) | executed | [100, 215, 464, 1000, 2000] | False |
| [revenue_2024/feasibility-0](revenue_2024/feasibility-0/T2000/metadata.json) | executed | [100, 215, 464, 1000, 2000] | False |
| [revenue_2024/feasibility-0.1](revenue_2024/feasibility-0.1/T2000/metadata.json) | executed | [100, 215, 464, 1000, 2000] | False |
| [revenue_2024/feasibility-0.5](revenue_2024/feasibility-0.5/T2000/metadata.json) | executed | [100, 215, 464, 1000, 2000] | False |
| [revenue_2024/feasibility-0.9](revenue_2024/feasibility-0.9/T2000/metadata.json) | executed | [100, 215, 464, 1000, 2000] | False |
| [sda_2020/bernoulli-1](sda_2020/bernoulli-1/T20000/metadata.json) | executed | [2000, 20000] | True |
| [sda_2020/bernoulli-2](sda_2020/bernoulli-2/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/bernoulli-3](sda_2020/bernoulli-3/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/bernoulli-4](sda_2020/bernoulli-4/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/gaussian-1](sda_2020/gaussian-1/T20000/metadata.json) | executed | [2000, 20000] | True |
| [sda_2020/gaussian-2](sda_2020/gaussian-2/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/gaussian-3](sda_2020/gaussian-3/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/clipped-gaussian-1](sda_2020/clipped-gaussian-1/T20000/metadata.json) | executed | [2000, 20000] | True |
| [sda_2020/clipped-gaussian-2](sda_2020/clipped-gaussian-2/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/clipped-gaussian-3](sda_2020/clipped-gaussian-3/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/clipped-gaussian-4](sda_2020/clipped-gaussian-4/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/bayesian-bernoulli](sda_2020/bayesian-bernoulli/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/bayesian-gaussian](sda_2020/bayesian-gaussian/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-1](sda_2020/exponential-1/T20000/metadata.json) | executed | [2000, 20000] | True |
| [sda_2020/exponential-1-forced](sda_2020/exponential-1-forced/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-2](sda_2020/exponential-2/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-2-forced](sda_2020/exponential-2-forced/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-3](sda_2020/exponential-3/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-3-forced](sda_2020/exponential-3-forced/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-4](sda_2020/exponential-4/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-4-forced](sda_2020/exponential-4-forced/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-5](sda_2020/exponential-5/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-5-forced](sda_2020/exponential-5-forced/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-6](sda_2020/exponential-6/T2000/metadata.json) | executed | [2000] | False |
| [sda_2020/exponential-6-forced](sda_2020/exponential-6-forced/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/gaussian-1](randomized_2023/gaussian-1/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/gaussian-2](randomized_2023/gaussian-2/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/gaussian-3](randomized_2023/gaussian-3/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/gaussian-4](randomized_2023/gaussian-4/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/bernoulli-1](randomized_2023/bernoulli-1/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/bernoulli-2](randomized_2023/bernoulli-2/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/bernoulli-3](randomized_2023/bernoulli-3/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/bernoulli-4](randomized_2023/bernoulli-4/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/beta-1](randomized_2023/beta-1/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/beta-1-runtime](randomized_2023/beta-1-runtime/T2000/metadata.json) | executed | [100, 500, 1000, 2000] | False |
| [randomized_2023/beta-2](randomized_2023/beta-2/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/beta-2-runtime](randomized_2023/beta-2-runtime/T2000/metadata.json) | executed | [100, 500, 1000, 2000] | False |
| [randomized_2023/beta-3](randomized_2023/beta-3/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/beta-3-runtime](randomized_2023/beta-3-runtime/T2000/metadata.json) | executed | [100, 500, 1000, 2000] | False |
| [randomized_2023/beta-4](randomized_2023/beta-4/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/beta-4-runtime](randomized_2023/beta-4-runtime/T2000/metadata.json) | executed | [100, 500, 1000, 2000] | False |
| [randomized_2023/h-npts-gaussian](randomized_2023/h-npts-gaussian/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/h-npts-exponential-moment](randomized_2023/h-npts-exponential-moment/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/h-npts-mixture-1](randomized_2023/h-npts-mixture-1/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/h-npts-mixture-2](randomized_2023/h-npts-mixture-2/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/h-npts-mixture-3](randomized_2023/h-npts-mixture-3/T2000/metadata.json) | executed | [2000] | False |
| [randomized_2023/h-npts-mixture-4](randomized_2023/h-npts-mixture-4/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/dssat](fast_nonparametric_2023/dssat/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-center](fast_nonparametric_2023/bernoulli-center/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-high](fast_nonparametric_2023/bernoulli-high/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-low](fast_nonparametric_2023/bernoulli-low/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-5](fast_nonparametric_2023/beta-5/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-50](fast_nonparametric_2023/beta-50/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/dssat-no-duels](fast_nonparametric_2023/dssat-no-duels/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-center-no-duels](fast_nonparametric_2023/bernoulli-center-no-duels/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/dssat-med-comparison](fast_nonparametric_2023/dssat-med-comparison/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/dssat-learning-rates](fast_nonparametric_2023/dssat-learning-rates/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-center-med-comparison](fast_nonparametric_2023/bernoulli-center-med-comparison/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-center-learning-rates](fast_nonparametric_2023/bernoulli-center-learning-rates/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-5-med-comparison](fast_nonparametric_2023/beta-5-med-comparison/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-5-learning-rates](fast_nonparametric_2023/beta-5-learning-rates/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/negative-exponential](fast_nonparametric_2023/negative-exponential/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/truncated-gaussian-bounded](fast_nonparametric_2023/truncated-gaussian-bounded/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/truncated-gaussian-semi](fast_nonparametric_2023/truncated-gaussian-semi/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/bernoulli-small-means](fast_nonparametric_2023/bernoulli-small-means/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/dssat-discretization](fast_nonparametric_2023/dssat-discretization/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-discretization](fast_nonparametric_2023/beta-discretization/T2000/metadata.json) | executed | [2000] | False |
| [fast_nonparametric_2023/beta-50-learning-rates](fast_nonparametric_2023/beta-50-learning-rates/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/dssat-support-bounds](dirichlet_2021/dssat-support-bounds/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/gaussian-mixture](dirichlet_2021/gaussian-mixture/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/bds-sensitivity](dirichlet_2021/bds-sensitivity/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/light-tail-robustness](dirichlet_2021/light-tail-robustness/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/empirical-kinf-gaussian](dirichlet_2021/empirical-kinf-gaussian/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/empirical-kinf-exponential](dirichlet_2021/empirical-kinf-exponential/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/empirical-kinf-bernoulli](dirichlet_2021/empirical-kinf-bernoulli/T2000/metadata.json) | executed | [2000] | False |
| [dirichlet_2021/quantile-condition-gaussian](dirichlet_2021/quantile-condition-gaussian/T2000/metadata.json) | executed | [2000] | None |
| [dirichlet_2021/quantile-condition-exponential](dirichlet_2021/quantile-condition-exponential/T2000/metadata.json) | executed | [2000] | None |
| [cvar_2021/multinomial-1-alpha-0.1](cvar_2021/multinomial-1-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-1-alpha-0.5](cvar_2021/multinomial-1-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-1-alpha-0.9](cvar_2021/multinomial-1-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-2-alpha-0.1](cvar_2021/multinomial-2-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-2-alpha-0.5](cvar_2021/multinomial-2-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-2-alpha-0.9](cvar_2021/multinomial-2-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-3-alpha-0.1](cvar_2021/multinomial-3-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-3-alpha-0.5](cvar_2021/multinomial-3-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-3-alpha-0.9](cvar_2021/multinomial-3-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-4-alpha-0.1](cvar_2021/multinomial-4-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-4-alpha-0.5](cvar_2021/multinomial-4-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/multinomial-4-alpha-0.9](cvar_2021/multinomial-4-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/random-multinomial-alpha-0.1](cvar_2021/random-multinomial-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/random-multinomial-alpha-0.5](cvar_2021/random-multinomial-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/random-multinomial-alpha-0.9](cvar_2021/random-multinomial-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-1-alpha-0.1](cvar_2021/clipped-mixture-1-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-1-alpha-0.5](cvar_2021/clipped-mixture-1-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-1-alpha-0.9](cvar_2021/clipped-mixture-1-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-2-alpha-0.1](cvar_2021/clipped-mixture-2-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-2-alpha-0.5](cvar_2021/clipped-mixture-2-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-2-alpha-0.9](cvar_2021/clipped-mixture-2-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-3-alpha-0.1](cvar_2021/clipped-mixture-3-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-3-alpha-0.5](cvar_2021/clipped-mixture-3-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-3-alpha-0.9](cvar_2021/clipped-mixture-3-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-4-alpha-0.1](cvar_2021/clipped-mixture-4-alpha-0.1/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-4-alpha-0.5](cvar_2021/clipped-mixture-4-alpha-0.5/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-4-alpha-0.9](cvar_2021/clipped-mixture-4-alpha-0.9/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/small-alpha-mixture](cvar_2021/small-alpha-mixture/T10000/metadata.json) | executed | [2000, 10000] | True |
| [cvar_2021/random-ten-mode-mixtures](cvar_2021/random-ten-mode-mixtures/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-main-four-alpha-0.05](cvar_2021/dssat-main-four-alpha-0.05/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-main-four-alpha-0.2](cvar_2021/dssat-main-four-alpha-0.2/T10000/metadata.json) | executed | [2000, 10000] | True |
| [cvar_2021/dssat-main-four-alpha-0.8](cvar_2021/dssat-main-four-alpha-0.8/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-appendix-seven-alpha-0.05](cvar_2021/dssat-appendix-seven-alpha-0.05/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-appendix-seven-alpha-0.2](cvar_2021/dssat-appendix-seven-alpha-0.2/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-appendix-seven-alpha-0.8](cvar_2021/dssat-appendix-seven-alpha-0.8/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-conservative-four-alpha-0.05](cvar_2021/dssat-conservative-four-alpha-0.05/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-conservative-four-alpha-0.2](cvar_2021/dssat-conservative-four-alpha-0.2/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/dssat-conservative-four-alpha-0.8](cvar_2021/dssat-conservative-four-alpha-0.8/T2000/metadata.json) | executed | [2000] | False |
| [cvar_2021/clipped-mixture-4-paper-modes-diagnostic](cvar_2021/clipped-mixture-4-paper-modes-diagnostic/T10000/metadata.json) | executed | [10000] | True |
| [cvar_2021/clipped-mixture-4-companion-modes-diagnostic](cvar_2021/clipped-mixture-4-companion-modes-diagnostic/T10000/metadata.json) | executed | [10000] | True |
| [gradient_2025/two-arm-critical-rate](gradient_2025/two-arm-critical-rate/T20000/metadata.json) | executed | [2000, 20000] | True |
| [gradient_2025/ten-arm-critical-rate](gradient_2025/ten-arm-critical-rate/T20000/metadata.json) | executed | [2000, 20000] | True |
| [gradient_2025/scheduled-gap-.05](gradient_2025/scheduled-gap-.05/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/scheduled-gap-.5](gradient_2025/scheduled-gap-.5/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/scheduled-five-arm-gap-.25](gradient_2025/scheduled-five-arm-gap-.25/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/policy-comparison-1](gradient_2025/policy-comparison-1/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/policy-comparison-2](gradient_2025/policy-comparison-2/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/policy-comparison-3](gradient_2025/policy-comparison-3/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/policy-comparison-4](gradient_2025/policy-comparison-4/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/asymptotic-slope-1](gradient_2025/asymptotic-slope-1/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/asymptotic-slope-2](gradient_2025/asymptotic-slope-2/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/asymptotic-slope-3](gradient_2025/asymptotic-slope-3/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/asymptotic-slope-4](gradient_2025/asymptotic-slope-4/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/asymptotic-slope-5](gradient_2025/asymptotic-slope-5/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/samba-moments-1](gradient_2025/samba-moments-1/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/samba-moments-2](gradient_2025/samba-moments-2/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/samba-moments-3](gradient_2025/samba-moments-3/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/samba-moments-4](gradient_2025/samba-moments-4/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/samba-moments-5](gradient_2025/samba-moments-5/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/bernoulli-versus-rademacher](gradient_2025/bernoulli-versus-rademacher/T2000/metadata.json) | executed | [2000] | False |
| [gradient_2025/bernoulli-versus-rademacher-bernoulli](gradient_2025/bernoulli-versus-rademacher-bernoulli/T2000/metadata.json) | executed | [2000] | False |
| [limited_memory_2021/stationary-memory](limited_memory_2021/stationary-memory/T2000/metadata.json) | executed | [2000] | False |
| [limited_memory_2021/bernoulli-changes](limited_memory_2021/bernoulli-changes/T2000/metadata.json) | executed | [2000] | False |
| [limited_memory_2021/gaussian-changing-means](limited_memory_2021/gaussian-changing-means/T2000/metadata.json) | executed | [2000] | False |
| [limited_memory_2021/gaussian-changing-variance](limited_memory_2021/gaussian-changing-variance/T2000/metadata.json) | executed | [2000] | False |
| [extreme_2022/extreme-1](extreme_2022/extreme-1/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-2](extreme_2022/extreme-2/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-3](extreme_2022/extreme-3/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-4](extreme_2022/extreme-4/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-5](extreme_2022/extreme-5/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-6](extreme_2022/extreme-6/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-7](extreme_2022/extreme-7/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/extreme-8](extreme_2022/extreme-8/T2000/metadata.json) | executed | [1000, 2000] | False |
| [extreme_2022/suffix-storage-pareto1](extreme_2022/suffix-storage-pareto1/T2000/metadata.json) | executed | [2000] | False |
| [extreme_2022/suffix-storage-pareto3](extreme_2022/suffix-storage-pareto3/T2000/metadata.json) | executed | [2000] | False |
| [extreme_2022/suffix-storage-exponential](extreme_2022/suffix-storage-exponential/T2000/metadata.json) | executed | [2000] | False |
| [extreme_2022/suffix-storage-gaussian](extreme_2022/suffix-storage-gaussian/T2000/metadata.json) | executed | [2000] | False |
| [extreme_2022/extreme-6-forced-batches](extreme_2022/extreme-6-forced-batches/T2000/metadata.json) | executed | [1000, 2000] | False |
