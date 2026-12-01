# Saved paper review

Saved on 1 December 2026: **nine papers, 160 cases, 209 case/horizon archives**.
The original inventory has 158 cases; two additional full-horizon audits resolve
an input inconsistency. Every stochastic policy batch uses **100 independent runs**:
95,900 bandit trajectories plus 700 stochastic diagnostic repetitions. Two
quadrature cases are deterministic and are excluded from that count.

Start with the **[findings and discrepancies](FINDINGS.md)**, then the
[exhaustive assessment](REPORT.md). Most runs use the earlier 2,000-pull review cap;
eight original configurations and two targeted input audits reach 10,000 or 20,000.
These are executable reproductions with explicit limits, rather than confirmation
of every final paper result.

| Paper suite | All saved cases | Representative figure |
| --- | --- | --- |
| SDA | [Index](sda_2020/REPORT.md) | [Bernoulli, T=20,000](sda_2020/bernoulli-1/T20000/curves.svg) |
| CVaR | [Index](cvar_2021/REPORT.md) | [Crop case and confidence conventions](cvar_2021/dssat-main-four-alpha-0.2/T10000/curves.svg) |
| Limited memory | [Index](limited_memory_2021/REPORT.md) | [Changing Bernoulli means](limited_memory_2021/bernoulli-changes/T2000/curves.svg) |
| Dirichlet sampling | [Index](dirichlet_2021/REPORT.md) | [Crop support bounds](dirichlet_2021/dssat-support-bounds/T2000/curves.svg) |
| Extreme bandits | [Index](extreme_2022/REPORT.md) | [Independent horizon comparison](extreme_2022/extreme-1/horizon-comparison.svg) |
| Randomized algorithms | [Index](randomized_2023/REPORT.md) | [Gaussian comparison](randomized_2023/gaussian-1/T2000/curves.svg) |
| Fast nonparametric | [Index](fast_nonparametric_2023/REPORT.md) | [Crop comparison](fast_nonparametric_2023/dssat/T2000/curves.svg) |
| Revenue constraints | [Index](revenue_2024/REPORT.md) | [Feasibility margin .5](revenue_2024/feasibility-0.5/T2000/curves.svg) |
| Stochastic gradients | [Index](gradient_2025/REPORT.md) | [Ten-arm failure modes, T=20,000](gradient_2025/ten-arm-critical-rate/T20000/endpoint-diagnostics.svg) |

- [Final statistics](final_statistics.csv): means, SDs, SEs, trajectory quantiles and available bootstrap intervals, including vector coordinates.
- [Published table checks](numerical_checks.csv): all 387 targets and their comparison status.
- [Machine-readable assessment](assessment.json): paired comparisons, failure rates, input diagnostics and prefix consistency checks.
- [Integrity verification](verification.json): every archive checksum and numerical-source hash verified; all 959 bandit policy batches have exactly the requested pull counts and 100 unique seeds.
- [Provenance](PROVENANCE.md): software, seeds, recovery and explicitly documented reuse.

The assessment records zero execution failures. Among matched table checks with
published uncertainty, 44 meet the descriptive tolerance and one does not. Sixteen
early Bayesian means lack published uncertainty; 326 targets have no matched
checkpoint. Additional input and solver audits are reported separately. Read the
findings for the unreproduced exponential TS entry, the CVaR mixture input mismatch,
the Fast companion confidence-solver error and the crop variance discrepancy.

See the [experiment guide](../README.md) to rerun or regenerate these artifacts.
Full trajectories are not stored; final per-run values and checkpoint aggregates
retain the statistics required for the displayed tables and curves.
