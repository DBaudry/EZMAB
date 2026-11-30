# Historical policy coverage

All **357 policy entry points** in the inspected Python sources have a maintained target. The machine-readable [inventory](policy_inventory.json) records each source path, class, method, line, source hash, target, variant parameters and migration notes. It includes the external SGB checkout. Nothing under `Context/` is modified or imported at runtime.

The audit parses every Python file and notebook code cell without importing archived modules. It identifies class policy methods accepting the historical horizon `T`, plus revenue `play` methods. No Python file failed to parse and no additional executable policy class was found in the notebooks. This is a source inventory, not a proof of statistical equivalence or a compatibility layer for old scripts. Variant parameters annotate differences; required priors, features, constraints and callbacks must still be supplied.

## Sources

| Historical repository | Entry points | Role |
| --- | ---: | --- |
| `Information_Directed_Sampling` | 27 | Bayesian and structured extensions |
| `LB-SDA` | 20 | Nonstationary and memory extensions |
| `Revenue_guaranteeing_bandits` | 8 | Allocation extension |
| `SGB` | 31 | External gradient extension |
| `Sub-Sampling-Dueling-Algorithms-Neurips20` | 31 | Core: subsampling |
| `bandits_xp` | 32 | Earlier subsampling prototypes |
| `cvar_bandits` | 31 | CVaR extension |
| `lbsda_project` | 20 | Duplicate LB-SDA implementation |
| `mab` | 53 | Core plus extreme objectives |
| `the_ultimate_npts` | 40 | Core: stochastic MAB / Dirichlet |
| `unified_MED_TS` | 40 | MED/TS and moment extensions |
| `unifying-npts` | 24 | Constrained divergence / DS extensions |

`cvar_npts_v2` and `xtrembandits` contain paper/reference material and no Python implementation. Their executable CVaR and QoMax methods are covered through `cvar_bandits` and `mab`. Duplicate code remains as an unchanged local archive; no duplicate library is shipped.

## Maintained targets

| Maintained target | Historical names | Entry points |
| --- | --- | ---: |
| `AnytimeRevenueETC` | `ETCAnytime.play` | 1 |
| `BDS` | `BDS` | 2 |
| `BESA` | `BESA` | 3 |
| `BanditQ` | `BanditQ.play` | 1 |
| `BayesUCB` | `BayesUCB` | 2 |
| `BernoulliIDS` | `IDS_approx`, `IDS_sample`, `VIDS_sample` | 3 |
| `BernoulliKnowledgeGradient` | `Approx_KG_star`, `KG` | 2 |
| `BernoulliThompsonSampling` | `TS`, `TS_star` | 11 |
| `BinarizedIMED` | `IMED` | 8 |
| `BinarizedPolicy` | `Index_Policy_Binarized` | 3 |
| `BinarizedThompsonSampling` | `TS`, `TS_binarized` | 11 |
| `BootstrapThompsonSampling` | `Bootstrapped_TS`, `vanilla_bootstrap` | 11 |
| `BrownUCB` | `Brown_UCB` | 1 |
| `CUSUMUCB` | `CUSUM` | 2 |
| `CVaRBootstrap` | `CVAR_NPTSb` | 1 |
| `CVaRNPTS` | `CVAR_NPTS` | 1 |
| `CVaRRBSDA` | `CVAR_RB_SDA` | 1 |
| `CVaRThompsonSampling` | `CVAR_multinomial_TS` | 1 |
| `CVaRUCB` | `CVAR_UCB` | 1 |
| `CachedEmpiricalKLUCB` | `KL_UCB_proxy` | 1 |
| `ConstrainedDS` | `DS` | 1 |
| `DiscountedKLUCB` | `D_klUCB` | 2 |
| `DiscountedThompsonSampling` | `DTS`, `DTS_gaussian` | 4 |
| `DiscountedUCB` | `D_UCB` | 2 |
| `EXP3S` | `EXP3S` | 2 |
| `EmpiricalIMED` | `empirical_IMED` | 4 |
| `EmpiricalKLUCB` | `KL_UCB`, `empirical_KL_UCB` | 4 |
| `EmpiricalMED` | `Generic_MED`, `MED` | 5 |
| `ExploreThenCommit` | `ExploreCommit` | 9 |
| `ExponentialThompsonSampling` | `TS` | 7 |
| `ExtremeETC` | `ExtremeETC` | 1 |
| `ExtremeExploreThenCommit` | `ETC` | 1 |
| `ExtremeHunter` | `ExtremeHunter` | 1 |
| `FairRevenuePolicy` | `FairBandit.play` | 1 |
| `FiniteModelIDS` | `IDS` | 1 |
| `ForgettingIndexPolicy` | `Index_Policy`, `Index_Policy_Discount` | 4 |
| `GPUCB` | `GPUCB`, `Tuned_GPUCB` | 2 |
| `GaussianKnowledgeGradient` | `KG`, `KG_star` | 2 |
| `GaussianThompsonSampling` | `TS`, `TS_star` | 14 |
| `GaussianVIDS` | `VIDS_approx`, `VIDS_sample` | 2 |
| `GeneralizedNPTS` | `Generalized_NPTS` | 3 |
| `HMED` | `h_MED` | 1 |
| `HNPTS` | `h_NPTS` | 1 |
| `IBSDA` | `IB_SDA`, `SSMC_id_chunks` | 3 |
| `IMED` | `IMED` | 15 |
| `IndexPolicy` | `Index_Policy` | 10 |
| `KLUCB` | `klUCB`, `kl_ucb`, `kl_ucb_bs` | 30 |
| `LBSDA` | `LB`, `LB_SDA` | 8 |
| `LDSSDA` | `LDS`, `LDS_SDA` | 3 |
| `LagrangeBwK` | `LagrangeBwK.play` | 1 |
| `LimitedMemorySDA` | `LB_SDA_LM` | 2 |
| `LinearBayesUCB` | `BayesUCB` | 1 |
| `LinearGPUCB` | `GPUCB`, `Tuned_GPUCB` | 2 |
| `LinearThompsonSampling` | `TS` | 1 |
| `LinearUCB` | `LinUCB` | 1 |
| `LinearVIDS` | `VIDS_sample` | 1 |
| `MARAB` | `Marab` | 1 |
| `MED` | `MED`, `MED_exp` | 6 |
| `MOSS` | `MOSS` | 1 |
| `MaxMedian` | `MaxMedian` | 1 |
| `MinimumRevenueAllocation` | `Fair.play` | 1 |
| `MoMaxETC` | `MoMax_ETC` | 1 |
| `MoMaxSDA` | `MoMax_SDA` | 1 |
| `MonitoredUCB` | `M_UCB` | 2 |
| `NPTS` | `NPTS`, `non_parametric_TS` | 8 |
| `NPTSStar` | `NPTS_star` | 1 |
| `PHE` | `PHE` | 19 |
| `Policy` | `GeneralAlgo.play` | 1 |
| `QDS` | `QDS` | 2 |
| `QoMaxETC` | `QoMax_ETC` | 1 |
| `QoMaxSDA` | `QoMax_SDA` | 1 |
| `RBSDA` | `RB_SDA`, `SSMC_draw_time` | 6 |
| `RDS` | `RDS` | 4 |
| `RademacherThompsonSampling` | `TS` | 2 |
| `RandomPolicy` | `DummyPolicy`, `RandomPolicy` | 6 |
| `ReBoot` | `ReBoot` | 6 |
| `ReBootG` | `ReBootG` | 6 |
| `RestartedEXP3` | `REXP3` | 2 |
| `RevenueBanditPolicy` | `Bandit.play` | 1 |
| `RevenueETC` | `ETC.play` | 1 |
| `RobustUCB` | `R_UCB_LT` | 4 |
| `SAMBA` | `SAMBA` | 2 |
| `SGB` | `SGB` | 2 |
| `SMAX` | `SMAX` | 1 |
| `SSMC` | `SSMC` | 10 |
| `SSMCStar` | `SSMC_star` | 3 |
| `ScheduledSGB` | `SGB_decay` | 1 |
| `SimpleExtremeETC` | `simple_ETC` | 1 |
| `SlidingWindowKLUCB` | `SW_klUCB` | 2 |
| `SlidingWindowSDA` | `LB_SDA`, `LB_SDA_baseline`, `RB_SDA` | 6 |
| `SlidingWindowThompsonSampling` | `SW_TS`, `SW_TS_gaussian` | 4 |
| `SlidingWindowUCB` | `SW_UCB` | 2 |
| `ThresholdAscent` | `Threshold_Ascent` | 1 |
| `UCB` | `UCB1` | 12 |
| `UCBTuned` | `UCB_Tuned` | 1 |
| `UniformExploration` | `Uniform_Exploration` | 1 |
| `UpperBonusRBSDA` | `RB_SDA_UB` | 1 |
| `WRSDA` | `SSMC_BESA_step`, `WR_SDA` | 3 |

## Distinctions and corrections

- Mean, lower-tail CVaR, dynamic mean regret, maximum rewards and revenue constraints have separate evaluators. Their metrics are not interchangeable.
- Distribution-specific wrappers become policy components/presets. Rademacher MED uses affine Bernoulli KL; bounded IMED uses stochastic binarization. Bernoulli SSMC retains its optional source shortcut. PHE exposes the zero/one artificial-history offset.
- The bandits_xp SSMC-named samplers use the same leader rule as the maintained SDA policies. Independent-block, random-block, latest-block, BESA-duel and Sobol variants are all retained through distinct samplers/configurations.
- Approximate cached MED is `EmpiricalMED(cache_tolerance=.01)`; zero tolerance recomputes all divergences. Alternate KL root solvers share a maintained inversion routine with correct endpoint divergences.
- CVaR fixes include sorted quantiles, fractional atoms, alpha=1, constant-law ties and clipping confidence CDFs to valid probabilities.
- Extreme fixes include initialization at zero counts, at least one tail statistic, updating maxima after leader pulls, exact partial batches and current quantile scores. Pareto confidence indices use logs to prevent overflow.
- Nonstationary fixes include counting every restart-boundary pull, updating selection probabilities immediately, applying CUSUM only to the observed arm, and using the same window for counts and comparison blocks.
- IDS fixes include a correct zero-information fallback, analytic mixture optimization, finite zero-gap KG guards, symmetric finite-model ties and stable predictive information. Optional commitment is explicit and disabled by default; sampled posterior vectors are refreshed for all arms rather than cached across decisions.
- Linear Bayes-UCB starts with a finite quantile; LinUCB has no unlogged first reward. Revenue estimators define their confidence constant and handle zero constraints/phases; the log-barrier solver is bracketed.
- The [revenue paper audit](revenue-paper-audit.md) corrects LagrangeBwK's dual update order, constraint scaling, missing time resource and payoff normalization. `variant="archived"` retains the historical adaptation and its frozen trace. BanditQ also passes independent checks against the author's MATLAB equations; its short-horizon shortfall remains.

## Excluded from the runtime package

Paper sources, figures, saved results, legacy simulation/plot wrappers and data-loading scripts remain research material. Notebook CVaR/K-inf fragments that contain `pass` or unfinished loops are not executable policies; completed CVaR calculations use `lower_cvar`. MovieLens features and empirical agricultural samples can be supplied explicitly to the new environments/distributions. No claim is made to reproduce all archived datasets or paper plots.

## Rebuild the audit

```bash
python tools/inventory_policies.py --sgb /path/to/SGB/MAB
```

The coverage test verifies all targets and, when local snapshots exist, compares the complete regenerated Context inventory with the committed one. Normal CI and wheel checks work without the ignored snapshots. Source notices are retained in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and `LICENSES/`.
