# Revenue algorithms: comparison with the papers

Audit date: 2026-11-30. This checks the bandit-feedback BanditQ algorithm and the
noncontextual, covering-constraint specialization of Slivkins et al.'s framework.
The previous tests compared the migration with local archived code. Those tests
remain useful for reproducibility, but could preserve errors in that adaptation.

## Independent sources

- [BanditQ, arXiv v3](https://arxiv.org/html/2304.05219v3), Appendix G, Algorithm 2.
- [Author MATLAB implementation](https://github.com/abhishek-sinha-tifr/BanditQ_UAI24/tree/54fc54f44782728663296940a4f748fc21aef695), commit
  `54fc54f44782728663296940a4f748fc21aef695` (2024-04-26). We inspected
  `BanditQ_bandit_expts.m` and `log_opt.m`, not the full-information script.
- [Putta and Agrawal, ALT 2022](https://proceedings.mlr.press/v167/putta22a/putta22a.pdf), Algorithm 1, for BanditQ's adaptive FTRL subroutine.
- [Slivkins, Sankararaman and Foster, COLT 2023](https://proceedings.mlr.press/v195/foster23c/foster23c.pdf), Section 3, Equation (3.1), Algorithm 1, Remark 7 and Theorem 9.
  This is the covering-capable LagrangeCBwLC framework, rather than the older
  packing-only LagrangeBwK with hard stopping. The public class name is retained.
  No separate author code was linked from this paper or the author's publication
  listing; this comparison is with its published equations.
- [Auer et al., 2002](https://www.schapire.net/papers/AuerCeFrSc01.pdf), Figure 3 and Theorem 6.3, for the primal EXP3.P learner.
- [Baudry et al., AISTATS 2024](https://proceedings.mlr.press/v238/baudry24a/baudry24a.pdf), Section 4.1 and Appendix C, for metric definitions and the historical comparison.
  Its published software link resolves to `DBaudry/Revenue_guaranteeing_bandits`.
  The downloaded `master/fairbandits/algo.py` is byte-identical to our local
  archive (SHA256 `014d70cfc8843dc80ff7800b3cd909efeef26de46d0e857ee628fc505dbd6c27`).

Author MATLAB file SHA256 values:

| File | SHA256 |
| --- | --- |
| `BanditQ_bandit_expts.m` | `327e2b129612d2cb5833f3b556425b8c602effe36fc9ba5347b2c9821150af85` |
| `log_opt.m` | `0a5b560383b3b99cc6f96fc2ecd07551f746bcd43cd216ec581926766b6d05c4` |

## BanditQ: retain the algorithm

The queues update before the surrogate reward is formed. The chosen arm's score
is `(Q_i + sqrt(T))*reward/x_i`. Exploration uses the previous round's
`gamma=min(1/2,sqrt(K/t))`; the FTRL iterate and adaptive step size use the
log-barrier regularizer. All of these agree with the author code.

There is an apparent typesetting discrepancy in Algorithm 2, line 12. Our scale
increment is

`sup_q [score @ (q-p) - Breg(q||p)/eta]`.

This agrees with the MATLAB implementation and Putta–Agrawal Algorithm 1 after
converting losses to rewards. Applying the printed outer `1/eta` to an unscaled
score inner product would change the algorithm. We retain the corroborated
equations. The runtime's bracketed KKT solver has tighter precision than the
author's Newton stopping tolerance; clipping a negative roundoff increment to
zero also remains.

The author's experiment uses rewards in [0,2]. The library retains its documented
[0,1] reward contract, and the independent tests compare updates with shared
[0,1] observations. We did not run MATLAB or reproduce its large experiment.

## LagrangeBwK: correct the covering adaptation

For target rates `lambda_i>0`, set `b=min(lambda_i)` and common budget `B=b*T`.
The resource consumption after selecting arm `a` is
`c_i=(b/lambda_i)*reward*1(a=i)`, with covering sign `sigma_i=-1`.
The time resource consumes `b` and has packing sign `+1`.
Equation (3.1) then becomes

`L(a,rho) = reward + eta * sum_i rho_i * (reward*1(a=i)/lambda_i - 1)`.

The time coordinate has zero constraint payoff. It allows unused multiplier
mass when all revenue constraints are slack. `rho` is chosen before observing
the outcome. The same round's payoff is then fed to the primal and dual learners.

The historical adaptation disagreed in four places:

| Historical behavior | Corrected default |
| --- | --- |
| Updates Hedge, then uses its new distribution for the current primal reward | Uses the pre-outcome dual distribution |
| Multiplies the constraint term by `b` without compensating the radius | Uses Equation (3.1)'s constraint scale |
| Dual simplex contains only positive revenue targets | Adds the time resource |
| Divides by a sum of reciprocal targets and can pass negative gains to EXP3.P | Uses a fixed affine map to [0,1] for both learners |

For any dual distribution, `L` lies in
`[-eta, 1 + eta*(1/b-1)]`. We feed `(L+eta)/(1+eta/b)` to EXP3.P and the
corresponding full vector to Hedge. The implementation evaluates this with
`b/lambda_i` ratios to remain finite for very small targets. Full resource
feedback is available from the selected arm's outcome; the dual update needs
no additional inverse-propensity weighting. The primal estimate does divide by
the sampling probability.

The paper specifies a framework with regret bounds, not a unique set of finite
constants. The default radius is `max(1,sqrt(B/R))`, with the explicit proxy
`R=sqrt(K*T*log(d*T/delta))` and `d=number_of_positive_targets+1`.
This follows Theorem 9's budget-dependent scaling with a unit proxy constant;
it is not a calibrated finite-sample certificate. EXP3.P uses the published
gamma/alpha formulas with default `delta=1/max(2,T)`; Hedge uses
`sqrt(8*log(d)/T)` on normalized costs. `eta` and `delta` are explicit inputs.
With no positive target, the policy reduces to EXP3.P on the original rewards.

`LagrangeBwK(..., variant="archived")` retains the historical equations and
continues to pass the unchanged frozen allocation trace. The source inventory
now explicitly maps the old entry point to that variant.

## Evaluation and regression checks

`run_revenue` preserves the realized-revenue metrics and adds:

- `cumulative_expected_revenue`: cumulative `allocation*reference_mean` per arm;
- `expected_revenue_shortfall`: positive cumulative target deficit on each run;
- `cumulative_per_round_revenue_shortfall`: sum of positive per-round deficits;
- `cumulative_per_round_excess_regret`: sum of positive excess allocations,
  weighted by mean gaps, as in Baudry et al.'s Definition 2.

Reference means are used only by the evaluator. Positive parts and averaging
over runs do not commute. The audit driver also computes the paper's long-term
violation and excess regret by averaging first, then taking per-arm positive
parts. The existing signed feasible-oracle reward gap can be negative, so it
cannot stand in for all of these metrics.

`tests/test_revenue_papers.py` independently translates the author MATLAB's
Newton solver and optimum-value scale update, and checks 600 BanditQ updates.
The test uses tighter Newton tolerance and shared observations, without calling
the runtime simplex helper. Eight Slivkins resource-game cases check 800 updates
with explicit consumption vectors and multiplicative weights, covering time,
zero targets, one arm, affine normalization, EXP3.P's bonus, and update order.
Further tests cover parameter validation, tiny targets, metric definitions and
the comparison driver. The MATLAB reference's MIT notice is preserved.

Validation: **1,434 tests pass** under Python 3.10 with NumPy 1.26.3 and 2.2.6,
both from source and from an installed wheel outside the checkout. All 77
runtime modules in the wheel match source, and the BSD/MIT notices are included.
All 1,787 archived Context files still match their original hashes.

## Reproduce the comparisons

```bash
python experiments/revenue_audit/run.py --horizon 2000 --runs 80 --seed 42 \
  --output outputs/revenue-paper-audit-new
```

Three fixed Bernoulli problems compare archived LagrangeBwK, corrected
LagrangeBwK and unchanged BanditQ with the same seed list. One repeats the
reported BanditQ shortfall; another requires 60% allocation to the first arm,
so uniform sampling is infeasible; the third uses the AISTATS Appendix C
three-arm problem at feasibility gap 0.1. Each run saves its full numeric
trajectories, software/source hash and parameters. The checked-in
[summary](validation/revenue-paper-audit.json) contains standard errors and
paired changes. Results at one horizon cannot determine an asymptotic rate.

At 2,000 pulls × 80 seeds, the mean pathwise **expected** total shortfalls are:

| Problem | Archived LagrangeBwK | Corrected LagrangeBwK | BanditQ |
| --- | ---: | ---: | ---: |
| Reported shortfall, targets (0.05, 0.1) | 0.00 | 0.00 | 84.73 |
| Uniform infeasible, targets (0.12, 0.1) | 41.06 | 28.19 | 176.17 |
| Three arms, feasibility gap 0.1 | 0.00 | 0.03 | 14.55 |

For the uniform-infeasible problem, corrected LagrangeBwK's mean first-arm
allocation rises from 49.74% to 52.95%, toward the required 60%. Expected
shortfall falls by roughly 31%, but remains material. Realized shortfall falls
from 40.78 to 27.63. On the original shortfall problem its signed reward gap
falls from 247.62 to 242.11, with zero final target shortfall for both variants.
On the three-arm problem both variants meet the targets after averaging across
seeds; the corrected policy has a small positive mean pathwise shortfall and
larger per-round violation. Correctness does not imply uniform empirical gains.

BanditQ's original realized shortfall is still 84.98 and its expected shortfall
is 84.73. Agreement with the independent author equations rules out the tested
update discrepancies as an explanation. The finite-budget problem remains;
these runs neither fix it nor refute the algorithm's asymptotic results.
