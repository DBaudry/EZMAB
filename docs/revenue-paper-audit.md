# Revenue policies: equations and validation

This guide describes BanditQ and the noncontextual covering-constraint
specialization of LagrangeCBwLC exposed as `LagrangeBwK`. Paper attribution is
centralized in the bibliography: [BanditQ](references.md#banditq2024),
[scale-free FTRL](references.md#scalefree2022),
[LagrangeCBwLC](references.md#lagrange2023),
[EXP3.P](references.md#exp32002), and
[per-arm revenue constraints](references.md#revenue2024).

## BanditQ

Queues update before surrogate rewards are formed. The selected arm's score is
`(Q_i+sqrt(T))*reward/x_i`. Exploration uses
`gamma=min(1/2,sqrt(K/t))`; the FTRL iterate and adaptive step size use the
log-barrier regularizer. The scale increment is

`sup_q [score @ (q-p) - Breg(q||p)/eta]`.

This is the reward-form adaptive FTRL update. It differs from applying an outer
`1/eta` to an unscaled score inner product. The runtime solves the simplex KKT
condition with a bracketed solver and clips negative roundoff in the scale
increment to zero. Library rewards have known support [0,1] and `V=sqrt(T)`.
The algorithm targets long-term constraints; it does not promise to meet every
per-round target or every finite-horizon target.

## LagrangeBwK

For positive target rates `lambda_i`, set `b=min(lambda_i)` and common budget
`B=b*T`. After selecting arm `a`, revenue-resource consumption is
`c_i=(b/lambda_i)*reward*1(a=i)`, with covering sign `sigma_i=-1`.
An extra time resource consumes `b` and has packing sign `+1`.
The Lagrangian is

`L(a,rho) = reward + eta * sum_i rho_i * (reward*1(a=i)/lambda_i-1)`.

The time coordinate has zero constraint payoff, allowing unused multiplier mass
when revenue constraints are slack. The dual distribution `rho` is chosen before
observing the outcome. Both learners receive that round's payoff afterward.

For any dual distribution, `L` lies in `[-eta,1+eta*(1/b-1)]`. A fixed affine map
`(L+eta)/(1+eta/b)` feeds valid [0,1] gains to primal EXP3.P and costs to dual
Hedge. The calculation uses `b/lambda_i` ratios for stability with tiny targets.
The primal estimate divides by the action probability. The dual has full resource
feedback and needs no inverse-propensity weighting.

The default radius is `max(1,sqrt(B/R))`, using proxy
`R=sqrt(K*T*log(d*T/delta))` and `d=number_of_positive_targets+1`.
This is a budget-dependent tuning rule, not a calibrated finite-sample certificate.
EXP3.P uses `delta=1/max(2,T)` by default; Hedge uses
`sqrt(8*log(d)/T)` on normalized costs. `eta` and `delta` are explicit inputs.
With no positive target, the policy reduces to EXP3.P on the observed rewards.

The comparison option `variant="archived"` uses a different game: it omits the
time resource, updates the dual before forming the current primal payoff,
rescales constraint terms, and uses a normalization that can pass negative
payoffs to EXP3.P. Its name is retained for API compatibility. It has its own
fixed allocation regression case and is separate from the default normalized
covering update.

## Metrics and independent checks

`run_revenue` records realized revenue and the following expected metrics:

- `cumulative_expected_revenue`: cumulative `allocation*reference_mean` per arm;
- `expected_revenue_shortfall`: positive cumulative target deficit on each run;
- `cumulative_per_round_revenue_shortfall`: sum of positive per-round deficits;
- `cumulative_per_round_excess_regret`: positive excess allocations weighted by
  mean gaps.

Reference means belong only to evaluation. Positive parts and averaging over
runs do not commute. The comparison driver reports long-term violations and
excess regret by averaging first, then taking per-arm positive parts. A signed
feasible-oracle reward gap can be negative and cannot replace these metrics.

[Independent update tests](../tests/test_revenue_papers.py) check 600 BanditQ
updates with a separate Newton solver and optimum-value scale calculation.
Eight resource-game cases check 800 LagrangeBwK updates using explicit resource
vectors and multiplicative weights. Cases cover time, zero targets, one arm,
affine normalization, EXP3.P's bonus and update order. Further tests cover tiny
targets, parameter validation, metric definitions and comparison execution.
All reference equations, reward inputs and expected traces are included in the
repository. The independent Newton/FTRL reference retains its MIT license notice.

## Run the comparison

```bash
python experiments/validation/revenue_audit/run.py --horizon 2000 --runs 80 --seed 42 \
  --output outputs/revenue-comparison
```

Three Bernoulli problems compare both LagrangeBwK update variants and BanditQ.
Each run writes numeric trajectories, software versions, implementation hash,
parameters and standard errors. The [saved summary](validation/revenue-paper-audit.json)
is a standalone record of a 2,000-pull, 80-seed comparison.

| Problem | Unscaled LagrangeBwK | Default LagrangeBwK | BanditQ |
| --- | ---: | ---: | ---: |
| Targets (0.05, 0.1) | 0.00 | 0.00 | 84.73 |
| Targets (0.12, 0.1), uniform allocation infeasible | 41.06 | 28.19 | 176.17 |
| Three arms, feasibility gap 0.1 | 0.00 | 0.03 | 14.55 |

Values are mean pathwise expected total shortfalls. On the second problem the
default LagrangeBwK allocates about 52.95% to the first arm, below the required
60%, despite reducing shortfall relative to the unscaled game. BanditQ's first
problem has realized shortfall about 84.98 and expected shortfall about 84.73.
Agreement with independent update equations does not eliminate finite-budget
shortfalls or establish uniform performance across problems.
