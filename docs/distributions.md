# Reward distributions

All reward laws implement `mean`, `variance`, `support`, and
`sample(rng,size=None)`. Sampling one value returns a scalar; sampling n values
returns a float NumPy array. Laws own no random generator. Both NumPy and SciPy
draws use the supplied `Generator`.

| Law | Parameters / interpretation | Support |
| --- | --- | --- |
| `Bernoulli(p)` | Success probability p | {0,1} |
| `Rademacher(mean=0)` | P(+1)=(1+mean)/2 | {-1,1} |
| `Beta(alpha,beta)` | Positive shape parameters | [0,1] |
| `Gaussian(mean,std=1)` | Standard deviation, not variance | Real line |
| `LogNormal(log_mean=0,log_std=1)` | Normal parameters of log(X) | Positive real line |
| `FiniteSupport(values,probabilities=None)` | Categorical scalar rewards; uniform if omitted | Specified values with positive mass |
| `Empirical(observations)` | Uniform over supplied observations, retaining multiplicities | Observed values |
| `Dirac(value=0)` | Constant reward | {value} |
| `Exponential(scale=1)` | scale is the mean, reciprocal of rate | [0,infinity) |
| `NegativeExponential(scale=1)` | Negative exponential, mean=-scale | (-infinity,0] |
| `Poisson(rate=1)` | Nonnegative event rate | Nonnegative integers |
| `Pareto(shape,scale=1)` | Type I: scale*(1+NumPy pareto(shape)) | [scale,infinity) |
| `Lomax(shape,scale=1)` | scale*NumPy pareto(shape) | [0,infinity) |
| `Uniform(lower=0,upper=1)` | Finite lower < upper | [lower,upper] |
| `TruncatedGaussian(loc=0,scale=1,lower=0,upper=1)` | Gaussian conditioned to lie in the interval | Configured interval |
| `ClippedGaussian(loc=0,scale=1,lower=0,upper=1)` | Clip Gaussian samples; atoms at finite endpoints | Configured interval |
| `GeneralizedNormal(shape=2,loc=0,scale=1)` | SciPy generalized-normal parameterization | Real line |
| `AsymmetricLaplace(asymmetry=1,loc=0,scale=1)` | SciPy asymmetric-Laplace parameterization | Real line |
| `Mixture(components,weights=None)` | Arbitrary component reward laws; uniform weights by default | Union envelope |
| `GaussianMixture(means,stds,weights=None)` | Gaussian components with standard deviations | Real line |
| `GaussianParetoTail(loc=0,scale=1,breakpoint=2,shape=3)` | Density-continuous splice: conditional Gaussian body and Type I Pareto tail | Real line |
| `GaussianExponentialTail(loc=0,scale=1,breakpoint=2,tail_scale=1)` | Density-continuous Gaussian / shifted exponential splice | Real line |

Support reports interval endpoints, not a claim that a discrete law is
continuous. Moments describe the actual sampling law. Mixture variance includes
both within-component and between-component variation. Clipped and truncated
Gaussian moments account for the operation instead of reporting the underlying
Gaussian variance.

Pareto and Lomax can have infinite moments: their means require shape > 1 and
variances require shape > 2. A law may be sampled independently even with an
infinite mean, but `StationaryBandit` rejects non-finite means because stationary
mean pseudo-regret would be undefined. Infinite variance with a finite mean is
allowed; choosing a suitable policy assumption remains explicit.

## Legacy mappings and corrections

The catalogue covers the reward types in the archived `arms.py` files,
including the CVaR and misspecification experiments.

| Historical name | Maintained equivalent |
| --- | --- |
| ArmBernoulli, ArmRademacher, ArmBeta, ArmGaussian | Bernoulli, Rademacher, Beta, Gaussian |
| ArmLogGaussian | LogNormal; fixes the unsupported keyword in the old constructor |
| ArmMultinomial / ArmFinite | FiniteSupport, a scalar categorical reward law |
| ArmEmpirical, ArmDirac / dirac | Empirical, Dirac |
| ArmExponential / ArmNegativeExponential | Exponential / NegativeExponential |
| ArmPoisson | Poisson |
| ArmPareto in ultimate_npts / unified_MED_TS | **Lomax** matches the sampled law; the old reported mean was a Type I Pareto mean |
| ArmPareto in mab, with parameter C | Pareto(shape=alpha,scale=C**(1/alpha)) |
| ArmTG | ClippedGaussian; despite creating a truncnorm object, the source samples and clips a Gaussian |
| ArmBimodTG | `clipped_gaussian_mixture(means,stds,weights)` |
| ArmRTG | `ClippedGaussian(loc,scale,lower=-inf,upper=0)`; its true mean is generally not zero |
| ArmCBTG | `conditioned_gaussian_mixture(means,stds,weights)` |
| ArmGaussianMixture / ArmMixture | GaussianMixture / Mixture; corrected moments and explicit RNG |
| ArmGenNorm | GeneralizedNormal; actual finite mean and variance |
| ArmGaussianMisspecifiedLaplace | AsymmetricLaplace when enabled; Gaussian when disabled |

`conditioned_gaussian_mixture` reproduces rejection sampling of the whole
mixture: component weights change in proportion to their acceptance
probabilities. It is different from mixing individually truncated laws with
the original weights. `clipped_gaussian_mixture` reproduces a mixture of clipped
Gaussian draws and includes the endpoint atoms.

The old Gaussian/Pareto and Gaussian/exponential misspecification classes
describe a splice but actually sample an **untruncated mixture**, with incorrect
declared moments. The new `GaussianParetoTail` and `GaussianExponentialTail`
implement their stated tail replacement with normalized, density-continuous
splices. They are intentional corrections, not identical samplers.

To recreate the old sampled contamination law explicitly, use `Mixture` with
an ordinary `Gaussian` and `Lomax` or `Exponential`. For the Pareto case, with
z=(breakpoint-loc)/scale, the old component weights are proportional to
`[Phi(z), breakpoint/shape * phi(z)/scale]`; for the exponential case they are
proportional to `[Phi(z), tail_scale/scale * phi(z)/scale]`. These correspond to
the archived implementations' formulas; the mixture's reported moments now
match its sampling law. Use positive parameters and explicit normalization.

The distribution catalogue is separate from the policy catalogue. Making a
CVaR reward law available does not implement CVaR regret or turn a mean-reward
policy into a CVaR policy.
