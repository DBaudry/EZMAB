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
| `NegativeExponential(scale=1,loc=0)` | Location minus an exponential draw, with mean loc − scale | (-infinity,loc] |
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

## Mixtures, clipping and tail splices

`clipped_gaussian_mixture(means,stds,weights)` mixes clipped Gaussian laws and
includes the endpoint atoms. `conditioned_gaussian_mixture` conditions a whole
Gaussian mixture on an interval: the component weights change in proportion to
their acceptance probabilities. This differs from mixing individually truncated
laws while retaining the original weights.

`GaussianParetoTail` and `GaussianExponentialTail` replace the upper tail of a
Gaussian body with a normalized, density-continuous tail. An ordinary `Mixture`
with Gaussian and Lomax/Exponential components instead describes contamination
across the whole support. These are distinct sampling laws; their means and
variances follow the selected construction.

The distribution catalogue is separate from the policy catalogue. A reward law
can be used with different objectives, while each policy's support, moment and
posterior assumptions remain explicit.
