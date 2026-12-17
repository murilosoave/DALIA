# The Model

### Overview

This example fits a proportional hazards survival model with a Weibull baseline hazard and three fixed effects (an intercept and two covariates). The hazard of observation i is

    h(t | eta_i) = alpha * t^(alpha - 1) * exp(eta_i),    eta = A x,

with cumulative hazard H(t) = t^alpha * exp(eta_i). The shape alpha > 0 decides how the hazard changes over time: it decreases for alpha < 1, is constant for alpha = 1 (the exponential model of `examples/ph_exponential`) and increases for alpha > 1. exp(x_j) is the hazard ratio for a unit increase of covariate j, at any time.

The observations are the times t_i (`y.npy`) and the event indicator delta_i (`event.npy`: 1 if the event was observed at t_i, 0 if the observation was right censored at t_i). Each observation contributes

    log p(t_i, delta_i | eta_i, alpha) = delta_i * (log(alpha) + (alpha - 1) * log(t_i) + eta_i) - t_i^alpha * exp(eta_i).

This is the parametrisation of R-INLA's `weibullsurv` likelihood with `variant = 0` (see References).

The data consists of n = 2000 subjects with x1 ~ N(0, 1), x2 ~ Bernoulli(0.5), coefficients (-1, 0.5, -0.7) and alpha = 1.5. Censoring is random drop-out at rate 0.1 plus an administrative end of study at t = 10. With the seed in `generate_inputs.py`, 1594 events are observed and 20.3% of the subjects are censored.

The latent field has dimension 3, the fixed effects, each with a weak prior precision of 0.001.

### Hyperparameter and prior

The model has one hyperparameter, theta = (alpha), the shape of the Weibull baseline, with a Gamma(2, 1) prior. The mode of that prior is alpha = 1, the exponential model.

`results["theta"]` reports alpha itself. The prior is the user's choice, set in `ph_alpha` like the priors of the submodels, and it is required. The baseline does not depend on the prior type: any prior config DALIA knows is built by `dalia.prior_hyperparameters.build_prior_hyperparameters`. It is a prior on alpha, and its type also sets the scale the optimiser works on. For the types that make sense for a positive shape:

| `type` | Parameters | Scale the optimiser works on |
| --- | --- | --- |
| `gamma` | `alpha` (shape), `beta` (rate) | log(alpha) |
| `inverse_gamma` | `alpha` (shape), `beta` (scale) | log(alpha) |
| `beta` | `alpha`, `beta`, `support` (lower, upper) | logit of the position of alpha in the support |
| `gaussian` | `mean`, `precision` | alpha itself |

Nothing checks that the prior suits alpha, so three things are up to the user. A Gaussian prior does not keep alpha positive: the optimiser works on alpha itself, and if a step reaches alpha <= 0 the likelihood is undefined and the run fails. A beta prior confines alpha to its support, so the support should lie in the positive numbers and contain the initial alpha. A `penalized_complexity` prior is accepted but DALIA has no PC formula for the Weibull shape, so it acts as a flat prior.

On this data the choice barely moves the estimate (n = 2000): alpha is 1.4913 with Gamma(2, 1), 1.4902 with InverseGamma(2, 1), 1.4918 with Beta(2, 2) on (0, 5) and 1.4911 with a Gaussian of mean 1 and precision 1. The rest of this section uses the Gamma(2, 1) prior of `run.py`.

DALIA evaluates the prior density on alpha but optimises over log(alpha), without the Jacobian of the log transform. Every prior with a non-identity scale in DALIA behaves this way (gamma, inverse gamma, beta), and it has two consequences here:

1. The reported mode of alpha is the mode of the posterior density of alpha under the Gamma(2, 1) prior.
2. The covariance and the marginal distribution of the hyperparameter (`results["cov_theta_internal"]` and the marginals derived from it) treat the same objective as a density of log(alpha). That corresponds to a proper Gamma(1, 1) prior on alpha, in general Gamma(a - 1, b) for a Gamma(a, b) prior with a > 1.

### Scripts

`generate_inputs.py` simulates the data and writes `data.csv`, the observations `y.npy`, the event indicator `event.npy` and the design matrix `inputs/a.npz`. It also computes the reference solution without DALIA: for a given alpha, a Newton iteration for the mode of the latent parameters, and around it a one-dimensional maximisation over log(alpha) of the Laplace approximation of the posterior of alpha. The reference values are written to `reference_outputs/`.

`run.py` builds a `dalia.models.SurvivalModel` from a `RegressionSubModel` and a survival config with `model` set to `weibull`, which selects the Weibull baseline of the `prop_hazards_survival` likelihood. The initial `alpha` and its prior `ph_alpha` are written in the same config. It runs DALIA with a dense solver and prints the estimates next to the reference.

### Usage

```bash
python generate_inputs.py
python run.py
```

Both scripts resolve paths relative to their own location, so they can be executed from any directory. The generated files are part of the example, so `run.py` also works on its own.

### Reference values

| | mode | standard deviation |
| --- | --- | --- |
| alpha | 1.491252 | 0.019253 (of log(alpha)) |
| intercept | -0.893193 | 0.034381 |
| x1 | 0.523243 | 0.026262 |
| x2 | -0.818807 | 0.050294 |

The latent mode and its standard deviations are those of the Gaussian approximation at the mode of alpha. DALIA reproduces all of them to about 1e-6 with `"minimize": {"gtol": 1e-6}`.

### Time unit

The times have to be of order 1, for example years instead of days. The latent mode moves with alpha by about -alpha * log(t), so for times far from 1 a change of alpha moves the intercept a long way and the inner iteration of DALIA fails. With this example's data multiplied by a constant, the fit works while the median time is between about 0.15 and 4.5, and fails for a median of 0.045 or of 7.5 and beyond, with errors such as "Inner iteration did not converge", "Matrix is not positive definite" or "array must not contain infs or NaNs". The exponential baseline does not have this limitation for large times.

Rescale the times in that case, for example divide them by their median. Dividing t by c shifts the intercept by alpha * log(c), so the prior of the intercept is not invariant to the rescaling. R-INLA's documentation of `weibullsurv` gives the same advice.

### Comparing with R-INLA

R-INLA fits the same model with `family = "weibullsurv"`. On this data the two tools agree to 2.5e-5 on the estimates and to 7e-7 on the standard deviations when R-INLA is given the same objective and asked for the same summary, which takes three settings:

1. `control.family = list(variant = 0, ...)`, the proportional hazards form used here.
2. The prior as an expression on R-INLA's internal scale. R-INLA's internal hyperparameter is theta with alpha = exp(0.1 * theta). DALIA's Gamma(2, 1) on alpha, without the Jacobian, is

       "expression: a = exp(0.1 * theta); return(log(a) - a);"

3. `control.inla = list(int.strategy = "eb", control.vb = list(enable = FALSE))`. DALIA reports the latent mode and standard deviations at the mode of alpha. By default R-INLA integrates over alpha, which widens the standard deviations, and corrects the mean of the latent field.

The value of alpha to compare is `exp(0.1 * fit$mode$theta[1])`, not the mean or mode of R-INLA's marginal of alpha. The standard deviation of log(alpha) to compare is `0.1 * sqrt(fit$misc$cov.intern[1, 1])`.

R-INLA's default prior for alpha is the penalised complexity prior `pc.alphaw` of van Niekerk, Bakka and Rue (2021), which DALIA does not implement yet. With it R-INLA gives alpha = 1.4883 on this data, against 1.4912 here.

A complete script is in the documentation repository, `implementation/survival/weibull_ph/`.

### References

- S. Martino, R. Akerkar and H. Rue (2011), [Approximate Bayesian inference for survival models](https://ideas.repec.org/a/bla/scjsta/v38y2011i3p514-528.html), *Scandinavian Journal of Statistics* 38(3), 514-528. Survival models, the Weibull among them, as latent Gaussian models fitted with INLA.
- J. van Niekerk, H. Bakka and H. Rue (2021), [A principled distance-based prior for the shape of the Weibull model](https://arxiv.org/abs/2002.06519), *Statistics & Probability Letters* 174, 109098. The penalised complexity prior for alpha, with the exponential model alpha = 1 as base model.
- D. Alvares, J. van Niekerk, E. T. Krainski, H. Rue and D. Rustand (2024), [Bayesian survival analysis with INLA](https://arxiv.org/abs/2212.01900), *Statistics in Medicine*, doi:10.1002/sim.10160. Tutorial on survival models with INLA and INLAjoint.
- R-INLA, documentation of the `weibull` and `weibullsurv` likelihoods, `inla.doc("weibullsurv")`. Gives the two variants of the parametrisation, the internal scale alpha = exp(0.1 * theta) and the default prior.
- J. D. Kalbfleisch and R. L. Prentice (2002), *The Statistical Analysis of Failure Time Data*, 2nd edition, Wiley. Chapter 2 covers parametric failure time models and their regression forms.
