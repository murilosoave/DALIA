# The Model

### Overview

This example fits a proportional hazards survival model with a piecewise constant baseline hazard and two fixed effects. The hazard of observation i is

    h(t | eta_i) = exp(b_k + eta_i)    for c_k < t <= c_(k+1),    eta = A x,

with cutpoints 0 = c_0 < c_1 < ... < c_(K-1) and c_K = infinity. Interval k is (c_k, c_(k+1)] and the last interval is open, so a time exactly on a cutpoint belongs to the interval that ends there and no time lies outside the intervals. exp(x_j) is the hazard ratio for a unit increase of covariate j, at any time. exp(b_k) is the baseline hazard on interval k.

The data are the times t_i and the event indicators delta_i (1 if the event was observed at t_i, 0 if the observation was right censored at t_i), one per subject, in `data.csv`.

The data consists of n = 2000 subjects with x1 ~ N(0, 1), x2 ~ Bernoulli(0.5), coefficients (0.5, -0.7), cutpoints (0, 0.5, 1, 2) and log rates b = (-0.5, 0, 0.4, 0.8). Censoring is random drop-out at rate 0.1 plus an administrative end of study at t = 4. With the seed in `generate_inputs.py`, 1706 events are observed and 14.7% of the subjects are censored. The events per interval are 389, 436, 569 and 312.

The model is fitted by splitting the follow-up of every subject into pieces, one per interval the subject lives through, and fitting the exponential baseline on the pieces. The interval levels b_k are an ordinary term of the linear predictor, here a regression on interval indicators. This is what R-INLA's `inla.coxph` does.

The latent field has dimension 6: the two fixed effects and b_0, ..., b_3, all with an independent Gaussian prior with precision 0.001. The model has no hyperparameters, so `results["theta"]` is empty.

### The split, and why the exponential baseline is the likelihood

The follow-up of subject i is split into one piece for each interval k with c_k < t_i:

    exposure_ik = min(t_i, c_(k+1)) - c_k          (time spent in interval k, > 0)
    d_ik        = delta_i if c_k < t_i <= c_(k+1), else 0
    eta_ik      = eta_i + b_k

The survival log-likelihood of subject i is exactly

    sum_k [ d_ik * eta_ik - exposure_ik * exp(eta_ik) ]

which is the log-likelihood of the exponential model (baseline `exponential`, log h0 = 0 and H0(t) = t) applied to the pieces, with the exposure in the place of the time. So `y.npy` holds the exposures, `event.npy` the d_ik, and the likelihood is `prop_hazards_survival` with the `exponential` baseline.

The Poisson log-likelihood of d_ik ~ Poisson(exposure_ik * exp(eta_ik)) is the same expression plus the constant sum d_ik * log(exposure_ik). The posterior is the same. The log marginal likelihood of a Poisson fit is the survival one plus that constant.

### Preparing the inputs

`dalia.utils.survival.split_follow_up` does the split in the script that prepares the inputs. It takes and returns numpy arrays.

```python
from dalia.utils.survival import split_follow_up

split = split_follow_up(t, event, cutpoints=[0.0, 0.5, 1.0, 2.0])   # or n_intervals=K
# split.row       subject of each piece
# split.interval  interval of each piece
# split.exposure  time spent in the interval      -> y.npy
# split.event     event indicator of the piece    -> event.npy
# split.cutpoints the cutpoints that were used

a_covariates = X[split.row]                         # one row per piece
a_baseline = np.eye(len(split.cutpoints))[split.interval]   # interval indicators
```

The intervals can be given in two ways, exactly one of which must be set:

- `cutpoints`: the start of each interval. The values are finite, strictly increasing and the first is 0. The number of intervals is `len(cutpoints)`.
- `n_intervals = K`: K intervals of equal width on (0, max(t)], `cutpoints = linspace(0, max(t), K + 1)[:-1]`. The cutpoints that were used are in `split.cutpoints`.

The pieces are ordered by subject, then by interval. On this data the split gives 4943 pieces.

The model is then the exponential survival model on the pieces, with two regression submodels:

```python
from dalia.configs import models_config
from dalia.models import SurvivalModel

covariates = RegressionSubModel(...)   # inputs_covariates, n_fixed_effects 2
baseline = RegressionSubModel(...)     # inputs_baseline, n_fixed_effects K
survival_dict = {
    "type": "survival",
    "model": "exponential",               # the inputs are split already
    "input_dir": "...",                   # event.npy
}
model = SurvivalModel(
    submodels=[covariates, baseline],
    survival_model_config=models_config.parse_config(survival_dict),
)
```

`event.npy` is read from the `input_dir` of the survival model and `y.npy` from the parent directory of the `input_dir` of the first submodel. In this example both are the example directory. The latent field follows the order of the submodels: `results["x"]` holds (x1, x2, b_0, ..., b_3), so the baseline hazard of interval k is `exp(results["x"][2 + k])`. `results["marginal_variances_latent"]` has the same layout.

### Letting the model do the split

With `"model": "piecewise_constant"`, `SurvivalModel` does the split when the model is built, so the inputs stay at one row per subject:

- `y.npy` holds the survival times and `event.npy` the event indicators of the subjects.
- The design matrices of the covariates have one row per subject.
- The submodel of the interval levels is described in the config, as `baseline_submodel`, and the model builds it with one level per interval.

```python
covariates = RegressionSubModel(...)   # subjects/inputs_covariates, n_fixed_effects 2
survival_dict = {
    "type": "survival",
    "model": "piecewise_constant",
    "cutpoints": [0.0, 0.5, 1.0, 2.0],    # or "n_intervals": K
    "input_dir": "subjects",              # event.npy
    "baseline_submodel": {"type": "regression", "fixed_effects_prior_precision": 0.001},
}
model = SurvivalModel(
    submodels=[covariates],
    survival_model_config=models_config.parse_config(survival_dict),
)
```

`baseline_submodel` is the config dict of a submodel without `input_dir`. The types are:

| `type` | Interval levels |
| --- | --- |
| `regression` | free, each with the prior `N(0, 1 / fixed_effects_prior_precision)` |
| `ar1`, `ar2` | autoregressive process over the intervals |
| `rw1`, `rw2` | random walk on the starts of the intervals, as in `inla.coxph` of R-INLA |

The hyperparameters and their priors are written as in any submodel config, for example `{"type": "rw1", "tau": 3.0, "ph_tau": {...}}`. The submodel is placed before the ones in `submodels`, so the latent field here is (b_0, ..., b_3, x1, x2), and it is kept in `model.baseline_submodel`. As in `Model`, a spatio-temporal submodel is moved to the front.

The model calls `split_follow_up`, takes the rows `split.row` of the covariate designs and the rows `split.interval` of the design of the levels, and fits the exponential baseline on the pieces. The fit is the same as the one of `run.py`. The pieces are in `model.follow_up_split`.

Two things to know about the smoothed levels:

- The random walks are intrinsic and declare their constraints on the levels. The sum of the levels is zero, so the covariates need an intercept column. With `rw2` the levels also have no linear trend along the starts of the intervals, so a baseline with a trend needs that trend as a term of its own.
- A random walk uses the starts of the intervals as locations, so `tau` is the precision of the increments over one unit of time and intervals of different widths are taken into account.

For a design over the intervals that is not the identity, the submodel is written by hand, with one row per interval in its design matrix, listed in `submodels` and given as the `baseline_submodel` argument in the place of the config entry:

```python
baseline = AR1SubModel(...)            # a.npz with one row per interval
model = SurvivalModel(
    submodels=[covariates, baseline],
    baseline_submodel=baseline,
    survival_model_config=models_config.parse_config(survival_dict),  # without baseline_submodel
)
```

The design matrices of the submodels are replaced by the ones with one row per piece, so a submodel cannot be given to a second model. `model` selects the baseline hazard. With `exponential`, `weibull` or `gompertz` the model does not split the follow-up and takes no `baseline_submodel`, and the settings of the baseline (for example `alpha` and `ph_alpha` of `weibull`) are written in the same dict. Covariates that change between the intervals need the pieces written by hand, as in the section above.

### Scripts

`generate_inputs.py` simulates the data and writes `data.csv` (one row per subject), then splits the follow-up with `split_follow_up` and writes the exposures `y.npy`, the event indicators of the pieces `event.npy`, the covariate design `inputs_covariates/a.npz` with the columns (x1, x2) and the interval design `inputs_baseline/a.npz` with one indicator column per interval. For `SurvivalModel` it writes the inputs with one row per subject to `subjects/`: the times `y.npy`, the event indicators `event.npy`, the covariates `inputs_covariates/a.npz` and the identity over the intervals `inputs_baseline/a.npz`, which is only needed for a submodel of the levels written by hand. It also computes the reference solution without DALIA: its own split of the follow-up in a plain loop, and a Newton iteration for the mode of the latent parameters. The reference values are written to `reference_outputs/`. The script needs DALIA for `split_follow_up`.

`run.py` builds a `SurvivalModel` with `"model": "exponential"` from two `RegressionSubModel`s on the inputs split beforehand, runs DALIA with a dense solver and prints the estimates next to the reference, the hazard ratios, and the baseline hazard next to the true rates.

`run_survival_model.py` fits the same model with `"model": "piecewise_constant"` and a `regression` `baseline_submodel` from the inputs in `subjects/`, which have one row per subject, and prints the estimates next to the same reference.

### Usage

```bash
python generate_inputs.py
python run.py
python run_survival_model.py
```

The scripts resolve paths relative to their own location, so they can be executed from any directory. The generated files are part of the example, so `run.py` and `run_survival_model.py` also work on their own.

### Reference values

| | mode | standard deviation |
| --- | --- | --- |
| x1 | 0.506020 | 0.025597 |
| x2 | -0.754419 | 0.050370 |
| b_0 | -0.576152 | 0.053998 |
| b_1 | -0.010506 | 0.051883 |
| b_2 | 0.421054 | 0.048840 |
| b_3 | 0.790648 | 0.067633 |

DALIA reproduces the modes to 7.1e-12 and the standard deviations to 1.8e-13 (norms of the differences, dense solver, on numpy and on cupy). `run_survival_model.py` gives the same two numbers. The hazard ratios are 1.6587 for x1 and 0.4703 for x2. The baseline hazard exp(b_k) is 0.5621, 0.9895, 1.5236 and 2.2048 on the four intervals, against the true rates 0.6065, 1.0000, 1.4918 and 2.2255.

### Smoothed baseline

The interval levels do not have to be a regression term. A Brainiac submodel does not work here: placed first, it replaces the likelihood of the model by its own. Giving the interval design to an AR(1) submodel smooths the levels over the intervals. The covariate design then needs an intercept column: an AR(1) has mean zero, so it cannot carry the overall level that the free interval levels carried.

The script below, placed in this folder, fits the smoothed model. It writes the covariate design with the intercept column, (intercept, x1, x2), to its own folder `inputs_covariates_intercept/`. `inputs_covariates/` stays as it is, so `run.py` still works afterwards.

```python
import os

import numpy as np
import scipy.sparse as sparse

from dalia.configs import dalia_config, models_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.models import SurvivalModel
from dalia.submodels import AR1SubModel, RegressionSubModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# (intercept, x1, x2), one row per piece, in a separate folder
a_covariates = sparse.load_npz(f"{BASE_DIR}/inputs_covariates/a.npz")
a_intercept = sparse.hstack([np.ones((a_covariates.shape[0], 1)), a_covariates])
os.makedirs(f"{BASE_DIR}/inputs_covariates_intercept", exist_ok=True)
sparse.save_npz(f"{BASE_DIR}/inputs_covariates_intercept/a.npz", a_intercept.tocsr())

baseline = AR1SubModel(
    config=submodels_config.parse_config(
        {
            "type": "ar1",
            "input_dir": f"{BASE_DIR}/inputs_baseline",
            "phi": 0.5,
            "ph_phi": {"type": "beta", "alpha": 5.0, "beta": 1.0},
            "tau": 3,
            "ph_tau": {"type": "gamma", "alpha": 3.0, "beta": 0.5},
        }
    )
)
covariates = RegressionSubModel(
    config=submodels_config.parse_config(
        {
            "type": "regression",
            "input_dir": f"{BASE_DIR}/inputs_covariates_intercept",
            "n_fixed_effects": 3,
            "fixed_effects_prior_precision": 0.001,
        }
    )
)
model = SurvivalModel(
    submodels=[baseline, covariates],
    survival_model_config=models_config.parse_config(
        {"type": "survival", "model": "exponential", "input_dir": f"{BASE_DIR}"}
    ),
)
dalia = DALIA(
    model=model,
    config=dalia_config.parse_config(
        {
            "solver": {"type": "dense"},
            "minimize": {"gtol": 1e-6},
            "inner_iteration_max_iter": 50,
            "eps_inner_iteration": 1e-9,
            "simulation_dir": f"{BASE_DIR}",
        }
    ),
)
results = dalia.run()
```

The latent field is then (u_0, ..., u_3, intercept, x1, x2) and theta = (phi, tau). On the data of this example, with the DALIA settings of `run.py`, the fit converged with phi = 0.857 and tau = 1.979. The levels intercept + u_k are -0.566, -0.013, 0.419 and 0.778, at most 0.013 from the unsmoothed b_k of the reference. The coefficients are 0.504 and -0.751, at most 0.0033 from the reference. The results were the same on numpy and on cupy. Only the modes were compared. The standard deviations of a model with hyperparameters are not validated here.

### Numerical notes

DALIA does not check the modelling choices in the first two items.

- Free interval levels are the intercepts. If the covariate design also has an intercept column, the likelihood cannot separate it from the b_k and only the priors do. The intercept and the b_k then get large standard deviations, and the estimates depend on the priors. This example has no intercept. With a smoothed baseline the intercept is needed, see above.
- Every interval should have events. An interval that subjects reach but where no event happens still has exposure, so the mode of its b_k is far below zero and is held by the prior. An interval that no subject reaches has no pieces, and its b_k stays at its prior. Choose the cutpoints so that every interval has events. With `n_intervals` the intervals have equal width, and the late ones are the ones with few subjects at risk.
- Small times can make the fit fail. The inner Newton iteration in `dalia.py` starts from a hazard of 1 per unit of time, and can fail when the hazard per unit of time is far above 1. On the data of this example, with the times and the cutpoints multiplied by a constant (dense solver, `inner_iteration_max_iter = 50`), the fit was tried with the constants 1e12, 1e9, 1e6, 1e3, 10, 1, 0.3, 0.1, 0.05, 0.045, 0.04, 0.0375, 0.035, 0.03 and 0.01. It converged for the eleven constants from 1e12 down to 0.04 and matched the Newton reference in the mode to 3.2e-11 or better at each of them. The smallest constant that converged was 0.04 (median time 0.041, largest baseline hazard 55 per unit of time). It failed for 0.0375, 0.035, 0.03 and 0.01, the largest of these being 0.0375 (median time 0.038), always with `ValueError: Inner iteration did not converge after 51 iterations.`. None of the large constants failed. If the fit fails this way, express the times in a smaller unit, so that the hazard per unit of time is not far above 1.
- The model has one observation per piece, and `print(model)` reports the number of pieces as the number of observations (4943 here).
- Every design matrix needs one row per piece. A design matrix left at one row per subject (`X` instead of `X[split.row]`) raises `ValueError: The design matrices of the submodels have different numbers of rows: [2000, 4943].` when the model is built. A `y.npy` left at one row per subject raises `ValueError: The design matrices have 4943 rows but y has 2000 observations.`
- The model is validated with the `dense` and `scipy` solvers, in the unit tests. No structured solver is involved, since the example has no spatio-temporal submodel.

### References

- T. R. Holford (1980), The analysis of rates and of survivorship using log-linear models, *Biometrics* 36, 299-305.
- N. Laird and D. Olivier (1981), Covariance analysis of censored survival data using log-linear analysis techniques, *Journal of the American Statistical Association* 76, 231-240.
- M. Friedman (1982), Piecewise exponential models for survival data with covariates, *Annals of Statistics* 10, 101-113.
- S. Martino, R. Akerkar and H. Rue (2011), [Approximate Bayesian inference for survival models](https://ideas.repec.org/a/bla/scjsta/v38y2011i3p514-528.html), *Scandinavian Journal of Statistics* 38(3), 514-528. The `inla.coxph` approach, which fits the split data as a Poisson model.
