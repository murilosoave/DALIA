import numpy as np
import pytest

from dalia import xp
from dalia.configs.likelihood_config import (
    BASELINE_CONFIGS,
    ExponentialBaselineConfig,
    GompertzBaselineConfig,
    WeibullBaselineConfig,
)
from dalia.likelihoods.survival_baselines import (
    BASELINES,
    ExponentialBaseline,
    GompertzBaseline,
    SurvivalBaseline,
    WeibullBaseline,
)
from dalia.configs.priorhyperparameters_config import PriorHyperparametersConfig
from dalia.core.prior_hyperparameters import PriorHyperparameters
from dalia.prior_hyperparameters import (
    PRIOR_HYPERPARAMETERS,
    BetaPriorHyperparameters,
    GammaPriorHyperparameters,
    GaussianPriorHyperparameters,
    InverseGammaPriorHyperparameters,
)
from dalia.utils import get_host


def test_registries_have_the_same_keys():
    assert set(BASELINES) == set(BASELINE_CONFIGS)
    assert all(issubclass(cls, SurvivalBaseline) for cls in BASELINES.values())


def test_exponential_baseline():
    baseline = BASELINES["exponential"](ExponentialBaselineConfig(type="exponential"))
    assert isinstance(baseline, ExponentialBaseline)
    t = xp.asarray([0.5, 1.0, 7.25])
    theta = xp.array([])
    log_h0 = baseline.log_hazard(t, theta)
    H0 = baseline.cumulative_hazard(t, theta)
    assert isinstance(log_h0, xp.ndarray) and isinstance(H0, xp.ndarray)
    np.testing.assert_array_equal(get_host(log_h0), np.zeros(3))
    np.testing.assert_array_equal(get_host(H0), np.array([0.5, 1.0, 7.25]))


def _weibull_config():
    return WeibullBaselineConfig(
        type="weibull", ph_alpha={"type": "gamma", "alpha": 2.0, "beta": 1.0}
    )


def test_weibull_baseline():
    baseline = BASELINES["weibull"](_weibull_config())
    assert isinstance(baseline, WeibullBaseline)
    t_host = np.array([0.5, 1.0, 7.25])
    t, theta = xp.asarray(t_host), xp.asarray([1.7])
    log_h0 = baseline.log_hazard(t, theta)
    H0 = baseline.cumulative_hazard(t, theta)
    assert isinstance(log_h0, xp.ndarray) and isinstance(H0, xp.ndarray)
    np.testing.assert_allclose(
        get_host(log_h0), np.log(1.7) + 0.7 * np.log(t_host), rtol=1e-14
    )
    np.testing.assert_allclose(get_host(H0), t_host**1.7, rtol=1e-14)


def test_weibull_with_alpha_one_is_the_exponential_baseline():
    weibull = BASELINES["weibull"](_weibull_config())
    exponential = BASELINES["exponential"](ExponentialBaselineConfig(type="exponential"))
    t = xp.asarray([0.5, 1.0, 7.25])
    one, empty = xp.asarray([1.0]), xp.array([])
    np.testing.assert_allclose(
        get_host(weibull.log_hazard(t, one)),
        get_host(exponential.log_hazard(t, empty)),
        atol=1e-15,
    )
    np.testing.assert_allclose(
        get_host(weibull.cumulative_hazard(t, one)),
        get_host(exponential.cumulative_hazard(t, empty)),
        rtol=1e-15,
    )


def test_baselines_own_the_priors_of_their_hyperparameters():
    exponential = BASELINES["exponential"](ExponentialBaselineConfig(type="exponential"))
    assert exponential.prior_hyperparameters == []
    (prior,) = BASELINES["weibull"](_weibull_config()).prior_hyperparameters
    assert isinstance(prior, GammaPriorHyperparameters)
    assert (prior.alpha, prior.beta) == (2.0, 1.0)


@pytest.mark.parametrize(
    "ph_alpha, prior_class",
    [
        ({"type": "gamma", "alpha": 2.0, "beta": 1.0}, GammaPriorHyperparameters),
        (
            {"type": "inverse_gamma", "alpha": 2.0, "beta": 1.0},
            InverseGammaPriorHyperparameters,
        ),
        (
            {"type": "beta", "alpha": 2.0, "beta": 2.0, "support": [0.0, 5.0]},
            BetaPriorHyperparameters,
        ),
        ({"type": "gaussian", "mean": 1.0, "precision": 1.0}, GaussianPriorHyperparameters),
    ],
)
def test_weibull_builds_the_prior_the_user_configured(ph_alpha, prior_class):
    config = WeibullBaselineConfig(type="weibull", ph_alpha=ph_alpha)
    (prior,) = BASELINES["weibull"](config).prior_hyperparameters
    assert type(prior) is prior_class
    assert prior.config is config.ph_alpha


def test_weibull_uses_whatever_prior_class_is_registered(monkeypatch):
    """The baseline knows no prior type: a newly registered one works as is."""

    class NewPriorConfig(PriorHyperparametersConfig):
        pass

    class NewPrior(PriorHyperparameters):
        def rescale_hyperparameters_to_internal(self, theta, direction):
            return super().rescale_hyperparameters_to_internal(theta, direction)

        def evaluate_log_prior(self, theta, **kwargs):
            return 0.0

    monkeypatch.setitem(PRIOR_HYPERPARAMETERS, NewPriorConfig, NewPrior)

    config = WeibullBaselineConfig(type="weibull", ph_alpha=NewPriorConfig())
    (prior,) = BASELINES["weibull"](config).prior_hyperparameters
    assert type(prior) is NewPrior


def _gompertz_config(**overrides):
    config = {
        "type": "gompertz",
        "ph_theta": {"type": "gaussian", "mean": 0.0, "precision": 1.0},
    }
    config.update(overrides)
    return GompertzBaselineConfig(**config)


def test_gompertz_baseline():
    """R-INLA's gompertzsurv: h0(t) = exp(alpha * t), alpha = exp(0.1 * theta)."""
    baseline = BASELINES["gompertz"](_gompertz_config())
    assert isinstance(baseline, GompertzBaseline)
    t_host = np.array([0.5, 1.0, 7.25])
    theta_host = -3.0
    alpha = np.exp(0.1 * theta_host)
    t, theta = xp.asarray(t_host), xp.asarray([theta_host])
    log_h0 = baseline.log_hazard(t, theta)
    H0 = baseline.cumulative_hazard(t, theta)
    assert isinstance(log_h0, xp.ndarray) and isinstance(H0, xp.ndarray)
    np.testing.assert_allclose(get_host(log_h0), alpha * t_host, rtol=1e-14)
    np.testing.assert_allclose(
        get_host(H0), (np.exp(alpha * t_host) - 1.0) / alpha, rtol=1e-13
    )


def test_gompertz_cumulative_hazard_is_the_integral_of_the_hazard():
    baseline = BASELINES["gompertz"](_gompertz_config())
    theta = xp.asarray([2.0])
    grid = np.linspace(0.0, 3.0, 200001)
    hazard = np.exp(get_host(baseline.log_hazard(xp.asarray(grid), theta)))
    integral = np.sum(0.5 * (hazard[1:] + hazard[:-1]) * np.diff(grid))
    H0 = get_host(baseline.cumulative_hazard(xp.asarray([3.0]), theta))
    np.testing.assert_allclose(H0, [integral], rtol=1e-9)


def test_gompertz_tends_to_the_exponential_baseline_as_alpha_goes_to_zero():
    """theta = -400 is alpha = 4e-18: exp(alpha * t) - 1 must not cancel to 0."""
    baseline = BASELINES["gompertz"](_gompertz_config())
    t_host = np.array([0.5, 1.0, 7.25])
    t, theta = xp.asarray(t_host), xp.asarray([-400.0])
    np.testing.assert_allclose(
        get_host(baseline.cumulative_hazard(t, theta)), t_host, rtol=1e-14
    )
    np.testing.assert_allclose(
        get_host(baseline.log_hazard(t, theta)), np.zeros(3), atol=1e-15
    )


def test_gompertz_owns_the_prior_of_theta():
    config = _gompertz_config()
    (prior,) = BASELINES["gompertz"](config).prior_hyperparameters
    assert type(prior) is GaussianPriorHyperparameters
    assert prior.config is config.ph_theta
    assert (prior.mean, prior.precision) == (0.0, 1.0)
    # The Gaussian prior works on theta itself: no rescaling between DALIA's
    # external and internal scale, so theta is R-INLA's internal theta.
    assert prior.rescale_hyperparameters_to_internal(-10.0, "forward") == -10.0
