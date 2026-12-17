import copy

import numpy as np
import pytest
from pydantic import ValidationError

from dalia.configs import likelihood_config
from dalia.configs.likelihood_config import (
    BASELINE_CONFIGS,
    ExponentialBaselineConfig,
    GompertzBaselineConfig,
    PropHazardsSurvivalLikelihoodConfig,
    WeibullBaselineConfig,
)
from dalia.configs.priorhyperparameters_config import (
    BetaPriorHyperparametersConfig,
    GammaPriorHyperparametersConfig,
    GaussianPriorHyperparametersConfig,
    InverseGammaPriorHyperparametersConfig,
    PenalizedComplexityPriorHyperparametersConfig,
)
from dalia.utils import get_host


def _cfg(**overrides):
    cfg = {
        "type": "prop_hazards_survival",
        "baseline": {"type": "exponential"},
        "input_dir": "some/dir",
    }
    cfg.update(overrides)
    return cfg


def test_parses_exponential_baseline():
    config = likelihood_config.parse_config(_cfg())
    assert isinstance(config, PropHazardsSurvivalLikelihoodConfig)
    assert isinstance(config.baseline, ExponentialBaselineConfig)
    assert config.event == "event.npy"
    assert BASELINE_CONFIGS["exponential"] is ExponentialBaselineConfig


def test_no_hyperparameters():
    theta, keys = likelihood_config.parse_config(_cfg()).read_hyperparameters()
    assert theta.shape == (0,)
    assert keys == []


def test_parse_does_not_modify_the_dict_and_can_be_repeated():
    cfg = _cfg()
    before = copy.deepcopy(cfg)
    likelihood_config.parse_config(cfg)
    likelihood_config.parse_config(cfg)
    assert cfg == before


@pytest.mark.parametrize("baseline", [{"type": "nope"}, {}, "exponential", None])
def test_bad_baseline_is_a_value_error(baseline):
    with pytest.raises(ValueError, match="baseline"):
        likelihood_config.parse_config(_cfg(baseline=baseline))


def test_missing_baseline_is_a_value_error():
    cfg = _cfg()
    del cfg["baseline"]
    with pytest.raises(ValueError, match="baseline"):
        likelihood_config.parse_config(cfg)


@pytest.mark.parametrize(
    "extra", [{"model": "ph"}, {"y": "y.npy"}, {"baseline": {"type": "exponential", "alpha": 1.0}}]
)
def test_unknown_keys_are_rejected(extra):
    with pytest.raises(ValidationError):
        likelihood_config.parse_config(_cfg(**extra))


def test_inherited_hyperparameter_fields_are_rejected():
    with pytest.raises(ValueError, match="baseline"):
        likelihood_config.parse_config(_cfg(fix_hyperparameters=True))
    with pytest.raises(ValueError, match="baseline"):
        likelihood_config.parse_config(
            _cfg(prior_hyperparameters={"type": "gamma", "alpha": 1.0, "beta": 1.0})
        )


WEIBULL = {
    "type": "weibull",
    "alpha": 1.3,
    "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0},
}


def _weibull(**overrides):
    baseline = copy.deepcopy(WEIBULL)
    baseline.update(overrides)
    return _cfg(baseline=baseline)


def test_parses_weibull_baseline():
    config = likelihood_config.parse_config(_weibull())
    assert isinstance(config.baseline, WeibullBaselineConfig)
    assert isinstance(config.baseline.ph_alpha, GammaPriorHyperparametersConfig)
    assert (config.baseline.ph_alpha.alpha, config.baseline.ph_alpha.beta) == (2.0, 1.0)
    theta, keys = config.read_hyperparameters()
    np.testing.assert_array_equal(get_host(theta), [1.3])
    assert keys == ["alpha"]


def test_weibull_initial_alpha_defaults_to_one():
    cfg = _weibull()
    del cfg["baseline"]["alpha"]
    theta, _ = likelihood_config.parse_config(cfg).read_hyperparameters()
    np.testing.assert_array_equal(get_host(theta), [1.0])


def test_weibull_accepts_a_gamma_config_instance():
    prior = GammaPriorHyperparametersConfig(type="gamma", alpha=2.0, beta=1.0)
    assert WeibullBaselineConfig(type="weibull", ph_alpha=prior).ph_alpha is prior


def test_weibull_parse_leaves_the_nested_dicts_untouched():
    cfg = _weibull()
    before = copy.deepcopy(cfg)
    likelihood_config.parse_config(cfg)
    likelihood_config.parse_config(cfg)
    assert cfg == before


@pytest.mark.parametrize(
    "ph_alpha, config_class",
    [
        ({"type": "gamma", "alpha": 2.0, "beta": 1.0}, GammaPriorHyperparametersConfig),
        (
            {"type": "inverse_gamma", "alpha": 2.0, "beta": 1.0},
            InverseGammaPriorHyperparametersConfig,
        ),
        (
            {"type": "beta", "alpha": 2.0, "beta": 2.0, "support": [0.0, 5.0]},
            BetaPriorHyperparametersConfig,
        ),
        (
            {"type": "gaussian", "mean": 1.0, "precision": 1.0},
            GaussianPriorHyperparametersConfig,
        ),
        (
            {"type": "penalized_complexity", "alpha": 0.01, "u": 1.0},
            PenalizedComplexityPriorHyperparametersConfig,
        ),
    ],
)
def test_weibull_prior_type_is_the_users_choice(ph_alpha, config_class):
    config = likelihood_config.parse_config(_weibull(ph_alpha=ph_alpha))
    assert type(config.baseline.ph_alpha) is config_class


@pytest.mark.parametrize(
    "ph_alpha, message",
    [
        ({"alpha": 2.0, "beta": 1.0}, "Unknown prior"),
        ({"type": "nope"}, "Unknown prior"),
        ("gamma", "must be a dict"),
        (None, "must be a dict"),
    ],
)
def test_weibull_prior_must_be_a_prior_config(ph_alpha, message):
    with pytest.raises(ValueError, match=message):
        likelihood_config.parse_config(_weibull(ph_alpha=ph_alpha))


def test_weibull_prior_is_required():
    cfg = _weibull()
    del cfg["baseline"]["ph_alpha"]
    with pytest.raises(ValueError, match="ph_alpha"):
        likelihood_config.parse_config(cfg)


@pytest.mark.parametrize("alpha", [0.0, -1.0, float("nan"), float("inf")])
def test_weibull_initial_alpha_must_be_finite_and_positive(alpha):
    with pytest.raises(ValueError, match="finite and strictly positive"):
        likelihood_config.parse_config(_weibull(alpha=alpha))


def test_weibull_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        likelihood_config.parse_config(_weibull(scale=1.0))


GOMPERTZ = {
    "type": "gompertz",
    "theta": -3.0,
    "ph_theta": {"type": "gaussian", "mean": 0.0, "precision": 1.0},
}


def _gompertz(**overrides):
    baseline = copy.deepcopy(GOMPERTZ)
    baseline.update(overrides)
    return _cfg(baseline=baseline)


def test_parses_gompertz_baseline():
    config = likelihood_config.parse_config(_gompertz())
    assert isinstance(config.baseline, GompertzBaselineConfig)
    assert isinstance(config.baseline.ph_theta, GaussianPriorHyperparametersConfig)
    assert (config.baseline.ph_theta.mean, config.baseline.ph_theta.precision) == (
        0.0,
        1.0,
    )
    theta, keys = config.read_hyperparameters()
    np.testing.assert_array_equal(get_host(theta), [-3.0])
    assert keys == ["theta"]


def test_gompertz_initial_theta_defaults_to_r_inla_initial():
    cfg = _gompertz()
    del cfg["baseline"]["theta"]
    theta, _ = likelihood_config.parse_config(cfg).read_hyperparameters()
    np.testing.assert_array_equal(get_host(theta), [-10.0])


def test_gompertz_accepts_a_prior_config_instance():
    prior = GaussianPriorHyperparametersConfig(type="gaussian", mean=0.0, precision=1.0)
    assert GompertzBaselineConfig(type="gompertz", ph_theta=prior).ph_theta is prior


def test_gompertz_parse_leaves_the_nested_dicts_untouched():
    cfg = _gompertz()
    before = copy.deepcopy(cfg)
    likelihood_config.parse_config(cfg)
    likelihood_config.parse_config(cfg)
    assert cfg == before


@pytest.mark.parametrize(
    "ph_theta, message",
    [
        ({"mean": 0.0, "precision": 1.0}, "Unknown prior"),
        ({"type": "nope"}, "Unknown prior"),
        ("gaussian", "must be a dict"),
        (None, "must be a dict"),
    ],
)
def test_gompertz_prior_must_be_a_prior_config(ph_theta, message):
    with pytest.raises(ValueError, match=message):
        likelihood_config.parse_config(_gompertz(ph_theta=ph_theta))


def test_gompertz_prior_is_required():
    cfg = _gompertz()
    del cfg["baseline"]["ph_theta"]
    with pytest.raises(ValueError, match="ph_theta"):
        likelihood_config.parse_config(cfg)


@pytest.mark.parametrize("theta", [float("nan"), float("inf"), float("-inf")])
def test_gompertz_initial_theta_must_be_finite(theta):
    with pytest.raises(ValueError, match="finite"):
        likelihood_config.parse_config(_gompertz(theta=theta))


def test_gompertz_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        likelihood_config.parse_config(_gompertz(alpha=1.0))
