import copy

import pytest
from pydantic import ValidationError

from dalia.configs import likelihood_config
from dalia.configs.likelihood_config import (
    BASELINE_CONFIGS,
    ExponentialBaselineConfig,
    PropHazardsSurvivalLikelihoodConfig,
)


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
