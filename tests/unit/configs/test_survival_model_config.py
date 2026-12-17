"""SurvivalModelConfig: the `model` setting selects the baseline config."""

import copy

import numpy as np
import pytest

from dalia.configs import models_config
from dalia.configs.likelihood_config import (
    ExponentialBaselineConfig,
    GompertzBaselineConfig,
    PropHazardsSurvivalLikelihoodConfig,
    WeibullBaselineConfig,
)
from dalia.configs.models_config import (
    SURVIVAL_MODEL_BASELINES,
    CoregionalModelConfig,
    SurvivalModelConfig,
)
from dalia.configs.priorhyperparameters_config import GammaPriorHyperparametersConfig
from dalia.configs.submodels_config import RW1SubModelConfig
from dalia.utils import get_host

GAMMA = {"type": "gamma", "alpha": 2.0, "beta": 1.0}
NORMAL = {"type": "gaussian", "mean": 0.0, "precision": 1.0}
BETA = {"type": "beta", "alpha": 4.0, "beta": 2.0, "support": (-1.0, 1.0)}
SETTINGS = {
    "exponential": {},
    "weibull": {"alpha": 1.3, "ph_alpha": GAMMA},
    "gompertz": {"theta": -3.0, "ph_theta": NORMAL},
    "piecewise_constant": {"cutpoints": [0.0, 0.5, 1.0, 2.0]},
}


def _cfg(model, **overrides):
    cfg = {"type": "survival", "model": model, "input_dir": "some/dir"}
    cfg.update(copy.deepcopy(SETTINGS[model]))
    cfg.update(overrides)
    return cfg


@pytest.mark.parametrize(
    "model, baseline_class, theta, keys",
    [
        ("exponential", ExponentialBaselineConfig, [], []),
        ("weibull", WeibullBaselineConfig, [1.3], ["alpha"]),
        ("gompertz", GompertzBaselineConfig, [-3.0], ["theta"]),
        ("piecewise_constant", ExponentialBaselineConfig, [], []),
    ],
)
def test_model_selects_the_baseline(model, baseline_class, theta, keys):
    config = models_config.parse_config(_cfg(model))
    assert isinstance(config, SurvivalModelConfig) and config.model == model
    assert type(config.baseline) is baseline_class
    assert config.baseline.type == SURVIVAL_MODEL_BASELINES[model]
    values, names = config.read_hyperparameters()
    np.testing.assert_array_equal(get_host(values), theta)
    assert names == keys


def test_the_settings_land_in_the_baseline_config():
    config = models_config.parse_config(_cfg("weibull"))
    assert isinstance(config.baseline.ph_alpha, GammaPriorHyperparametersConfig)
    assert (config.baseline.alpha, config.baseline.ph_alpha.alpha) == (1.3, 2.0)


def test_likelihood_config_is_the_prop_hazards_survival_config():
    lik = models_config.parse_config(_cfg("gompertz", event="d.npy")).likelihood_config
    assert isinstance(lik, PropHazardsSurvivalLikelihoodConfig)
    assert (lik.type, lik.input_dir, lik.event) == (
        "prop_hazards_survival",
        "some/dir",
        "d.npy",
    )
    assert isinstance(lik.baseline, GompertzBaselineConfig)


def test_event_defaults_to_event_npy():
    assert models_config.parse_config(_cfg("exponential")).event == "event.npy"


def test_parse_leaves_the_dict_untouched():
    cfg = _cfg("weibull")
    before = copy.deepcopy(cfg)
    first = models_config.parse_config(cfg)
    second = models_config.parse_config(cfg)
    assert cfg == before
    assert first == second


@pytest.mark.parametrize(
    "cfg, message",
    [
        ({"type": "survival", "input_dir": "d"}, "piecewise_constant"),
        ({**_cfg("exponential"), "model": "cox"}, "piecewise_constant"),
        (_cfg("gompertz", alpha=1.0), "alpha"),
        (_cfg("piecewise_constant", ph_alpha=GAMMA), "ph_alpha"),
        (_cfg("exponential", baseline={"type": "weibull"}), "baseline"),
        (_cfg("weibull", cutpoints=[0.0, 1.0]), "piecewise_constant"),
        (_cfg("gompertz", n_intervals=4), "piecewise_constant"),
        (_cfg("piecewise_constant", n_intervals=4), "exactly one"),
        (_cfg("piecewise_constant", cutpoints=None), "exactly one"),
    ],
    ids=[
        "model missing",
        "model unknown",
        "alpha with gompertz",
        "ph_alpha with piecewise_constant",
        "baseline written by the user",
        "cutpoints with weibull",
        "n_intervals with gompertz",
        "both grid settings",
        "no grid setting",
    ],
)
def test_rejected_settings(cfg, message):
    with pytest.raises(ValueError, match=message):
        models_config.parse_config(cfg)


@pytest.mark.parametrize("model, prior", [("weibull", "ph_alpha"), ("gompertz", "ph_theta")])
def test_the_prior_stays_required(model, prior):
    cfg = _cfg(model)
    del cfg[prior]
    with pytest.raises(ValueError, match=prior):
        models_config.parse_config(cfg)


def test_input_dir_is_required():
    cfg = _cfg("exponential")
    del cfg["input_dir"]
    with pytest.raises(ValueError, match="input_dir"):
        models_config.parse_config(cfg)


@pytest.mark.parametrize("value", [True, 4.0, "4", np.int64(5)])
def test_n_intervals_is_kept_as_given(value):
    """No coercion here: split_follow_up is the one that checks the value."""
    config = models_config.parse_config(
        _cfg("piecewise_constant", cutpoints=None, n_intervals=value)
    )
    assert type(config.n_intervals) is type(value) and config.n_intervals == value


def test_cutpoints_are_kept_as_given():
    grid = np.array([0.0, 0.5, 1.0])
    config = models_config.parse_config(_cfg("piecewise_constant", cutpoints=grid))
    assert isinstance(config.cutpoints, np.ndarray)
    np.testing.assert_array_equal(config.cutpoints, grid)

    config = models_config.parse_config(_cfg("piecewise_constant"))
    assert config.cutpoints == [0.0, 0.5, 1.0, 2.0]
    assert isinstance(config.cutpoints, list)


@pytest.mark.parametrize(
    "baseline",
    [
        ExponentialBaselineConfig(type="weibull"),  # right string, wrong class
        ExponentialBaselineConfig(type="exponential"),  # wrong baseline
        WeibullBaselineConfig(type="exponential", ph_alpha=GAMMA),  # right class, wrong string
    ],
)
def test_a_directly_built_config_needs_the_baseline_of_its_model(baseline):
    with pytest.raises(ValueError, match="baseline"):
        SurvivalModelConfig(
            type="survival", model="weibull", input_dir="d", baseline=baseline
        )


def test_parses_a_toml_file(tmp_path):
    path = tmp_path / "survival.toml"
    path.write_text(
        'type = "survival"\n'
        'model = "piecewise_constant"\n'
        'input_dir = "some/dir"\n'
        "cutpoints = [0.0, 0.5]\n"
    )
    config = models_config.parse_config(str(path))
    assert config.model == "piecewise_constant"
    assert list(config.cutpoints) == [0.0, 0.5]


def test_coregional_configs_still_parse():
    config = models_config.parse_config(
        {
            "type": "coregional",
            "n_models": 2,
            "sigmas": [0.1, 0.2],
            "lambdas": [0.3],
            "ph_sigmas": [
                {"type": "gaussian", "mean": 0.0, "precision": 0.5},
                {"type": "gaussian", "mean": 0.0, "precision": 0.5},
            ],
            "ph_lambdas": [{"type": "gaussian", "mean": 0.0, "precision": 0.5}],
        }
    )
    assert isinstance(config, CoregionalModelConfig)


# --- baseline_submodel: the submodel of the interval levels, built by the model

RW1 = {"type": "rw1", "tau": 3.0, "ph_tau": GAMMA}


def test_baseline_submodel_defaults_to_none():
    assert models_config.parse_config(_cfg("piecewise_constant")).baseline_submodel is None


def test_the_baseline_submodel_is_parsed_into_a_submodel_config():
    config = models_config.parse_config(
        _cfg("piecewise_constant", baseline_submodel=copy.deepcopy(RW1))
    )
    assert type(config.baseline_submodel) is RW1SubModelConfig
    assert config.baseline_submodel.tau == 3.0
    assert isinstance(config.baseline_submodel.ph_tau, GammaPriorHyperparametersConfig)
    assert config.baseline_submodel.input_dir is None
    # the baseline hazard of the likelihood stays the exponential one
    assert type(config.baseline) is ExponentialBaselineConfig


def test_parse_leaves_the_baseline_submodel_dict_untouched():
    cfg = _cfg("piecewise_constant", baseline_submodel=copy.deepcopy(RW1))
    before = copy.deepcopy(cfg)
    models_config.parse_config(cfg)
    assert cfg == before


@pytest.mark.parametrize("submodel_type", ["regression", "ar1", "ar2", "rw1", "rw2"])
def test_the_submodels_over_the_intervals_are_accepted(submodel_type):
    settings = {
        "regression": {"fixed_effects_prior_precision": 0.01},
        "ar1": {"phi": 0.5, "ph_phi": BETA, "tau": 3.0, "ph_tau": GAMMA},
        "ar2": {
            "pacf1": 0.5,
            "ph_pacf1": BETA,
            "pacf2": 0.1,
            "ph_pacf2": BETA,
            "tau": 3.0,
            "ph_tau": GAMMA,
        },
        "rw1": {"tau": 3.0, "ph_tau": GAMMA},
        "rw2": {"tau": 3.0, "ph_tau": GAMMA},
    }[submodel_type]
    config = models_config.parse_config(
        _cfg(
            "piecewise_constant",
            baseline_submodel={"type": submodel_type, **copy.deepcopy(settings)},
        )
    )
    assert config.baseline_submodel.type == submodel_type


@pytest.mark.parametrize(
    "cfg, message",
    [
        (_cfg("weibull", baseline_submodel=copy.deepcopy(RW1)), "piecewise_constant"),
        (
            _cfg("piecewise_constant", baseline_submodel={**copy.deepcopy(RW1), "input_dir": "d"}),
            "input_dir",
        ),
        (
            _cfg("piecewise_constant", baseline_submodel={"type": "spatial"}),
            "regression",
        ),
        (_cfg("piecewise_constant", baseline_submodel={"tau": 3.0}), "regression"),
        (_cfg("piecewise_constant", baseline_submodel="rw1"), "dict"),
    ],
    ids=[
        "baseline_submodel with weibull",
        "input_dir in the baseline_submodel",
        "a submodel that does not live on the intervals",
        "type missing",
        "not a dict",
    ],
)
def test_rejected_baseline_submodels(cfg, message):
    with pytest.raises(ValueError, match=message):
        models_config.parse_config(cfg)


def test_the_prior_of_the_baseline_submodel_stays_required():
    with pytest.raises(KeyError, match="ph_tau"):
        models_config.parse_config(
            _cfg("piecewise_constant", baseline_submodel={"type": "rw1", "tau": 3.0})
        )


def test_a_toml_table_gives_the_baseline_submodel(tmp_path):
    path = tmp_path / "survival.toml"
    path.write_text(
        'type = "survival"\n'
        'model = "piecewise_constant"\n'
        'input_dir = "some/dir"\n'
        "n_intervals = 4\n"
        "[baseline_submodel]\n"
        'type = "rw1"\n'
        "tau = 3.0\n"
        "[baseline_submodel.ph_tau]\n"
        'type = "gamma"\n'
        "alpha = 2.0\n"
        "beta = 1.0\n"
    )
    config = models_config.parse_config(str(path))
    assert type(config.baseline_submodel) is RW1SubModelConfig
    assert config.baseline_submodel.ph_tau.alpha == 2.0
