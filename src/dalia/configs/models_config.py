# Copyright 2024-2025 DALIA authors. All rights reserved.

import copy
import tomllib
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator
from typing_extensions import Annotated

from dalia.__init__ import ArrayLike, xp
from dalia.configs.likelihood_config import (
    BASELINE_CONFIGS,
    PropHazardsSurvivalLikelihoodConfig,
    SurvivalBaselineConfig,
)
from dalia.configs.priorhyperparameters_config import (
    PriorHyperparametersConfig,
)
from dalia.configs.priorhyperparameters_config import (
    parse_config as parse_priorhyperparameters_config,
)
from dalia.configs.submodels_config import SubModelConfig
from dalia.configs.submodels_config import parse_config as parse_submodel_config


class ModelConfig(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid")

    # Input folder for this specific submodel
    type: Literal["coregional", "survival"] = None

    @abstractmethod
    def read_hyperparameters(self) -> tuple[ArrayLike, list]: ...


class CoregionalModelConfig(ModelConfig):
    n_models: PositiveInt = None

    sigmas: list[float] = None  # Sigmas
    lambdas: list[float] = None  # Lambdas

    ph_sigmas: list[PriorHyperparametersConfig] = None
    ph_lambdas: list[PriorHyperparametersConfig] = None

    @model_validator(mode="after")
    def check_n_models(self):
        assert self.n_models == 2 or self.n_models == 3, "n_models must be 2 or 3"
        return self

    @model_validator(mode="after")
    def check_hyperparameters_length(self):
        if self.n_models is not None:
            if self.sigmas is not None and len(self.sigmas) != self.n_models:
                raise ValueError(
                    f"Length of sigmas ({len(self.sigmas)}) does not match n_models ({self.n_models})"
                )
            n_lambdas = self.n_models * (self.n_models - 1) // 2
            if self.lambdas is not None and len(self.lambdas) != n_lambdas:
                raise ValueError(
                    f"Length of lambdas ({len(self.lambdas)}) does not match the required number of lambdas ({n_lambdas})"
                )
        return self

    @model_validator(mode="after")
    def check_prior_hyperparameters_length(self):
        if self.n_models is not None:
            if self.sigmas is not None and len(self.ph_sigmas) != len(self.sigmas):
                raise ValueError(
                    f"Length of sigmas prior hyperparameters ({len(self.ph_sigmas)}) does not match number of sigmas ({len(self.sigmas)})"
                )
            if self.lambdas is not None and len(self.ph_lambdas) != len(self.lambdas):
                raise ValueError(
                    f"Length of lambdas prior hyperparameters ({len(self.ph_lambdas)}) does not match number of lambdas ({len(self.lambdas)})"
                )
        return self

    def read_hyperparameters(self):
        theta = xp.array(self.sigmas + self.lambdas)
        theta_keys: list = []
        for i in range(self.n_models):
            theta_keys.append(f"sigma_{i}")
        for i in range(self.n_models):
            for j in range(i + 1, self.n_models):
                theta_keys.append(f"lambda_{i}_{j}")

        return theta, theta_keys


# Model of a SurvivalModel -> type of the baseline hazard of its likelihood. The
# piecewise constant model is the exponential baseline on the pieces of the
# follow-up (see dalia.utils.survival.split_follow_up).
SURVIVAL_MODEL_BASELINES: dict[str, str] = {
    "exponential": "exponential",
    "weibull": "weibull",
    "gompertz": "gompertz",
    "piecewise_constant": "exponential",
}

# Keys of a survival config dict that belong to the model. Every other key is
# a setting of the baseline.
_SURVIVAL_MODEL_KEYS = (
    "type",
    "model",
    "input_dir",
    "event",
    "cutpoints",
    "n_intervals",
    "baseline_submodel",
)

# Submodels a piecewise_constant model can build for the interval levels: the
# ones whose latent parameters can be one level per interval.
SURVIVAL_BASELINE_SUBMODELS = ("regression", "ar1", "ar2", "rw1", "rw2")


class SurvivalModelConfig(ModelConfig):
    """Configuration of a SurvivalModel: h(t | x) = h0(t) * exp(eta).

    model selects the baseline hazard h0. In a config dict, the settings of
    the baseline (e.g. alpha and ph_alpha of the weibull model) are written
    next to model, and parse_config builds baseline from them.

    baseline_submodel, only with piecewise_constant, is the config of the
    submodel of the interval levels, without input_dir: the model builds the
    submodel, with one level per interval. In a config dict it is the dict of a
    submodel config, e.g. {"type": "rw1", "tau": 3.0, "ph_tau": {...}}.
    """

    model: Literal["exponential", "weibull", "gompertz", "piecewise_constant"]

    input_dir: str  # Directory holding the event indicator file
    event: str = "event.npy"  # 1 = event observed, 0 = right censored

    # Grid of the piecewise_constant model, exactly one of the two. Kept as
    # given: their values are checked by split_follow_up.
    cutpoints: Any = None
    n_intervals: Any = None

    # Submodel of the interval levels of the piecewise_constant model, built
    # by the model. None: the submodel is given to the model.
    baseline_submodel: SubModelConfig | None = None

    baseline: SurvivalBaselineConfig

    @model_validator(mode="after")
    def _check_grid(self):
        if self.model == "piecewise_constant":
            if (self.cutpoints is None) == (self.n_intervals is None):
                raise ValueError(
                    "piecewise_constant needs exactly one of cutpoints and n_intervals."
                )
        elif self.cutpoints is not None or self.n_intervals is not None:
            raise ValueError(
                "cutpoints and n_intervals are settings of the piecewise_constant "
                f"model, got them with model: {self.model!r}"
            )
        return self

    @model_validator(mode="after")
    def _check_baseline_submodel(self):
        config = self.baseline_submodel
        if config is None:
            return self
        if self.model != "piecewise_constant":
            raise ValueError(
                "baseline_submodel is a setting of the piecewise_constant model, "
                f"got it with model: {self.model!r}"
            )
        if config.type not in SURVIVAL_BASELINE_SUBMODELS:
            raise ValueError(
                f"baseline_submodel needs 'type' in {list(SURVIVAL_BASELINE_SUBMODELS)}, "
                f"got: {config.type!r}"
            )
        if config.input_dir is not None:
            raise ValueError(
                "baseline_submodel takes no input_dir: the model builds the design "
                "matrix, one level per interval."
            )
        return self

    @model_validator(mode="after")
    def _check_baseline(self):
        # The class is checked, not only the type string: every baseline
        # config class accepts every baseline type.
        expected = SURVIVAL_MODEL_BASELINES[self.model]
        if (
            type(self.baseline) is not BASELINE_CONFIGS[expected]
            or self.baseline.type != expected
        ):
            raise ValueError(
                f"model {self.model!r} needs a {BASELINE_CONFIGS[expected].__name__} "
                f"baseline of type {expected!r}, got: {type(self.baseline).__name__} "
                f"of type {self.baseline.type!r}"
            )
        return self

    def read_hyperparameters(self):
        return self.baseline.read_hyperparameters()

    @property
    def likelihood_config(self) -> PropHazardsSurvivalLikelihoodConfig:
        """The prop_hazards_survival likelihood config of the model."""
        return PropHazardsSurvivalLikelihoodConfig(
            type="prop_hazards_survival",
            input_dir=self.input_dir,
            event=self.event,
            baseline=self.baseline,
        )


def _parse_baseline_submodel(config) -> SubModelConfig:
    if isinstance(config, SubModelConfig):
        return config
    if not isinstance(config, dict):
        raise ValueError(
            "baseline_submodel has to be the dict of a submodel config, got: "
            f"{type(config).__name__}"
        )
    if config.get("type") not in SURVIVAL_BASELINE_SUBMODELS:
        raise ValueError(
            f"baseline_submodel needs 'type' in {list(SURVIVAL_BASELINE_SUBMODELS)}, "
            f"got: {config.get('type')!r}"
        )
    # The parser of the submodel configs writes the parsed priors into the dict
    # it is given: it gets a copy.
    return parse_submodel_config(copy.deepcopy(config))


def _parse_survival_model_config(config: dict) -> SurvivalModelConfig:
    model = config.get("model")
    if not isinstance(model, str) or model not in SURVIVAL_MODEL_BASELINES:
        raise ValueError(
            "survival model config needs 'model' in "
            f"{sorted(SURVIVAL_MODEL_BASELINES)}, got: {model!r}"
        )

    # The caller's dict is left untouched.
    own = {key: config[key] for key in _SURVIVAL_MODEL_KEYS if key in config}
    settings = {
        key: value for key, value in config.items() if key not in _SURVIVAL_MODEL_KEYS
    }

    if own.get("baseline_submodel") is not None:
        own["baseline_submodel"] = _parse_baseline_submodel(own["baseline_submodel"])

    baseline_type = SURVIVAL_MODEL_BASELINES[model]
    baseline =BASELINE_CONFIGS[baseline_type](type=baseline_type, **settings)

    return SurvivalModelConfig(**own, baseline=baseline)


def parse_config(config: dict | str) -> ModelConfig:
    if isinstance(config, str):
        with open(config, "rb") as f:
            config = tomllib.load(f)

    type = config.get("type")
    if type == "coregional":
        for i in range(len(config["ph_sigmas"])):
            config["ph_sigmas"][i] = parse_priorhyperparameters_config(
                config["ph_sigmas"][i]
            )
        for i in range(len(config["ph_lambdas"])):
            config["ph_lambdas"][i] = parse_priorhyperparameters_config(
                config["ph_lambdas"][i]
            )
        return CoregionalModelConfig(**config)
    elif type == "survival":
        return _parse_survival_model_config(config)
    # Add more elif branches for other model types
    else:
        raise ValueError(f"Invalid submodel type: {type}")
