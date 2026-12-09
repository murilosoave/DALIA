# Copyright 2024-2025 DALIA authors. All rights reserved.

import tomllib
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from dalia.__init__ import ArrayLike, xp
from dalia.configs.priorhyperparameters_config import (
    PriorHyperparametersConfig,
)
from dalia.configs.priorhyperparameters_config import (
    parse_config as parse_prior_hyperparameters_config,
)


# --- LIKELIHOODS --------------------------------------------------------------
class LikelihoodConfig(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid")

    type: Literal["gaussian", "poisson", "binomial", "prop_hazards_survival"] = None

    # TODO: cleaner way to let user fix hyperparameters
    fix_hyperparameters: bool = False
    prior_hyperparameters: PriorHyperparametersConfig = None

    @abstractmethod
    def read_hyperparameters(self) -> tuple[ArrayLike, list]: ...


class GaussianLikelihoodConfig(LikelihoodConfig):
    prec_o: float = None  # Observation precision

    def read_hyperparameters(self):
        if self.fix_hyperparameters:
            return xp.array([]), []
        else:
            theta = xp.array([self.prec_o])
            theta_keys = ["prec_o"]
            return theta, theta_keys


class PoissonLikelihoodConfig(LikelihoodConfig):
    input_dir: str = None

    def read_hyperparameters(self):
        return xp.array([]), []


class BinomialLikelihoodConfig(LikelihoodConfig):
    input_dir: str = None
    link_function: Literal["sigmoid"] = "sigmoid"

    def read_hyperparameters(self):
        return xp.array([]), []


# --- SURVIVAL -----------------------------------------------------------------
_PH_NO_LIKELIHOOD_HYPERPARAMETERS = (
    "prop_hazards_survival takes no likelihood-level hyperparameter settings; "
    "priors of baseline hyperparameters belong in the baseline config."
)


class SurvivalBaselineConfig(BaseModel, ABC):
    """Configuration of the baseline hazard h0(t) of a survival likelihood."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["exponential"]

    @abstractmethod
    def read_hyperparameters(self) -> tuple[ArrayLike, list]: ...


class ExponentialBaselineConfig(SurvivalBaselineConfig):
    """Constant baseline hazard h0(t) = 1. No hyperparameters."""

    def read_hyperparameters(self):
        return xp.array([]), []


BASELINE_CONFIGS: dict[str, type[SurvivalBaselineConfig]] = {
    "exponential": ExponentialBaselineConfig,
}


class PropHazardsSurvivalLikelihoodConfig(LikelihoodConfig):
    """Proportional hazards survival likelihood h(t | x) = h0(t) * exp(eta)."""

    input_dir: str  # Directory holding the event indicator file
    event: str = "event.npy"  # 1 = event observed, 0 = right censored
    baseline: SurvivalBaselineConfig

    def read_hyperparameters(self):
        return self.baseline.read_hyperparameters()

    @model_validator(mode="after")
    def _reject_likelihood_level_hyperparameters(self):
        if self.prior_hyperparameters is not None or self.fix_hyperparameters:
            raise ValueError(_PH_NO_LIKELIHOOD_HYPERPARAMETERS)
        return self


def _parse_prop_hazards_survival_config(
    config: dict,
) -> PropHazardsSurvivalLikelihoodConfig:
    if "prior_hyperparameters" in config or config.get("fix_hyperparameters"):
        raise ValueError(_PH_NO_LIKELIHOOD_HYPERPARAMETERS)

    baseline = config.get("baseline")
    if not isinstance(baseline, dict) or baseline.get("type") not in BASELINE_CONFIGS:
        raise ValueError(
            "prop_hazards_survival needs a baseline dict with 'type' in "
            f"{sorted(BASELINE_CONFIGS)}, got: {baseline!r}"
        )

    # Work on a copy: the caller's dict is left untouched.
    config = dict(config)
    config["baseline"] = BASELINE_CONFIGS[baseline["type"]](**baseline)

    return PropHazardsSurvivalLikelihoodConfig(**config)


def parse_config(config: dict | str) -> LikelihoodConfig:
    if isinstance(config, str):
        with open(config, "rb") as f:
            config = tomllib.load(f)

    likelihood_type = config.get("type")
    if likelihood_type == "prop_hazards_survival":
        return _parse_prop_hazards_survival_config(config)

    if "prior_hyperparameters" in config:
        config["prior_hyperparameters"] = parse_prior_hyperparameters_config(
            config["prior_hyperparameters"]
        )

    if likelihood_type == "gaussian":
        return GaussianLikelihoodConfig(**config)
    elif likelihood_type == "poisson":
        return PoissonLikelihoodConfig(**config)
    elif likelihood_type == "binomial":
        return BinomialLikelihoodConfig(**config)
    else:
        raise ValueError(f"Unknown likelihood config type: {likelihood_type}")
