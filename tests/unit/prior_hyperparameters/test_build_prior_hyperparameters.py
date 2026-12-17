import pytest

from dalia.configs import priorhyperparameters_config
from dalia.configs.priorhyperparameters_config import PriorHyperparametersConfig
from dalia.prior_hyperparameters import (
    PRIOR_HYPERPARAMETERS,
    BetaPriorHyperparameters,
    GammaPriorHyperparameters,
    GaussianPriorHyperparameters,
    InverseGammaPriorHyperparameters,
    PenalizedComplexityPriorHyperparameters,
    build_prior_hyperparameters,
)


@pytest.mark.parametrize(
    "prior, prior_class",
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
def test_builds_the_prior_class_of_the_config(prior, prior_class):
    config = priorhyperparameters_config.parse_config(prior)
    built = build_prior_hyperparameters(config)
    assert type(built) is prior_class
    assert built.config is config


def test_keyword_arguments_reach_the_prior_class():
    config = priorhyperparameters_config.parse_config(
        {"type": "penalized_complexity", "alpha": 0.01, "u": 1.0}
    )
    built = build_prior_hyperparameters(config, hyperparameter_type="prec_o")
    assert type(built) is PenalizedComplexityPriorHyperparameters
    assert built.hyperparameter_type == "prec_o"


def test_every_prior_type_the_parser_knows_can_be_built():
    type_field = PriorHyperparametersConfig.model_fields["type"]
    n_types = len(type_field.annotation.__args__)
    assert len(PRIOR_HYPERPARAMETERS) == n_types


def test_a_config_without_a_prior_class_is_rejected():
    with pytest.raises(ValueError, match="No prior hyperparameters class"):
        build_prior_hyperparameters(PriorHyperparametersConfig())
