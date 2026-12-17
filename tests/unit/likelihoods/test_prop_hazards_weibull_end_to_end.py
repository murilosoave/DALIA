from pathlib import Path

import numpy as np
import pytest

from dalia.configs import dalia_config, likelihood_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "ph_weibull"
REF = EXAMPLE / "reference_outputs"


@pytest.mark.parametrize("alpha_initial", [1.0, 0.5, 3.0])
def test_weibull_ph_matches_the_reference(tmp_path, alpha_initial):
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{EXAMPLE}/inputs",
                "n_fixed_effects": 3,
                "fixed_effects_prior_precision": 0.001,
            }
        )
    )
    model = Model(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(
            {
                "type": "prop_hazards_survival",
                "baseline": {
                    "type": "weibull",
                    "alpha": alpha_initial,
                    "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0},
                },
                "input_dir": f"{EXAMPLE}",
            }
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
                "simulation_dir": str(tmp_path),
            }
        ),
    )
    results = dalia.run()

    theta = get_host(results["theta"])
    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))
    sd_log_alpha = np.sqrt(get_host(results["cov_theta_internal"])[0, 0])

    assert theta.shape == (1,)
    np.testing.assert_allclose(theta, np.load(REF / "theta_ref.npy"), atol=1e-5)
    np.testing.assert_allclose(x, np.load(REF / "x_ref.npy"), atol=1e-5)
    np.testing.assert_allclose(sd, np.load(REF / "sd_ref.npy"), atol=1e-5)
    np.testing.assert_allclose(
        sd_log_alpha, np.load(REF / "sd_theta_internal_ref.npy")[0], rtol=1e-2
    )


@pytest.mark.parametrize(
    "ph_alpha",
    [
        {"type": "inverse_gamma", "alpha": 2.0, "beta": 1.0},
        {"type": "beta", "alpha": 2.0, "beta": 2.0, "support": [0.0, 5.0]},
        {"type": "gaussian", "mean": 1.0, "precision": 1.0},
    ],
    ids=["inverse_gamma", "beta", "gaussian"],
)
def test_weibull_ph_runs_with_other_priors_on_alpha(tmp_path, ph_alpha):
    """n = 2000 dominates these weak priors: all land near the gamma reference."""
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{EXAMPLE}/inputs",
                "n_fixed_effects": 3,
                "fixed_effects_prior_precision": 0.001,
            }
        )
    )
    model = Model(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(
            {
                "type": "prop_hazards_survival",
                "baseline": {"type": "weibull", "alpha": 1.0, "ph_alpha": ph_alpha},
                "input_dir": f"{EXAMPLE}",
            }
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
                "simulation_dir": str(tmp_path),
            }
        ),
    )
    results = dalia.run()

    np.testing.assert_allclose(
        get_host(results["theta"]), np.load(REF / "theta_ref.npy"), atol=5e-3
    )
    np.testing.assert_allclose(get_host(results["x"]), np.load(REF / "x_ref.npy"), atol=5e-3)
