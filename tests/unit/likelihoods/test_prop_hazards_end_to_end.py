from pathlib import Path

import numpy as np

from dalia.configs import dalia_config, likelihood_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "ph_exponential"
RINLA_MEAN = np.array([-0.9666, 0.5179, -0.7875])


def test_exponential_ph_matches_reference_mode(tmp_path):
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
                "baseline": {"type": "exponential"},
                "input_dir": f"{EXAMPLE}",
            }
        ),
    )
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(
            {
                "solver": {"type": "dense"},
                "inner_iteration_max_iter": 50,
                "eps_inner_iteration": 1e-9,
                "simulation_dir": str(tmp_path),
            }
        ),
    )
    results = dalia.run()

    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))
    assert len(get_host(results["theta"])) == 0
    np.testing.assert_allclose(x, np.load(EXAMPLE / "reference_outputs" / "x_ref.npy"), atol=1e-5)
    np.testing.assert_allclose(sd, np.load(EXAMPLE / "reference_outputs" / "sd_ref.npy"), atol=1e-4)
    np.testing.assert_allclose(x, RINLA_MEAN, atol=2e-3)
