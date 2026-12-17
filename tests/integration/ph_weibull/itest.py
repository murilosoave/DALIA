from pathlib import Path

import numpy as np

from dalia.configs import dalia_config, likelihood_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host, print_msg

SCRIPT_DIR = Path(__file__).resolve()
DALIA_DIR = SCRIPT_DIR.parent.parent.parent.parent
EXAMPLE_PATH = DALIA_DIR / "examples" / "ph_weibull"

THETA_TOL = 1e-4
X_TOL = 1e-4
SD_TOL = 1e-4


def ph_weibull_itest():
    # Configurations of the regression submodel
    regression_dict = {
        "type": "regression",
        "input_dir": f"{EXAMPLE_PATH}/inputs",
        "n_fixed_effects": 3,
        "fixed_effects_prior_precision": 0.001,
    }
    regression = RegressionSubModel(
        config=submodels_config.parse_config(regression_dict),
    )
    # Likelihood
    likelihood_dict = {
        "type": "prop_hazards_survival",
        "baseline": {
            "type": "weibull",
            "alpha": 1.0,
            "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0},
        },
        "input_dir": f"{EXAMPLE_PATH}",
    }
    model = Model(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(likelihood_dict),
    )
    # Configurations of DALIA
    dalia_dict = {
        "solver": {"type": "dense"},
        "minimize": {"gtol": 1e-6},
        "inner_iteration_max_iter": 50,
        "eps_inner_iteration": 1e-9,
        "simulation_dir": f"{EXAMPLE_PATH}",
    }
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(dalia_dict),
    )
    results = dalia.run()

    theta = get_host(results["theta"])
    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))

    # Compare hyperparameters
    theta_ref = np.load(f"{EXAMPLE_PATH}/reference_outputs/theta_ref.npy")
    print_msg(
        "Norm (theta - theta_ref):        ",
        f"{np.linalg.norm(theta - theta_ref):.4e}",
    )
    if np.linalg.norm(theta - theta_ref) > THETA_TOL:
        return "theta_tol_exceeded"

    # Compare latent parameters
    x_ref = np.load(f"{EXAMPLE_PATH}/reference_outputs/x_ref.npy")
    print_msg(
        "Norm (x - x_ref):                ",
        f"{np.linalg.norm(x - x_ref):.4e}",
    )
    if np.linalg.norm(x - x_ref) > X_TOL:
        return "x_tol_exceeded"

    # Compare standard deviations of the latent parameters
    sd_ref = np.load(f"{EXAMPLE_PATH}/reference_outputs/sd_ref.npy")
    print_msg(
        "Norm (sd - sd_ref):              ",
        f"{np.linalg.norm(sd - sd_ref):.4e}",
    )
    if np.linalg.norm(sd - sd_ref) > SD_TOL:
        return "sd_tol_exceeded"

    return "success"


if __name__ == "__main__":
    ph_weibull_itest()
