from pathlib import Path

import numpy as np

from dalia.configs import (
    dalia_config,
    likelihood_config,
    models_config,
    submodels_config,
)
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.models import SurvivalModel
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host, print_msg

SCRIPT_DIR = Path(__file__).resolve()
DALIA_DIR = SCRIPT_DIR.parent.parent.parent.parent
EXAMPLE_PATH = DALIA_DIR / "examples" / "ph_piecewise"

X_TOL = 1e-4
SD_TOL = 1e-4


def ph_piecewise_itest():
    # The inputs are the pieces of the follow-up written by the example's
    # generate_inputs.py; every design matrix has one row per piece.
    # Covariates (x1, x2) repeated on the pieces
    covariates_dict = {
        "type": "regression",
        "input_dir": f"{EXAMPLE_PATH}/inputs_covariates",
        "n_fixed_effects": 2,
        "fixed_effects_prior_precision": 0.001,
    }
    covariates = RegressionSubModel(
        config=submodels_config.parse_config(covariates_dict),
    )
    # Interval levels b_k: an ordinary regression term on the interval indicators
    baseline_dict = {
        "type": "regression",
        "input_dir": f"{EXAMPLE_PATH}/inputs_baseline",
        "n_fixed_effects": 4,
        "fixed_effects_prior_precision": 0.001,
    }
    baseline = RegressionSubModel(
        config=submodels_config.parse_config(baseline_dict),
    )
    # Likelihood: the exponential baseline on the pieces (y.npy holds the exposures)
    likelihood_dict = {
        "type": "prop_hazards_survival",
        "baseline": {"type": "exponential"},
        "input_dir": f"{EXAMPLE_PATH}",
    }
    model = Model(
        submodels=[covariates, baseline],
        likelihood_config=likelihood_config.parse_config(likelihood_dict),
    )
    return _run_and_compare(model)


def ph_piecewise_survival_model_itest():
    # The inputs have one row per subject; SurvivalModel splits the follow-up.
    input_dir = EXAMPLE_PATH / "subjects"
    covariates_dict = {
        "type": "regression",
        "input_dir": f"{input_dir}/inputs_covariates",
        "n_fixed_effects": 2,
        "fixed_effects_prior_precision": 0.001,
    }
    covariates = RegressionSubModel(
        config=submodels_config.parse_config(covariates_dict),
    )
    # Interval levels b_k: one row per interval (identity)
    baseline_dict = {
        "type": "regression",
        "input_dir": f"{input_dir}/inputs_baseline",
        "n_fixed_effects": 4,
        "fixed_effects_prior_precision": 0.001,
    }
    baseline = RegressionSubModel(
        config=submodels_config.parse_config(baseline_dict),
    )
    survival_dict = {
        "type": "survival",
        "model": "piecewise_constant",
        "cutpoints": [0.0, 0.5, 1.0, 2.0],
        "input_dir": f"{input_dir}",
    }
    model = SurvivalModel(
        submodels=[covariates, baseline],
        baseline_submodel=baseline,
        survival_model_config=models_config.parse_config(survival_dict),
    )
    return _run_and_compare(model)


def _run_and_compare(model):
    # Configurations of DALIA
    dalia_dict = {
        "solver": {"type": "dense"},
        "inner_iteration_max_iter": 50,
        "eps_inner_iteration": 1e-9,
        "simulation_dir": f"{EXAMPLE_PATH}",
    }
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(dalia_dict),
    )
    results = dalia.run()

    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))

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
    ph_piecewise_itest()
    ph_piecewise_survival_model_itest()
