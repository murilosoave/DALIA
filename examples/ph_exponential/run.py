import os

import numpy as np

from dalia.configs import dalia_config, models_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.models import SurvivalModel
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host, print_msg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FIXED_EFFECTS = ["intercept", "x1", "x2"]

if __name__ == "__main__":
    print_msg("--- Example: Exponential Proportional Hazards Survival Regression ---")

    # Configurations of the regression submodel
    regression_dict = {
        "type": "regression",
        "input_dir": f"{BASE_DIR}/inputs",
        "n_fixed_effects": 3,
        "fixed_effects_prior_precision": 0.001,
    }
    regression = RegressionSubModel(
        config=submodels_config.parse_config(regression_dict),
    )
    # Survival model: h(t | x) = h0(t) * exp(eta). The model setting selects the
    # baseline hazard, here the constant h0(t) = 1. The survival times are y.npy,
    # the event indicator is event.npy in input_dir.
    survival_dict = {
        "type": "survival",
        "model": "exponential",
        "input_dir": f"{BASE_DIR}",
    }
    model = SurvivalModel(
        submodels=[regression],
        survival_model_config=models_config.parse_config(survival_dict),
    )

    print_msg(model)

    # Configurations of DALIA
    dalia_dict = {
        "solver": {"type": "dense"},
        "inner_iteration_max_iter": 50,
        "eps_inner_iteration": 1e-9,
        "simulation_dir": f"{BASE_DIR}",
    }
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(dalia_dict),
    )

    results = dalia.run()

    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))

    # Reference: Newton iteration independent of DALIA (see generate_inputs.py)
    x_ref = np.load(f"{BASE_DIR}/reference_outputs/x_ref.npy")
    sd_ref = np.load(f"{BASE_DIR}/reference_outputs/sd_ref.npy")

    print_msg("\n--- Results ---")
    print_msg("Log-hazard coefficients, posterior mode (sd) | reference mode (sd):")
    for name, x_i, sd_i, x_ref_i, sd_ref_i in zip(FIXED_EFFECTS, x, sd, x_ref, sd_ref):
        print_msg(
            f"  {name:<10} {x_i: .4f} ({sd_i:.4f}) | {x_ref_i: .4f} ({sd_ref_i:.4f})"
        )

    print_msg("Hazard ratios exp(x) at the mode | reference:")
    for name, x_i, x_ref_i in zip(FIXED_EFFECTS[1:], x[1:], x_ref[1:]):
        print_msg(f"  {name:<10} {np.exp(x_i): .4f} | {np.exp(x_ref_i): .4f}")

    print_msg("\n--- Comparisons ---")
    print_msg("Norm (x - x_ref):                ", f"{np.linalg.norm(x - x_ref):.4e}")
    print_msg("Norm (sd - sd_ref):              ", f"{np.linalg.norm(sd - sd_ref):.4e}")

    print_msg("\n--- Finished ---")
