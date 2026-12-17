import os

import numpy as np

from dalia.configs import dalia_config, models_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.models import SurvivalModel
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host, print_msg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = f"{BASE_DIR}/subjects"

FIXED_EFFECTS = ["x1", "x2"]
CUTPOINTS = [0.0, 0.5, 1.0, 2.0]

if __name__ == "__main__":
    print_msg("--- Example: Piecewise Constant PH Survival Regression with SurvivalModel ---")

    # The inputs have one row per subject: y.npy holds the survival times and
    # event.npy the event indicators. SurvivalModel splits the follow-up at the
    # cutpoints itself (run.py fits the same model from inputs split beforehand).

    # Covariates (x1, x2), one row per subject. No intercept: the interval levels
    # b_k are the intercepts.
    covariates_dict = {
        "type": "regression",
        "input_dir": f"{INPUT_DIR}/inputs_covariates",
        "n_fixed_effects": 2,
        "fixed_effects_prior_precision": 0.001,
    }
    covariates = RegressionSubModel(
        config=submodels_config.parse_config(covariates_dict),
    )
    # The model setting selects the baseline hazard. With piecewise_constant the
    # model splits the follow-up at the cutpoints and fits the exponential
    # baseline on the pieces. input_dir is the folder of event.npy.
    #
    # baseline_submodel is the config of the submodel of the interval levels b_k,
    # without input_dir: the model builds it, with one level per interval. Here a
    # regression submodel, so the levels are free with an N(0, 1 / 0.001) prior.
    # An "ar1", "ar2", "rw1" or "rw2" config smooths the levels.
    survival_dict = {
        "type": "survival",
        "model": "piecewise_constant",
        "cutpoints": CUTPOINTS,
        "input_dir": f"{INPUT_DIR}",
        "baseline_submodel": {
            "type": "regression",
            "fixed_effects_prior_precision": 0.001,
        },
    }
    # The submodel of the levels comes before the submodels given here: the
    # latent field is (b_0, ..., b_3, x1, x2).
    model = SurvivalModel(
        submodels=[covariates],
        survival_model_config=models_config.parse_config(survival_dict),
    )

    print_msg(model)

    # Configurations of DALIA
    dalia_dict = {
        "solver": {"type": "dense"},
        "minimize": {"gtol": 1e-6},
        "inner_iteration_max_iter": 50,
        "eps_inner_iteration": 1e-9,
        "simulation_dir": f"{BASE_DIR}",
    }
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(dalia_dict),
    )

    results = dalia.run()

    # In the order of the reference, (x1, x2, b_0, ..., b_3)
    n_levels = len(CUTPOINTS)
    order = np.r_[n_levels : n_levels + len(FIXED_EFFECTS), :n_levels]
    x = get_host(results["x"])[order]
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))[order]

    # Reference: numpy Newton iteration independent of DALIA
    # (see generate_inputs.py)
    x_ref = np.load(f"{BASE_DIR}/reference_outputs/x_ref.npy")
    sd_ref = np.load(f"{BASE_DIR}/reference_outputs/sd_ref.npy")

    n_fixed = len(FIXED_EFFECTS)
    names = FIXED_EFFECTS + [f"b_{k}" for k in range(len(CUTPOINTS))]

    print_msg("\n--- Results ---")
    print_msg(
        f"Subjects: {model.follow_up_split.row.max() + 1}, pieces: {model.n_observations}"
    )
    print_msg("Latent parameters, posterior mode (sd) | reference mode (sd):")
    for name, x_i, sd_i, x_ref_i, sd_ref_i in zip(names, x, sd, x_ref, sd_ref):
        print_msg(
            f"  {name:<10} {x_i: .4f} ({sd_i:.4f}) | {x_ref_i: .4f} ({sd_ref_i:.4f})"
        )

    print_msg("Hazard ratios exp(x) at the mode | reference:")
    for name, x_i, x_ref_i in zip(FIXED_EFFECTS, x[:n_fixed], x_ref[:n_fixed]):
        print_msg(f"  {name:<10} {np.exp(x_i): .4f} | {np.exp(x_ref_i): .4f}")

    print_msg("\n--- Comparisons ---")
    print_msg("Norm (x - x_ref):                ", f"{np.linalg.norm(x - x_ref):.4e}")
    print_msg("Norm (sd - sd_ref):              ", f"{np.linalg.norm(sd - sd_ref):.4e}")

    print_msg("\n--- Finished ---")
