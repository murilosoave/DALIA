import os

import numpy as np

from dalia.configs import dalia_config, models_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.models import SurvivalModel
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host, print_msg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FIXED_EFFECTS = ["x1", "x2"]
CUTPOINTS = [0.0, 0.5, 1.0, 2.0]
LOG_RATES_TRUE = [-0.5, 0.0, 0.4, 0.8]  # see generate_inputs.py

if __name__ == "__main__":
    print_msg("--- Example: Piecewise Constant Proportional Hazards Survival Regression ---")

    # The inputs are the pieces of the follow-up written by generate_inputs.py with
    # split_follow_up: one row per subject and interval the subject lives through.
    # Every design matrix has one row per piece.

    # Covariates (x1, x2) repeated on the pieces of each subject. No intercept: the
    # interval levels b_k are the intercepts.
    covariates_dict = {
        "type": "regression",
        "input_dir": f"{BASE_DIR}/inputs_covariates",
        "n_fixed_effects": 2,
        "fixed_effects_prior_precision": 0.001,
    }
    covariates = RegressionSubModel(
        config=submodels_config.parse_config(covariates_dict),
    )
    # Interval levels b_k: an ordinary regression term on the interval indicators,
    # one free level per interval with an N(0, 1 / 0.001) prior. Giving the same
    # design matrix to an AR(1) submodel instead smooths the levels (see README).
    baseline_dict = {
        "type": "regression",
        "input_dir": f"{BASE_DIR}/inputs_baseline",
        "n_fixed_effects": len(CUTPOINTS),
        "fixed_effects_prior_precision": 0.001,
    }
    baseline = RegressionSubModel(
        config=submodels_config.parse_config(baseline_dict),
    )
    # Survival model: the exponential baseline on the pieces. y.npy holds the
    # exposure of each piece and event.npy its event indicator, so
    # h(t | x) = exp(b_k + eta) for c_k < t <= c_(k+1). The inputs are split
    # already, so the model is "exponential" and not "piecewise_constant", which
    # splits the follow-up itself (see run_survival_model.py). There are no
    # hyperparameters.
    survival_dict = {
        "type": "survival",
        "model": "exponential",
        "input_dir": f"{BASE_DIR}",
    }
    # The latent field is (x1, x2, b_0, ..., b_3), in the order of the submodels.
    model = SurvivalModel(
        submodels=[covariates, baseline],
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

    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))

    # Reference: numpy Newton iteration independent of DALIA
    # (see generate_inputs.py)
    x_ref = np.load(f"{BASE_DIR}/reference_outputs/x_ref.npy")
    sd_ref = np.load(f"{BASE_DIR}/reference_outputs/sd_ref.npy")

    n_fixed = len(FIXED_EFFECTS)
    names = FIXED_EFFECTS + [f"b_{k}" for k in range(len(CUTPOINTS))]

    print_msg("\n--- Results ---")
    print_msg("Latent parameters, posterior mode (sd) | reference mode (sd):")
    for name, x_i, sd_i, x_ref_i, sd_ref_i in zip(names, x, sd, x_ref, sd_ref):
        print_msg(
            f"  {name:<10} {x_i: .4f} ({sd_i:.4f}) | {x_ref_i: .4f} ({sd_ref_i:.4f})"
        )

    print_msg("Hazard ratios exp(x) at the mode | reference:")
    for name, x_i, x_ref_i in zip(FIXED_EFFECTS, x[:n_fixed], x_ref[:n_fixed]):
        print_msg(f"  {name:<10} {np.exp(x_i): .4f} | {np.exp(x_ref_i): .4f}")

    print_msg("Baseline hazard exp(b_k) on (c_k, c_(k+1)] | reference | true:")
    for k, (b_k, b_ref_k, b_true_k) in enumerate(
        zip(x[n_fixed:], x_ref[n_fixed:], LOG_RATES_TRUE)
    ):
        print_msg(
            f"  k = {k}  from {CUTPOINTS[k]:.1f}: "
            f"{np.exp(b_k): .4f} | {np.exp(b_ref_k): .4f} | {np.exp(b_true_k): .4f}"
        )

    print_msg("\n--- Comparisons ---")
    print_msg("Norm (x - x_ref):                ", f"{np.linalg.norm(x - x_ref):.4e}")
    print_msg("Norm (sd - sd_ref):              ", f"{np.linalg.norm(sd - sd_ref):.4e}")

    print_msg("\n--- Finished ---")
