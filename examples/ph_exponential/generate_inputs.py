"""Generate the inputs and the reference solution of the exponential PH example.

Reads data.csv (columns time, event, x1, x2; event: 1 = observed, 0 = right
censored) next to this script and writes

    y.npy                          survival times
    event.npy                      event indicator
    inputs/a.npz                   design matrix with columns (1, x1, x2)
    reference_outputs/x_ref.npy    posterior mode of (intercept, x1, x2)
    reference_outputs/sd_ref.npy   standard deviations of the Gaussian
                                   approximation at the mode

The reference does not use DALIA: it is a plain Newton iteration on the log
posterior of the model

    h(t | x) = exp(eta),   eta = A @ x,   x_j ~ N(0, 1 / PRIOR_PRECISION).

data.csv is the simulated dataset of the survival notes in the DALIA
documentation repository (implementation/survival/exponential_ph), where the
same model is fitted with R-INLA, INLAjoint and PyMC.

Only needs numpy and scipy. Run:  python generate_inputs.py
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sparse

BASE_DIR = Path(__file__).resolve().parent
PRIOR_PRECISION = 0.001


def posterior_mode(a, time, event):
    """Newton iteration for the mode; returns the mode and the standard deviations."""
    n_fixed_effects = a.shape[1]
    x = np.zeros(n_fixed_effects)
    for _ in range(100):
        w = time * np.exp(a @ x)
        gradient = a.T @ (event - w) - PRIOR_PRECISION * x
        neg_hessian = a.T @ (a * w[:, None]) + PRIOR_PRECISION * np.eye(n_fixed_effects)
        step = np.linalg.solve(neg_hessian, gradient)
        x = x + step
        if np.linalg.norm(step) < 1e-12:
            break
    else:
        raise RuntimeError("Newton iteration did not converge")

    w = time * np.exp(a @ x)
    neg_hessian = a.T @ (a * w[:, None]) + PRIOR_PRECISION * np.eye(n_fixed_effects)
    sd = np.sqrt(np.diag(np.linalg.inv(neg_hessian)))
    return x, sd


def main() -> None:
    data = np.loadtxt(BASE_DIR / "data.csv", delimiter=",", skiprows=1)
    time, event, x1, x2 = data.T
    a = np.column_stack([np.ones_like(time), x1, x2])

    (BASE_DIR / "inputs").mkdir(exist_ok=True)
    (BASE_DIR / "reference_outputs").mkdir(exist_ok=True)

    np.save(BASE_DIR / "y.npy", time)
    np.save(BASE_DIR / "event.npy", event.astype(int))
    sparse.save_npz(BASE_DIR / "inputs" / "a.npz", sparse.csr_matrix(a))

    x_ref, sd_ref = posterior_mode(a, time, event)
    np.save(BASE_DIR / "reference_outputs" / "x_ref.npy", x_ref)
    np.save(BASE_DIR / "reference_outputs" / "sd_ref.npy", sd_ref)

    print(f"n = {len(time)}, events = {int(event.sum())}")
    print(f"posterior mode: {x_ref}")
    print(f"posterior sd:   {sd_ref}")


if __name__ == "__main__":
    main()
