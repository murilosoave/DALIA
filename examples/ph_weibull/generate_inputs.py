"""Generate the data, the inputs and the reference solution of the Weibull PH example.

Simulates right-censored data from the Weibull proportional hazards model

    h(t | x) = alpha * t^(alpha - 1) * exp(eta),   eta = A @ x,

and writes, next to this script,

    data.csv                                   columns time, event, x1, x2
                                               (event: 1 = observed, 0 = right censored)
    y.npy                                      survival times
    event.npy                                  event indicator
    inputs/a.npz                               design matrix with columns (1, x1, x2)
    reference_outputs/theta_ref.npy            mode of alpha
    reference_outputs/x_ref.npy                mode of (intercept, x1, x2) at it
    reference_outputs/sd_ref.npy               standard deviations of the Gaussian
                                               approximation at the mode
    reference_outputs/sd_theta_internal_ref.npy  standard deviation of log(alpha)

The reference does not use DALIA. For a given alpha it finds the mode of the
latent parameters by a plain Newton iteration; alpha itself is the maximiser of
the Laplace approximation of its posterior, with the priors

    x_j ~ N(0, 1 / PRIOR_PRECISION),   alpha ~ Gamma(GAMMA_SHAPE, GAMMA_RATE).

Only needs numpy and scipy. Run:  python generate_inputs.py
"""

from pathlib import Path

import numpy as np
import scipy.optimize
import scipy.sparse as sparse

BASE_DIR = Path(__file__).resolve().parent

SEED = 20261206
N = 2000
BETA_TRUE = (-1.0, 0.5, -0.7)  # intercept, x1, x2
ALPHA_TRUE = 1.5
DROPOUT_RATE = 0.1  # rate of the exponential random drop-out time
STUDY_END = 10.0  # administrative censoring time

PRIOR_PRECISION = 0.001
GAMMA_SHAPE, GAMMA_RATE = 2.0, 1.0


def simulate(n: int, seed: int) -> np.ndarray:
    """Right-censored Weibull PH data, columns time, event, x1, x2."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, size=n)
    eta = BETA_TRUE[0] + BETA_TRUE[1] * x1 + BETA_TRUE[2] * x2
    # S(t) = exp(-t^alpha * exp(eta))  =>  T = (-log(U) * exp(-eta))^(1 / alpha)
    t_event = (-np.log(rng.uniform(size=n)) * np.exp(-eta)) ** (1.0 / ALPHA_TRUE)
    t_cens = np.minimum(rng.exponential(scale=1.0 / DROPOUT_RATE, size=n), STUDY_END)
    return np.column_stack(
        [np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int), x1, x2]
    )


def conditional_mode(alpha, a, time, event):
    """Newton iteration for the mode of p(x | alpha, y); returns it and Q_cond."""
    q_prior = PRIOR_PRECISION * np.eye(a.shape[1])
    x = np.zeros(a.shape[1])
    for _ in range(100):
        w = time**alpha * np.exp(a @ x)
        step = np.linalg.solve(
            q_prior + a.T @ (a * w[:, None]), a.T @ (event - w) - q_prior @ x
        )
        x = x + step
        if np.linalg.norm(step) < 1e-12:
            break
    else:
        raise RuntimeError("Newton iteration did not converge")
    w = time**alpha * np.exp(a @ x)
    return x, q_prior + a.T @ (a * w[:, None])


def objective(log_alpha, a, time, event):
    """DALIA's Laplace objective in log(alpha), up to constants.

    The gamma prior is evaluated on alpha, without the Jacobian of the log
    transform, as DALIA does.
    """
    alpha = np.exp(log_alpha)
    x, q_cond = conditional_mode(alpha, a, time, event)
    eta = a @ x
    log_prior_alpha = (GAMMA_SHAPE - 1.0) * np.log(alpha) - GAMMA_RATE * alpha
    log_likelihood = np.sum(
        event * (np.log(alpha) + (alpha - 1.0) * np.log(time) + eta)
        - time**alpha * np.exp(eta)
    )
    log_prior_x = -0.5 * PRIOR_PRECISION * x @ x
    return (
        log_prior_alpha
        + log_prior_x
        + log_likelihood
        - 0.5 * np.linalg.slogdet(q_cond)[1]
    )


def reference(a, time, event):
    """Mode of alpha, latent mode and sd at it, and sd of log(alpha)."""
    res = scipy.optimize.minimize_scalar(
        lambda v: -objective(v, a, time, event), bracket=(0.0, 0.5), tol=1e-12
    )
    log_alpha = res.x
    x, q_cond = conditional_mode(np.exp(log_alpha), a, time, event)
    h = 1e-4
    curvature = (
        objective(log_alpha + h, a, time, event)
        - 2.0 * objective(log_alpha, a, time, event)
        + objective(log_alpha - h, a, time, event)
    ) / h**2
    return (
        np.exp(log_alpha),
        x,
        np.sqrt(np.diag(np.linalg.inv(q_cond))),
        1.0 / np.sqrt(-curvature),
    )


def main() -> None:
    data = simulate(N, SEED)
    np.savetxt(
        BASE_DIR / "data.csv",
        data,
        delimiter=",",
        header="time,event,x1,x2",
        comments="",
        fmt=["%.17g", "%d", "%.17g", "%d"],
    )
    time, event, x1, x2 = data.T
    a = np.column_stack([np.ones_like(time), x1, x2])

    (BASE_DIR / "inputs").mkdir(exist_ok=True)
    (BASE_DIR / "reference_outputs").mkdir(exist_ok=True)

    np.save(BASE_DIR / "y.npy", time)
    np.save(BASE_DIR / "event.npy", event.astype(int))
    sparse.save_npz(BASE_DIR / "inputs" / "a.npz", sparse.csr_matrix(a))

    alpha_ref, x_ref, sd_ref, sd_log_alpha_ref = reference(a, time, event)
    np.save(BASE_DIR / "reference_outputs" / "theta_ref.npy", np.array([alpha_ref]))
    np.save(BASE_DIR / "reference_outputs" / "x_ref.npy", x_ref)
    np.save(BASE_DIR / "reference_outputs" / "sd_ref.npy", sd_ref)
    np.save(
        BASE_DIR / "reference_outputs" / "sd_theta_internal_ref.npy",
        np.array([sd_log_alpha_ref]),
    )

    print(f"n = {len(time)}, events = {int(event.sum())}")
    print(f"mode of alpha:    {alpha_ref:.6f}")
    print(f"sd of log(alpha): {sd_log_alpha_ref:.6f}")
    print(f"latent mode:      {x_ref}")
    print(f"latent sd:        {sd_ref}")


if __name__ == "__main__":
    main()
