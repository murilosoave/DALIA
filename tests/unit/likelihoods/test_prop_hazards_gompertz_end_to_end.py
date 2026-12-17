"""Gompertz PH regression: DALIA against a numpy reference that does not use it.

The data are simulated here from h(t | x) = exp(alpha * t) * exp(eta). The
reference finds, for a given theta (alpha = exp(0.1 * theta), R-INLA's internal
scale), the mode of the latent parameters by a plain Newton iteration; theta is
the maximiser of the Laplace approximation of its posterior under a Gaussian
prior on theta.
"""

import numpy as np
import pytest
import scipy.optimize
import scipy.sparse as sparse

from dalia.configs import dalia_config, likelihood_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host

SEED = 20261210
N = 2000
BETA_TRUE = (-1.0, 0.5, -0.7)  # intercept, x1, x2
ALPHA_TRUE = 0.5
DROPOUT_RATE = 0.1
STUDY_END = 10.0
PRIOR_PRECISION = 0.001
SCALE = 0.1  # alpha = exp(SCALE * theta)


def _simulate():
    rng = np.random.default_rng(SEED)
    x1 = rng.normal(size=N)
    x2 = rng.binomial(1, 0.5, size=N)
    a = np.column_stack([np.ones(N), x1, x2])
    eta = a @ np.array(BETA_TRUE)
    # S(t) = exp(-exp(eta) * (exp(alpha * t) - 1) / alpha)
    t_event = (
        np.log1p(-ALPHA_TRUE * np.log(rng.uniform(size=N)) * np.exp(-eta)) / ALPHA_TRUE
    )
    t_cens = np.minimum(rng.exponential(scale=1.0 / DROPOUT_RATE, size=N), STUDY_END)
    return a, np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int)


def _cumulative_hazard(alpha, time):
    return np.expm1(alpha * time) / alpha


def _conditional_mode(alpha, a, time, event):
    q_prior = PRIOR_PRECISION * np.eye(a.shape[1])
    x = np.zeros(a.shape[1])
    for _ in range(100):
        w = _cumulative_hazard(alpha, time) * np.exp(a @ x)
        step = np.linalg.solve(
            q_prior + a.T @ (a * w[:, None]), a.T @ (event - w) - q_prior @ x
        )
        x = x + step
        if np.linalg.norm(step) < 1e-12:
            break
    else:
        raise RuntimeError("Newton iteration did not converge")
    w = _cumulative_hazard(alpha, time) * np.exp(a @ x)
    return x, q_prior + a.T @ (a * w[:, None])


def _objective(theta, a, time, event, mean, precision):
    alpha = np.exp(SCALE * theta)
    x, q_cond = _conditional_mode(alpha, a, time, event)
    eta = a @ x
    log_likelihood = np.sum(
        event * (alpha * time + eta) - _cumulative_hazard(alpha, time) * np.exp(eta)
    )
    return (
        -0.5 * precision * (theta - mean) ** 2
        - 0.5 * PRIOR_PRECISION * x @ x
        + log_likelihood
        - 0.5 * np.linalg.slogdet(q_cond)[1]
    )


def _reference(a, time, event, mean, precision):
    """Mode of theta, latent mode and sd at it, and sd of theta."""

    def f(v):
        return _objective(v, a, time, event, mean, precision)

    theta = scipy.optimize.minimize_scalar(
        lambda v: -f(v), bracket=(-8.0, -6.0), tol=1e-12
    ).x
    x, q_cond = _conditional_mode(np.exp(SCALE * theta), a, time, event)
    h = 1e-2
    curvature = (f(theta + h) - 2.0 * f(theta) + f(theta - h)) / h**2
    return theta, x, np.sqrt(np.diag(np.linalg.inv(q_cond))), 1.0 / np.sqrt(-curvature)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    base = tmp_path_factory.mktemp("ph_gompertz")
    a, time, event = _simulate()
    (base / "inputs").mkdir()
    np.save(base / "y.npy", time)
    np.save(base / "event.npy", event)
    sparse.save_npz(base / "inputs" / "a.npz", sparse.csr_matrix(a))
    return base, a, time, event


def _run(base, tmp_path, theta_initial, ph_theta):
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{base}/inputs",
                "n_fixed_effects": 3,
                "fixed_effects_prior_precision": PRIOR_PRECISION,
            }
        )
    )
    model = Model(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(
            {
                "type": "prop_hazards_survival",
                "baseline": {
                    "type": "gompertz",
                    "theta": theta_initial,
                    "ph_theta": ph_theta,
                },
                "input_dir": f"{base}",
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
    return dalia.run()


@pytest.mark.parametrize(
    "theta_initial, mean, precision",
    [
        (-10.0, 0.0, 1.0),  # R-INLA's initial value and default prior
        (0.0, 0.0, 1.0),
        (-10.0, 0.0, 0.01),  # weak prior: the data decide
        (-3.0, 0.0, 0.01),
    ],
)
def test_gompertz_ph_matches_the_reference(
    data, tmp_path, theta_initial, mean, precision
):
    base, a, time, event = data
    theta_ref, x_ref, sd_ref, sd_theta_ref = _reference(a, time, event, mean, precision)

    results = _run(
        base,
        tmp_path,
        theta_initial,
        {"type": "gaussian", "mean": mean, "precision": precision},
    )

    theta = get_host(results["theta"])
    x = get_host(results["x"])
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))
    sd_theta = np.sqrt(get_host(results["cov_theta_internal"])[0, 0])

    assert theta.shape == (1,)
    # theta is on R-INLA's scale: 1e-3 on theta is 1e-4 relative on alpha.
    np.testing.assert_allclose(theta, [theta_ref], atol=1e-3)
    np.testing.assert_allclose(x, x_ref, atol=1e-4)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-4)
    np.testing.assert_allclose(sd_theta, sd_theta_ref, rtol=1e-2)


def test_the_weak_prior_recovers_the_simulated_shape(data):
    _, a, time, event = data
    theta_ref, x_ref, sd_ref, sd_theta_ref = _reference(a, time, event, 0.0, 0.01)
    assert abs(theta_ref - np.log(ALPHA_TRUE) / SCALE) < 3.0 * sd_theta_ref
    assert np.all(np.abs(x_ref - np.array(BETA_TRUE)) < 3.0 * sd_ref)
