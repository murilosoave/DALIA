"""Piecewise constant PH fitted as the exponential baseline on the split follow-up.

The follow-up is split with split_follow_up, the covariates are repeated on the
pieces (X[split.row]) and the interval levels are a regression on interval
indicators. The fit is compared with a numpy Newton iteration that splits the
follow-up with its own loop.
"""

import numpy as np
import pytest
import scipy.sparse

from dalia import xp
from dalia.configs import dalia_config, likelihood_config, submodels_config
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.submodels import AR1SubModel, RegressionSubModel
from dalia.utils import get_host
from dalia.utils.survival import split_follow_up


def _simulate(n, seed, cutpoints=(0.0, 0.5, 1.0, 2.0), log_rates=(-0.5, 0.0, 0.4, 0.8)):
    """Piecewise constant PH data: 2 covariates, 4 intervals by default, uniform censoring."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=n), rng.binomial(1, 0.5, size=n).astype(float)])
    beta = np.array([0.5, -0.8])
    cutpoints = np.array(cutpoints)
    rates = np.exp(np.array(log_rates))

    # H0 at the cutpoints, then H0(T) = E / exp(eta) with E ~ Exp(1), inverted per interval
    H0_cut = np.concatenate([[0.0], np.cumsum(rates[:-1] * np.diff(cutpoints))])
    target = rng.exponential(size=n) / np.exp(X @ beta)
    k = np.searchsorted(H0_cut, target, side="right") - 1
    event_time = cutpoints[k] + (target - H0_cut[k]) / rates[k]

    censoring = rng.uniform(0.5, 4.0, size=n)
    t = np.minimum(event_time, censoring)
    event = (event_time <= censoring).astype(float)
    return t, event, X


def _split_loop(t, event, cutpoints):
    """The split as a plain double loop over subjects and intervals."""
    ends = list(cutpoints[1:]) + [np.inf]
    row, interval, exposure, d = [], [], [], []
    for i in range(t.size):
        for k in range(len(cutpoints)):
            if cutpoints[k] < t[i]:
                row.append(i)
                interval.append(k)
                exposure.append(min(t[i], ends[k]) - cutpoints[k])
                d.append(event[i] if t[i] <= ends[k] else 0.0)
    return np.array(row), np.array(interval), np.array(exposure), np.array(d)


def _reference(X, row, interval, exposure, d, K, prec_beta, prec_b):
    """Mode and marginal sds of the Gaussian approximation, by Newton iteration."""
    indicators = np.zeros((row.size, K))
    indicators[np.arange(row.size), interval] = 1.0
    A = np.hstack([X[row], indicators])
    Q = np.diag(np.concatenate([np.full(X.shape[1], prec_beta), np.full(K, prec_b)]))

    x = np.zeros(A.shape[1])
    for _ in range(100):
        w = exposure * np.exp(A @ x)
        gradient = A.T @ (d - w) - Q @ x
        H = Q + A.T @ (w[:, None] * A)
        step = np.linalg.solve(H, gradient)
        x += step
        if np.max(np.abs(step)) < 1e-12:
            break
    else:
        raise RuntimeError("Newton reference did not converge")

    w = exposure * np.exp(A @ x)
    H = Q + A.T @ (w[:, None] * A)
    return x, np.sqrt(np.diag(np.linalg.inv(H)))


def _save_design(folder, a, dense):
    folder.mkdir(parents=True)
    if dense:
        np.save(folder / "a.npy", a)
    else:
        scipy.sparse.save_npz(folder / "a.npz", scipy.sparse.csr_matrix(a))


def _model(root, split, X, dense=False, prec_levels=0.001) -> Model:
    """Write the piece-level inputs under root and build the model.

    Submodels: the covariates repeated on the pieces, then one free level per
    interval; the likelihood is the exponential baseline on the pieces.
    """
    K = len(split.cutpoints)
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / "y.npy", split.exposure)
    np.save(root / "event.npy", split.event)
    _save_design(root / "covariates", X[split.row], dense)
    _save_design(root / "baseline", np.eye(K)[split.interval], dense)

    covariates = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{root}/covariates",
                "n_fixed_effects": 2,
                "fixed_effects_prior_precision": 0.001,
            }
        )
    )
    levels = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{root}/baseline",
                "n_fixed_effects": K,
                "fixed_effects_prior_precision": prec_levels,
            }
        )
    )
    return Model(
        submodels=[covariates, levels],
        likelihood_config=likelihood_config.parse_config(
            {"type": "prop_hazards_survival", "baseline": {"type": "exponential"}, "input_dir": f"{root}"}
        ),
    )


def _run(model, root, solver) -> dict:
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(
            {
                "solver": {"type": solver},
                "minimize": {"gtol": 1e-6},
                "inner_iteration_max_iter": 50,
                "eps_inner_iteration": 1e-9,
                "simulation_dir": str(root),
            }
        ),
    )
    return dalia.run()


def _fit(root, solver, split, X, dense=False, prec_levels=0.001) -> dict:
    """Write the piece-level inputs under root and return DALIA.run()."""
    return _run(_model(root, split, X, dense=dense, prec_levels=prec_levels), root, solver)


def _mode_and_sd(results):
    return get_host(results["x"]), np.sqrt(get_host(results["marginal_variances_latent"]))


@pytest.mark.parametrize("solver", ["dense", "scipy"])
def test_piecewise_ph_matches_the_reference(tmp_path, solver):
    t, event, X = _simulate(n=400, seed=7)
    cutpoints = [0.0, 0.5, 1.0, 2.0]
    x, sd = _mode_and_sd(_fit(tmp_path, solver, split_follow_up(t, event, cutpoints=cutpoints), X))
    x_ref, sd_ref = _reference(X, *_split_loop(t, event, cutpoints), K=4, prec_beta=0.001, prec_b=0.001)
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_piecewise_ph_with_n_intervals_matches_the_reference(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    split = split_follow_up(t, event, n_intervals=4)
    x, sd = _mode_and_sd(_fit(tmp_path, "dense", split, X))
    x_ref, sd_ref = _reference(
        X, *_split_loop(t, event, split.cutpoints), K=4, prec_beta=0.001, prec_b=0.001
    )
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_piecewise_ph_with_dense_design_matrices_matches_the_reference(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    cutpoints = [0.0, 0.5, 1.0, 2.0]
    split = split_follow_up(t, event, cutpoints=cutpoints)
    x, sd = _mode_and_sd(_fit(tmp_path, "dense", split, X, dense=True))
    x_ref, sd_ref = _reference(X, *_split_loop(t, event, cutpoints), K=4, prec_beta=0.001, prec_b=0.001)
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_piecewise_ph_with_events_on_the_cutpoints_matches_the_reference(tmp_path):
    # integer times 1 to 4 and cutpoints 0 to 3: every time up to 3 lies on a cutpoint,
    # times of 4 are in the open last interval
    t, event, X = _simulate(n=400, seed=7)
    t = np.ceil(t)
    cutpoints = [0.0, 1.0, 2.0, 3.0]
    assert np.all(np.isin(t, [1.0, 2.0, 3.0, 4.0]))
    x, sd = _mode_and_sd(_fit(tmp_path, "dense", split_follow_up(t, event, cutpoints=cutpoints), X))
    x_ref, sd_ref = _reference(X, *_split_loop(t, event, cutpoints), K=4, prec_beta=0.001, prec_b=0.001)
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_an_interval_nobody_reaches_keeps_its_prior(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    split = split_follow_up(t, event, cutpoints=[0.0, 0.5, 1.0, 2.0, 100.0])
    x, sd = _mode_and_sd(_fit(tmp_path, "dense", split, X, prec_levels=0.25))
    assert x[-1] == pytest.approx(0.0, abs=1e-9)
    assert sd[-1] == pytest.approx(2.0, rel=1e-9)  # 1 / sqrt(0.25)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(sd))


def test_likelihood_on_the_pieces_is_the_piecewise_survival_likelihood(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    cutpoints = np.array([0.0, 0.5, 1.0, 2.0])
    model = _model(tmp_path, split_follow_up(t, event, cutpoints=cutpoints), X)
    x = np.random.default_rng(1).normal(size=6) * 0.4
    beta, b = x[:2], x[2:]

    # per subject: delta_i * (b_(k_i) + eta_i) - exp(eta_i) * sum_k exp(b_k) * exposure_ik
    eta = X @ beta
    k_last = np.searchsorted(cutpoints, t, side="left") - 1
    ends = np.append(cutpoints[1:], np.inf)
    exposure = np.maximum(0.0, np.minimum(t[:, None], ends[None, :]) - cutpoints[None, :])
    expected = np.sum(event * (b[k_last] + eta) - np.exp(eta) * (exposure @ np.exp(b)))

    assert model.evaluate_likelihood(model.a @ xp.asarray(x)) == pytest.approx(expected, rel=1e-12)


def test_ar1_over_the_intervals_smooths_the_baseline(tmp_path):
    # AR(1) over 8 intervals (theta = phi, tau) plus an intercept: the AR(1) has mean
    # zero, so the intercept carries the overall level of the baseline
    cutpoints = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    t, event, X = _simulate(
        n=3000, seed=11, cutpoints=cutpoints, log_rates=[-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    )
    split = split_follow_up(t, event, cutpoints=cutpoints)

    np.save(tmp_path / "y.npy", split.exposure)
    np.save(tmp_path / "event.npy", split.event)
    _save_design(tmp_path / "ar1", np.eye(8)[split.interval], dense=False)
    _save_design(
        tmp_path / "regression", np.hstack([np.ones((split.row.size, 1)), X[split.row]]), dense=False
    )
    ar1 = AR1SubModel(
        config=submodels_config.parse_config(
            {
                "type": "ar1",
                "input_dir": f"{tmp_path}/ar1",
                "phi": 0.5,
                "ph_phi": {"type": "beta", "alpha": 5.0, "beta": 1.0},
                "tau": 3,
                "ph_tau": {"type": "gamma", "alpha": 3.0, "beta": 0.5},
            }
        )
    )
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{tmp_path}/regression",
                "n_fixed_effects": 3,
                "fixed_effects_prior_precision": 0.001,
            }
        )
    )
    model = Model(
        submodels=[ar1, regression],
        likelihood_config=likelihood_config.parse_config(
            {"type": "prop_hazards_survival", "baseline": {"type": "exponential"}, "input_dir": f"{tmp_path}"}
        ),
    )
    results = _run(model, tmp_path, "dense")
    theta = get_host(results["theta"])
    x = get_host(results["x"])  # (u_0, ..., u_7, intercept, beta_1, beta_2)

    x_ref, _ = _reference(X, *_split_loop(t, event, cutpoints), K=8, prec_beta=0.001, prec_b=0.001)

    # measured on numpy: largest difference 0.192 in the levels, 0.0051 in the
    # coefficients, theta = (0.944, 2.508). Only the modes are compared.
    assert theta.shape == (2,) and np.all(np.isfinite(theta))
    assert x.shape == (11,) and np.all(np.isfinite(x))
    levels = x[8] + x[:8]
    np.testing.assert_allclose(levels, x_ref[2:], atol=0.3)  # unsmoothed levels of _reference
    np.testing.assert_allclose(x[9:], x_ref[:2], atol=0.02)
