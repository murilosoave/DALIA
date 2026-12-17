import numpy as np
import pytest

from dalia import xp
from dalia.configs import likelihood_config
from dalia.likelihoods import (
    BinomialLikelihood,
    PoissonLikelihood,
    PropHazardsSurvivalLikelihood,
)
from dalia.utils import get_host

T = np.array([0.3, 1.2, 2.5, 0.8, 4.0, 1.7])
EVENT = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
ETA = np.array([-0.4, 0.1, -1.3, 0.6, -0.2, 0.9])


def _likelihood(tmp_path, event_data=EVENT, n=None, **cfg):
    np.save(tmp_path / "event.npy", event_data)
    config = likelihood_config.parse_config(
        {
            "type": "prop_hazards_survival",
            "baseline": {"type": "exponential"},
            "input_dir": str(tmp_path),
            **cfg,
        }
    )
    n = np.asarray(event_data).size if n is None else n
    return PropHazardsSurvivalLikelihood(n_observations=n, config=config)


def _ll(lh, eta, t=T):
    return float(get_host(lh.evaluate_likelihood(xp.asarray(eta), xp.asarray(t))))


def test_log_likelihood_matches_formula(tmp_path):
    lh = _likelihood(tmp_path)
    expected = np.sum(EVENT * ETA - T * np.exp(ETA))
    assert _ll(lh, ETA) == pytest.approx(expected, rel=1e-13)


def test_gradient_and_hessian_match_finite_differences(tmp_path):
    lh = _likelihood(tmp_path)
    eta, t = xp.asarray(ETA), xp.asarray(T)
    grad = get_host(lh.evaluate_gradient_likelihood(eta, t))
    hess = get_host(lh.evaluate_hessian_likelihood(eta=eta, y=t).diagonal())
    h = 1e-5

    def grad_at(v):
        return get_host(lh.evaluate_gradient_likelihood(xp.asarray(v), t))

    for i in range(len(ETA)):
        e = np.zeros_like(ETA)
        e[i] = h
        fd_grad = (_ll(lh, ETA + e) - _ll(lh, ETA - e)) / (2 * h)
        # second differences of the value lose too many digits; difference the gradient
        fd_hess = (grad_at(ETA + e)[i] - grad_at(ETA - e)[i]) / (2 * h)
        assert grad[i] == pytest.approx(fd_grad, rel=1e-7, abs=1e-9)
        assert hess[i] == pytest.approx(fd_hess, rel=1e-7, abs=1e-9)
    assert np.all(hess < 0)


def test_equals_poisson_with_exposure(tmp_path):
    lh = _likelihood(tmp_path)
    poisson = PoissonLikelihood.__new__(PoissonLikelihood)  # skip its file loading
    poisson.e = xp.asarray(T)
    eta, t, delta = xp.asarray(ETA), xp.asarray(T), xp.asarray(EVENT)
    assert _ll(lh, ETA) == pytest.approx(
        float(get_host(poisson.evaluate_likelihood(eta, delta))), rel=1e-13
    )
    np.testing.assert_allclose(
        get_host(lh.evaluate_gradient_likelihood(eta, t)),
        get_host(poisson.evaluate_gradient_likelihood(eta, delta)),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        get_host(lh.evaluate_hessian_likelihood(eta=eta, y=t).diagonal()),
        get_host(poisson.evaluate_hessian_likelihood(eta=eta).diagonal()),
        rtol=1e-13,
    )


@pytest.mark.parametrize(
    "event",
    [EVENT.astype(bool), EVENT.astype(int), EVENT.reshape(-1, 1)],
    ids=["bool", "int", "column"],
)
def test_event_file_dtypes_and_shapes(tmp_path, event):
    lh = _likelihood(tmp_path, event_data=event)
    assert lh.event.shape == (6,)
    assert _ll(lh, ETA) == pytest.approx(np.sum(EVENT * ETA - T * np.exp(ETA)), rel=1e-13)


def test_custom_event_filename(tmp_path):
    np.save(tmp_path / "status.npy", EVENT)
    lh = _likelihood(tmp_path, event="status.npy")
    np.testing.assert_array_equal(get_host(lh.event), EVENT)


def test_all_censored_is_finite(tmp_path):
    lh = _likelihood(tmp_path, event_data=np.zeros(6))
    eta, t = xp.asarray(ETA), xp.asarray(T)
    assert np.isfinite(_ll(lh, ETA))
    assert np.all(np.isfinite(get_host(lh.evaluate_gradient_likelihood(eta, t))))
    assert np.all(get_host(lh.evaluate_hessian_likelihood(eta=eta, y=t).diagonal()) < 0)


def test_log_hazard_is_masked_for_censored_rows(tmp_path):
    lh = _likelihood(tmp_path)

    class InfiniteWhereCensored:
        def log_hazard(self, t, theta):
            return xp.where(xp.asarray(EVENT) == 1, 0.0, -xp.inf)

        def cumulative_hazard(self, t, theta):
            return t

    lh.baseline = InfiniteWhereCensored()
    assert _ll(lh, ETA) == pytest.approx(np.sum(EVENT * ETA - T * np.exp(ETA)), rel=1e-13)


def test_event_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        _likelihood(tmp_path, event="missing.npy")
    with pytest.raises(ValueError, match="6"):
        _likelihood(tmp_path, n=7)
    with pytest.raises(ValueError, match="0 and 1"):
        _likelihood(tmp_path, event_data=np.array([1, 0, 2, 1, 0, 1]))


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize("entry_point", ["likelihood", "gradient", "hessian"])
def test_times_must_be_finite_and_positive(tmp_path, bad, entry_point):
    lh = _likelihood(tmp_path)
    t = T.copy()
    t[2] = bad
    eta, t = xp.asarray(ETA), xp.asarray(t)
    with pytest.raises(ValueError, match="positive"):
        if entry_point == "likelihood":
            lh.evaluate_likelihood(eta, t)
        elif entry_point == "gradient":
            lh.evaluate_gradient_likelihood(eta, t)
        else:
            lh.evaluate_hessian_likelihood(eta=eta, y=t)


class _WeibullLikeBaseline:
    """Stand-in baseline with a hyperparameter: h0(t) = a * t^(a - 1)."""

    def log_hazard(self, t, theta):
        return xp.log(theta[0]) + (theta[0] - 1.0) * xp.log(t)

    def cumulative_hazard(self, t, theta):
        return t ** theta[0]


def test_baseline_contract_with_a_hyperparameter(tmp_path):
    """The likelihood must use log h0, H0 and theta from the baseline."""
    lh = _likelihood(tmp_path)
    lh.baseline = _WeibullLikeBaseline()
    a = 1.7
    theta = xp.asarray([a])
    t = xp.asarray(T)

    def ll(eta):
        return float(get_host(lh.evaluate_likelihood(xp.asarray(eta), t, theta=theta)))

    def grad_at(eta):
        return get_host(lh.evaluate_gradient_likelihood(xp.asarray(eta), t, theta=theta))

    expected = np.sum(
        EVENT * (np.log(a) + (a - 1.0) * np.log(T) + ETA) - T**a * np.exp(ETA)
    )
    assert ll(ETA) == pytest.approx(expected, rel=1e-13)

    grad = grad_at(ETA)
    hess = get_host(
        lh.evaluate_hessian_likelihood(eta=xp.asarray(ETA), y=t, theta=theta).diagonal()
    )
    np.testing.assert_allclose(grad, EVENT - T**a * np.exp(ETA), rtol=1e-13)
    np.testing.assert_allclose(hess, -(T**a) * np.exp(ETA), rtol=1e-13)

    h = 1e-5
    for i in range(len(ETA)):
        e = np.zeros_like(ETA)
        e[i] = h
        assert grad[i] == pytest.approx((ll(ETA + e) - ll(ETA - e)) / (2 * h), rel=1e-7, abs=1e-8)
        assert hess[i] == pytest.approx(
            (grad_at(ETA + e)[i] - grad_at(ETA - e)[i]) / (2 * h), rel=1e-7, abs=1e-8
        )


def test_hessian_without_y_is_a_clear_error(tmp_path):
    lh = _likelihood(tmp_path)
    with pytest.raises(ValueError, match="y"):
        lh.evaluate_hessian_likelihood(eta=xp.asarray(ETA))


def _weibull_likelihood(tmp_path):
    np.save(tmp_path / "event.npy", EVENT)
    config = likelihood_config.parse_config(
        {
            "type": "prop_hazards_survival",
            "baseline": {
                "type": "weibull",
                "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0},
            },
            "input_dir": str(tmp_path),
        }
    )
    return PropHazardsSurvivalLikelihood(n_observations=EVENT.size, config=config)


def test_weibull_log_likelihood_gradient_and_hessian(tmp_path):
    lh = _weibull_likelihood(tmp_path)
    a = 1.7
    theta, t = xp.asarray([a]), xp.asarray(T)

    def ll(eta):
        return float(get_host(lh.evaluate_likelihood(xp.asarray(eta), t, theta=theta)))

    def grad_at(eta):
        return get_host(lh.evaluate_gradient_likelihood(xp.asarray(eta), t, theta=theta))

    expected = np.sum(
        EVENT * (np.log(a) + (a - 1.0) * np.log(T) + ETA) - T**a * np.exp(ETA)
    )
    assert ll(ETA) == pytest.approx(expected, rel=1e-13)

    grad = grad_at(ETA)
    hess = get_host(
        lh.evaluate_hessian_likelihood(eta=xp.asarray(ETA), y=t, theta=theta).diagonal()
    )
    h = 1e-5
    for i in range(len(ETA)):
        e = np.zeros_like(ETA)
        e[i] = h
        assert grad[i] == pytest.approx((ll(ETA + e) - ll(ETA - e)) / (2 * h), rel=1e-7, abs=1e-8)
        assert hess[i] == pytest.approx(
            (grad_at(ETA + e)[i] - grad_at(ETA - e)[i]) / (2 * h), rel=1e-7, abs=1e-8
        )
    assert np.all(hess < 0)


@pytest.mark.parametrize("alpha", [0.3, 1.0, 3.0])
def test_weibull_is_finite_over_the_supported_range(tmp_path, alpha):
    lh = _weibull_likelihood(tmp_path)
    t = xp.asarray([1e-3, 1e-1, 1.0, 10.0, 100.0, 1e3])
    eta, theta = xp.zeros(6), xp.asarray([alpha])
    assert np.isfinite(float(get_host(lh.evaluate_likelihood(eta, t, theta=theta))))
    assert np.all(np.isfinite(get_host(lh.evaluate_gradient_likelihood(eta, t, theta=theta))))
    hess = get_host(lh.evaluate_hessian_likelihood(eta=eta, y=t, theta=theta).diagonal())
    assert np.all(np.isfinite(hess)) and np.all(hess < 0)


def test_likelihood_exposes_the_priors_of_its_baseline(tmp_path):
    assert _likelihood(tmp_path).prior_hyperparameters == []
    lh = _weibull_likelihood(tmp_path)
    assert lh.prior_hyperparameters is lh.baseline.prior_hyperparameters
    assert len(lh.prior_hyperparameters) == 1


def test_poisson_and_binomial_hessians_ignore_theta():
    eta, theta = xp.asarray(ETA), xp.asarray([1.7])
    poisson = PoissonLikelihood.__new__(PoissonLikelihood)
    poisson.e = xp.asarray(T)
    binomial = BinomialLikelihood.__new__(BinomialLikelihood)
    binomial.n_trials = xp.ones(6)
    binomial.link_function = lambda v: 1.0 / (1.0 + xp.exp(-v))
    for lh in (poisson, binomial):
        np.testing.assert_array_equal(
            get_host(lh.evaluate_hessian_likelihood(eta=eta, y=xp.asarray(T), theta=theta).diagonal()),
            get_host(lh.evaluate_hessian_likelihood(eta=eta).diagonal()),
        )


def _gompertz_likelihood(tmp_path):
    np.save(tmp_path / "event.npy", EVENT)
    config = likelihood_config.parse_config(
        {
            "type": "prop_hazards_survival",
            "baseline": {
                "type": "gompertz",
                "ph_theta": {"type": "gaussian", "mean": 0.0, "precision": 1.0},
            },
            "input_dir": str(tmp_path),
        }
    )
    return PropHazardsSurvivalLikelihood(n_observations=EVENT.size, config=config)


def test_gompertz_log_likelihood_gradient_and_hessian(tmp_path):
    lh = _gompertz_likelihood(tmp_path)
    theta_host = -3.0
    a = np.exp(0.1 * theta_host)
    theta, t = xp.asarray([theta_host]), xp.asarray(T)

    def ll(eta):
        return float(get_host(lh.evaluate_likelihood(xp.asarray(eta), t, theta=theta)))

    def grad_at(eta):
        return get_host(lh.evaluate_gradient_likelihood(xp.asarray(eta), t, theta=theta))

    # R-INLA's gompertz density: f(t) = mu * exp(a * t - (mu / a) * (exp(a * t) - 1)),
    # mu = exp(eta); a censored time contributes the survival function.
    mu = np.exp(ETA)
    expected = np.sum(EVENT * (np.log(mu) + a * T) - (mu / a) * (np.exp(a * T) - 1.0))
    assert ll(ETA) == pytest.approx(expected, rel=1e-13)

    grad = grad_at(ETA)
    hess = get_host(
        lh.evaluate_hessian_likelihood(eta=xp.asarray(ETA), y=t, theta=theta).diagonal()
    )
    h = 1e-5
    for i in range(len(ETA)):
        e = np.zeros_like(ETA)
        e[i] = h
        assert grad[i] == pytest.approx((ll(ETA + e) - ll(ETA - e)) / (2 * h), rel=1e-7, abs=1e-8)
        assert hess[i] == pytest.approx(
            (grad_at(ETA + e)[i] - grad_at(ETA - e)[i]) / (2 * h), rel=1e-7, abs=1e-8
        )
    assert np.all(hess < 0)


def test_event_given_in_memory_is_used_instead_of_the_file(tmp_path):
    np.save(tmp_path / "event.npy", np.ones(3))  # another length: must not be read
    config = likelihood_config.parse_config(
        {"type": "prop_hazards_survival", "baseline": {"type": "exponential"}, "input_dir": str(tmp_path)}
    )
    lh = PropHazardsSurvivalLikelihood(n_observations=6, config=config, event=EVENT)
    np.testing.assert_array_equal(get_host(lh.event), EVENT)
    assert _ll(lh, ETA) == pytest.approx(np.sum(EVENT * ETA - T * np.exp(ETA)), rel=1e-13)


def test_event_given_in_memory_can_be_an_array_of_the_backend(tmp_path):
    config = likelihood_config.parse_config(
        {"type": "prop_hazards_survival", "baseline": {"type": "exponential"}, "input_dir": str(tmp_path)}
    )
    lh = PropHazardsSurvivalLikelihood(n_observations=6, config=config, event=xp.asarray(EVENT))
    np.testing.assert_array_equal(get_host(lh.event), EVENT)
