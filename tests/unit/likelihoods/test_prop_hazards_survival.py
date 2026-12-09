import numpy as np
import pytest

from dalia import xp
from dalia.configs import likelihood_config
from dalia.likelihoods import PoissonLikelihood, PropHazardsSurvivalLikelihood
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
