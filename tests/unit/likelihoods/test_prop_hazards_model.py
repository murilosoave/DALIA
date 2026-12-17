import numpy as np
import pytest
import scipy.sparse
import scipy.stats

from dalia import sp, xp
from dalia.configs import likelihood_config, submodels_config
from dalia.core.model import Model
from dalia.prior_hyperparameters import GammaPriorHyperparameters
from dalia.submodels import AR1SubModel, RegressionSubModel
from dalia.utils import get_host

T = np.array([0.3, 1.2, 2.5, 0.8, 4.0, 1.7])
EVENT = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
A = np.column_stack([np.ones(6), [0.2, -1.0, 0.5, 1.5, -0.3, 0.8]])
PREC = 0.001


@pytest.fixture
def inputs(tmp_path):
    """Model inputs: y.npy and event.npy in the root, the regression below it."""
    np.save(tmp_path / "y.npy", T)
    np.save(tmp_path / "event.npy", EVENT)
    (tmp_path / "regression").mkdir()
    scipy.sparse.save_npz(tmp_path / "regression" / "a.npz", scipy.sparse.csr_matrix(A))
    return tmp_path


def _model(root, submodels_before=()):
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{root}/regression",
                "n_fixed_effects": 2,
                "fixed_effects_prior_precision": PREC,
            }
        )
    )
    return Model(
        submodels=[*submodels_before, regression],
        likelihood_config=likelihood_config.parse_config(
            {
                "type": "prop_hazards_survival",
                "baseline": {
                    "type": "weibull",
                    "alpha": 1.3,
                    "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0},
                },
                "input_dir": f"{root}",
            }
        ),
    )


def _ar1_submodel(root):
    """AR(1) submodel with two hyperparameters: phi (beta prior), tau (gamma prior)."""
    (root / "ar1").mkdir()
    scipy.sparse.save_npz(root / "ar1" / "a.npz", scipy.sparse.identity(6, format="csr"))
    return AR1SubModel(
        config=submodels_config.parse_config(
            {
                "type": "ar1",
                "input_dir": f"{root}/ar1",
                "phi": 0.5,
                "ph_phi": {"type": "beta", "alpha": 5.0, "beta": 1.0},
                "tau": 3,
                "ph_tau": {"type": "gamma", "alpha": 3.0, "beta": 0.5},
            }
        )
    )


def test_gamma_prior_is_registered_on_alpha(inputs):
    model = _model(inputs)
    assert model.n_hyperparameters == 1 and model.theta_keys == ["alpha"]
    (prior,) = model.prior_hyperparameters
    assert isinstance(prior, GammaPriorHyperparameters)
    np.testing.assert_allclose(get_host(model.theta_external), [1.3])
    np.testing.assert_allclose(get_host(model.theta_internal), [np.log(1.3)], rtol=1e-14)
    assert float(get_host(model.evaluate_log_prior_hyperparameters())) == pytest.approx(
        scipy.stats.gamma.logpdf(1.3, a=2.0, scale=1.0), rel=1e-12
    )


def test_alpha_round_trips_between_the_scales(inputs):
    model = _model(inputs)
    model.theta_internal = xp.asarray([np.log(1.7)])
    np.testing.assert_allclose(get_host(model.theta_external), [1.7], rtol=1e-14)
    model.theta_external = xp.asarray([0.8])
    np.testing.assert_allclose(get_host(model.theta_internal), [np.log(0.8)], rtol=1e-14)


@pytest.mark.parametrize("alpha", [0.8, 1.7])
def test_conditional_precision_and_information_vector_use_alpha(inputs, alpha):
    model = _model(inputs)
    model.theta_external = xp.asarray([alpha])
    x = np.array([-0.4, 0.3])
    eta = A @ x
    w = T**alpha * np.exp(eta)

    model.construct_Q_prior()
    Q = model.construct_Q_conditional(xp.asarray(eta))
    Q = get_host(Q.toarray() if sp.sparse.issparse(Q) else Q)
    np.testing.assert_allclose(Q, PREC * np.eye(2) + A.T @ (w[:, None] * A), rtol=1e-12)

    b = get_host(model.construct_information_vector(xp.asarray(eta), xp.asarray(x)))
    np.testing.assert_allclose(b, -PREC * x + A.T @ (EVENT - w), rtol=1e-12)


def test_alpha_prior_stays_aligned_after_a_submodel_with_hyperparameters(inputs):
    ar1 = _ar1_submodel(inputs)  # phi 0.5 with Beta(5, 1), tau 3 with Gamma(3, 0.5)
    model = _model(inputs, submodels_before=[ar1])
    assert model.n_hyperparameters == 3 == len(model.prior_hyperparameters)
    assert model.theta_keys[-1] == "alpha"
    prior = model.prior_hyperparameters[-1]
    assert isinstance(prior, GammaPriorHyperparameters)
    assert (prior.alpha, prior.beta) == (2.0, 1.0)
    assert float(get_host(model.theta_external)[-1]) == pytest.approx(1.3)
    assert float(get_host(model.theta_internal)[-1]) == pytest.approx(np.log(1.3))
