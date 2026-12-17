"""SurvivalModel: the `model` setting of its config selects the baseline.

The inputs on disk are at the subject level: y.npy holds the survival times,
event.npy the event indicators and the covariates have one row per subject.

With piecewise_constant the submodel of the interval levels has one row per
interval and the model splits the follow-up itself. It is compared with a split
written as plain loops and with a numpy Newton iteration.

With exponential, weibull and gompertz there is no split, and the model is
compared with a plain Model on the matching likelihood config.
"""

import copy
import gc
import shutil
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from dalia import sp, xp
from dalia.configs import (
    dalia_config,
    likelihood_config,
    models_config,
    submodels_config,
)
from dalia.core.dalia import DALIA
from dalia.core.model import Model
from dalia.likelihoods.survival_baselines import (
    ExponentialBaseline,
    GompertzBaseline,
    WeibullBaseline,
)
from dalia.models import SurvivalModel
from dalia.submodels import (
    AR1SubModel,
    AR2SubModel,
    RegressionSubModel,
    RW1SubModel,
    RW2SubModel,
    SpatioTemporalSubModel,
)
from dalia.utils import get_host
from tests.unit.likelihoods.test_prop_hazards_piecewise_end_to_end import (
    _reference,
    _simulate,
    _split_loop,
)

CUTPOINTS = [0.0, 0.5, 1.0, 2.0]
GST_INPUTS = Path(__file__).resolve().parents[3] / "examples" / "gst_small" / "inputs_spatio_temporal"


def _save_design(folder, a, dense):
    folder.mkdir(parents=True)
    if dense:
        np.save(folder / "a.npy", a)
    else:
        scipy.sparse.save_npz(folder / "a.npz", scipy.sparse.csr_matrix(a))


def _regression_on(folder, n_fixed_effects, precision=0.001):
    """Regression submodel on a design matrix that is already in folder."""
    return RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{folder}",
                "n_fixed_effects": n_fixed_effects,
                "fixed_effects_prior_precision": precision,
            }
        )
    )


def _regression(folder, a, dense=False, precision=0.001):
    _save_design(folder, a, dense)
    return _regression_on(folder, a.shape[1], precision)


def _survival_config(root, model="piecewise_constant", **settings):
    return models_config.parse_config(
        {"type": "survival", "model": model, "input_dir": f"{root}", **settings}
    )


def _model(root, t, event, X, n_levels=4, dense=False, **grid):
    """Write the subject-level inputs under root and build the model.

    Submodels: the covariates, one row per subject, then one free level per
    interval, one row per interval.
    """
    np.save(root / "y.npy", t)
    np.save(root / "event.npy", event)
    covariates = _regression(root / "covariates", X, dense)
    levels = _regression(root / "baseline", np.eye(n_levels), dense)
    return SurvivalModel(
        submodels=[covariates, levels],
        baseline_submodel=levels,
        survival_model_config=_survival_config(root, **grid),
    )


def _dense(a):
    return get_host(a.toarray() if sp.sparse.issparse(a) else a)


def _mode_and_sd(model, root):
    dalia = DALIA(
        model=model,
        config=dalia_config.parse_config(
            {
                "solver": {"type": "dense"},
                "minimize": {"gtol": 1e-6},
                "inner_iteration_max_iter": 50,
                "eps_inner_iteration": 1e-9,
                "simulation_dir": str(root),
            }
        ),
    )
    results = dalia.run()
    return get_host(results["x"]), np.sqrt(get_host(results["marginal_variances_latent"]))


@pytest.mark.parametrize("dense", [False, True])
def test_the_inputs_get_one_row_per_piece(tmp_path, dense):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, dense=dense, cutpoints=CUTPOINTS)

    row, interval, exposure, d = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_allclose(_dense(model.a), np.hstack([X[row], np.eye(4)[interval]]))
    np.testing.assert_allclose(get_host(model.y), exposure)
    np.testing.assert_array_equal(get_host(model.likelihood.event), d)
    assert model.n_observations == row.size
    assert sp.sparse.issparse(model.a) != dense


def test_the_split_is_kept_on_the_model(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, cutpoints=CUTPOINTS)

    row, interval, _, _ = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_array_equal(model.follow_up_split.row, row)
    np.testing.assert_array_equal(model.follow_up_split.interval, interval)
    np.testing.assert_array_equal(model.follow_up_split.cutpoints, CUTPOINTS)


def test_likelihood_is_the_piecewise_survival_likelihood(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    cutpoints = np.array(CUTPOINTS)
    model = _model(tmp_path, t, event, X, cutpoints=CUTPOINTS)
    x = np.random.default_rng(1).normal(size=6) * 0.4
    beta, b = x[:2], x[2:]

    # per subject: delta_i * (b_(k_i) + eta_i) - exp(eta_i) * sum_k exp(b_k) * exposure_ik
    eta = X @ beta
    k_last = np.searchsorted(cutpoints, t, side="left") - 1
    ends = np.append(cutpoints[1:], np.inf)
    exposure = np.maximum(0.0, np.minimum(t[:, None], ends[None, :]) - cutpoints[None, :])
    expected = np.sum(event * (b[k_last] + eta) - np.exp(eta) * (exposure @ np.exp(b)))

    assert model.evaluate_likelihood(model.a @ xp.asarray(x)) == pytest.approx(expected, rel=1e-12)


def test_fit_with_cutpoints_matches_the_reference(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    x, sd = _mode_and_sd(_model(tmp_path, t, event, X, cutpoints=CUTPOINTS), tmp_path)
    x_ref, sd_ref = _reference(X, *_split_loop(t, event, CUTPOINTS), K=4, prec_beta=0.001, prec_b=0.001)
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_fit_with_n_intervals_matches_the_reference(tmp_path):
    t, event, X = _simulate(n=400, seed=7)
    model = _model(tmp_path, t, event, X, n_levels=5, n_intervals=5)
    cutpoints = np.linspace(0.0, t.max(), 6)[:-1]
    np.testing.assert_allclose(model.follow_up_split.cutpoints, cutpoints)

    x, sd = _mode_and_sd(model, tmp_path)
    x_ref, sd_ref = _reference(X, *_split_loop(t, event, cutpoints), K=5, prec_beta=0.001, prec_b=0.001)
    np.testing.assert_allclose(x, x_ref, atol=1e-7)
    np.testing.assert_allclose(sd, sd_ref, atol=1e-7)


def test_the_latent_field_follows_the_order_of_the_submodels(tmp_path):
    # AR(1) over the intervals first, then an intercept and the covariates
    t, event, X = _simulate(n=50, seed=3)
    np.save(tmp_path / "y.npy", t)
    np.save(tmp_path / "event.npy", event)
    _save_design(tmp_path / "ar1", np.eye(4), dense=False)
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
    with_intercept = np.hstack([np.ones((t.size, 1)), X])
    regression = _regression(tmp_path / "regression", with_intercept)
    model = SurvivalModel(
        submodels=[ar1, regression],
        baseline_submodel=ar1,
        survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
    )

    row, interval, _, _ = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_allclose(_dense(model.a), np.hstack([np.eye(4)[interval], with_intercept[row]]))
    assert model.n_hyperparameters == 2


def test_the_baseline_design_does_not_have_to_be_the_identity(tmp_path):
    # log baseline hazard linear over the intervals: columns (1, k)
    t, event, X = _simulate(n=50, seed=3)
    np.save(tmp_path / "y.npy", t)
    np.save(tmp_path / "event.npy", event)
    trend = np.column_stack([np.ones(4), np.arange(4.0)])
    covariates = _regression(tmp_path / "covariates", X)
    baseline = _regression(tmp_path / "baseline", trend)
    model = SurvivalModel(
        submodels=[covariates, baseline],
        baseline_submodel=baseline,
        survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
    )

    row, interval, _, _ = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_allclose(_dense(model.a), np.hstack([X[row], trend[interval]]))


def test_the_times_are_read_from_the_folder_the_model_uses(tmp_path):
    # Model moves a spatio-temporal submodel to the front and reads y.npy from the
    # parent of its folder, here B, not from the parent of the first one given, A
    shutil.copytree(GST_INPUTS, tmp_path / "B" / "spatio_temporal")
    n = scipy.sparse.load_npz(tmp_path / "B" / "spatio_temporal" / "a.npz").shape[0]
    t = np.random.default_rng(5).uniform(0.2, 3.0, size=n)
    levels = _regression(tmp_path / "A" / "baseline", np.eye(4))
    np.save(tmp_path / "A" / "y.npy", t[::-1])
    np.save(tmp_path / "B" / "y.npy", t)
    np.save(tmp_path / "event.npy", np.ones(n))
    spatio_temporal = SpatioTemporalSubModel(
        config=submodels_config.parse_config(
            {
                "type": "spatio_temporal",
                "input_dir": f"{tmp_path}/B/spatio_temporal",
                "spatial_domain_dimension": 2,
                "r_s": 0,
                "r_t": 0,
                "sigma_st": 0,
                "manifold": "sphere",
                "ph_s": {"type": "penalized_complexity", "alpha": 0.01, "u": 0.5},
                "ph_t": {"type": "penalized_complexity", "alpha": 0.01, "u": 5},
                "ph_st": {"type": "penalized_complexity", "alpha": 0.01, "u": 3},
            }
        )
    )
    model = SurvivalModel(
        submodels=[levels, spatio_temporal],
        baseline_submodel=levels,
        survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
    )

    # the exposures of a subject add up to its time
    split = model.follow_up_split
    np.testing.assert_allclose(np.bincount(split.row, weights=split.exposure), t)
    np.testing.assert_allclose(get_host(model.y), split.exposure)


def test_a_rejected_model_leaves_the_submodels_as_they_were(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    np.save(tmp_path / "y.npy", t)
    np.save(tmp_path / "event.npy", event)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(5))
    with pytest.raises(ValueError, match="expected one per interval, 4"):
        SurvivalModel(
            submodels=[covariates, levels],
            baseline_submodel=levels,
            survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
        )
    assert covariates.a.shape == (50, 2)
    assert levels.a.shape == (5, 5)


def test_the_baseline_submodel_has_to_be_one_of_the_submodels(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    np.save(tmp_path / "y.npy", t)
    np.save(tmp_path / "event.npy", event)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    with pytest.raises(ValueError, match="baseline_submodel has to be one of the submodels"):
        SurvivalModel(
            submodels=[covariates],
            baseline_submodel=levels,
            survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
        )


def test_the_covariates_need_one_row_per_subject(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    with pytest.raises(ValueError, match="49 rows, expected one per subject, 50"):
        _model(tmp_path, t, event, X[:49], cutpoints=CUTPOINTS)


def test_the_baseline_submodel_needs_one_row_per_interval(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    with pytest.raises(ValueError, match="5 rows, expected one per interval, 4"):
        _model(tmp_path, t, event, X, n_levels=5, cutpoints=CUTPOINTS)


def test_the_event_file_named_in_the_config_is_used(tmp_path):
    # event.npy is a decoy: the config names d.npy
    t, event, X = _simulate(n=50, seed=3)
    np.save(tmp_path / "y.npy", t)
    np.save(tmp_path / "d.npy", event)
    np.save(tmp_path / "event.npy", 1 - event)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    model = SurvivalModel(
        submodels=[covariates, levels],
        baseline_submodel=levels,
        survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS, event="d.npy"),
    )

    _, _, _, d = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_array_equal(get_host(model.likelihood.event), d)


# --- exponential, weibull, gompertz: no split ---------------------------------

PARAMETRIC = {
    "exponential": {},
    "weibull": {"alpha": 1.3, "ph_alpha": {"type": "gamma", "alpha": 2.0, "beta": 1.0}},
    "gompertz": {
        "theta": -3.0,
        "ph_theta": {"type": "gaussian", "mean": 0.0, "precision": 1.0},
    },
}
BASELINE_CLASS = {
    "exponential": ExponentialBaseline,
    "weibull": WeibullBaseline,
    "gompertz": GompertzBaseline,
}
WEIBULL_EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "ph_weibull"


def _subjects(root, n=50, seed=3):
    """Write the subject-level inputs under root; return them."""
    t, event, X = _simulate(n=n, seed=seed)
    np.save(root / "y.npy", t)
    np.save(root / "event.npy", event)
    return t, event, X


@pytest.mark.parametrize("name", list(PARAMETRIC))
def test_without_a_split_the_model_is_the_plain_model(tmp_path, name):
    _, _, X = _subjects(tmp_path)
    _save_design(tmp_path / "covariates", X, dense=False)
    survival = SurvivalModel(
        submodels=[_regression_on(tmp_path / "covariates", 2)],
        survival_model_config=_survival_config(tmp_path, model=name, **PARAMETRIC[name]),
    )
    plain = Model(
        submodels=[_regression_on(tmp_path / "covariates", 2)],
        likelihood_config=likelihood_config.parse_config(
            {
                "type": "prop_hazards_survival",
                "baseline": {"type": name, **PARAMETRIC[name]},
                "input_dir": f"{tmp_path}",
            }
        ),
    )

    assert survival.follow_up_split is None
    assert survival.n_observations == 50
    assert type(survival.likelihood.baseline) is BASELINE_CLASS[name]
    np.testing.assert_array_equal(get_host(survival.y), get_host(plain.y))
    np.testing.assert_array_equal(
        get_host(survival.likelihood.event), get_host(plain.likelihood.event)
    )
    np.testing.assert_array_equal(_dense(survival.a), _dense(plain.a))
    np.testing.assert_array_equal(
        get_host(survival.theta_external), get_host(plain.theta_external)
    )
    assert survival.theta_keys == plain.theta_keys
    assert [type(p) for p in survival.prior_hyperparameters] == [
        type(p) for p in plain.prior_hyperparameters
    ]
    assert [p.config for p in survival.prior_hyperparameters] == [
        p.config for p in plain.prior_hyperparameters
    ]
    eta = survival.a @ xp.asarray([0.3, -0.2])
    assert survival.evaluate_likelihood(eta) == pytest.approx(
        plain.evaluate_likelihood(eta), rel=1e-14
    )


def test_weibull_fit_matches_the_example_reference(tmp_path):
    model = SurvivalModel(
        submodels=[_regression_on(WEIBULL_EXAMPLE / "inputs", 3)],
        survival_model_config=_survival_config(
            WEIBULL_EXAMPLE,
            model="weibull",
            alpha=1.0,
            ph_alpha={"type": "gamma", "alpha": 2.0, "beta": 1.0},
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
    results = dalia.run()

    ref = WEIBULL_EXAMPLE / "reference_outputs"
    sd = np.sqrt(get_host(results["marginal_variances_latent"]))
    np.testing.assert_allclose(
        get_host(results["theta"]), np.load(ref / "theta_ref.npy"), atol=1e-5
    )
    np.testing.assert_allclose(get_host(results["x"]), np.load(ref / "x_ref.npy"), atol=1e-5)
    np.testing.assert_allclose(sd, np.load(ref / "sd_ref.npy"), atol=1e-5)


def test_the_config_is_kept_on_the_model(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, cutpoints=CUTPOINTS)
    assert model.survival_model_config.model == "piecewise_constant"
    assert model.modeltype == "Survival Model"


# --- what the constructor rejects ---------------------------------------------


def test_piecewise_constant_needs_a_baseline_submodel(tmp_path):
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    with pytest.raises(ValueError, match="baseline_submodel"):
        SurvivalModel(
            submodels=[covariates, levels],
            survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
        )
    assert covariates.a.shape == (50, 2)


@pytest.mark.parametrize("twice", ["covariates", "levels"])
def test_a_submodel_listed_twice_is_rejected(tmp_path, twice):
    """The rows of a design matrix would be taken twice."""
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    submodels = [covariates, levels, {"covariates": covariates, "levels": levels}[twice]]
    with pytest.raises(ValueError, match="more than once"):
        SurvivalModel(
            submodels=submodels,
            baseline_submodel=levels,
            survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
        )
    assert (covariates.a.shape, levels.a.shape) == ((50, 2), (4, 4))


def test_a_baseline_submodel_is_rejected_without_a_split(tmp_path):
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    with pytest.raises(ValueError, match="baseline_submodel"):
        SurvivalModel(
            submodels=[covariates],
            baseline_submodel=covariates,
            survival_model_config=_survival_config(
                tmp_path, model="weibull", **PARAMETRIC["weibull"]
            ),
        )
    assert covariates.a.shape == (50, 2)


@pytest.mark.parametrize(
    "keyword, value",
    [("likelihood_config", None), ("cutpoints", [0.0, 1.0]), ("n_intervals", 2)],
)
def test_the_removed_keywords_raise(tmp_path, keyword, value):
    """A leftover grid keyword must not be swallowed: the config's grid would win."""
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    with pytest.raises(TypeError, match="survival_model_config"):
        SurvivalModel(
            submodels=[covariates, levels],
            baseline_submodel=levels,
            survival_model_config=_survival_config(tmp_path, cutpoints=CUTPOINTS),
            **{keyword: value},
        )
    assert (covariates.a.shape, levels.a.shape) == ((50, 2), (4, 4))


def test_a_call_with_the_old_positional_order_raises(tmp_path):
    # before: SurvivalModel(submodels, baseline_submodel, likelihood_config, ...)
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    old_likelihood_config = likelihood_config.parse_config(
        {
            "type": "prop_hazards_survival",
            "baseline": {"type": "exponential"},
            "input_dir": f"{tmp_path}",
        }
    )
    with pytest.raises(TypeError, match="survival_model_config"):
        SurvivalModel([covariates, levels], levels, old_likelihood_config)
    assert (covariates.a.shape, levels.a.shape) == ((50, 2), (4, 4))


@pytest.mark.parametrize("value", [True, 4.0, "4"])
def test_n_intervals_is_still_checked_by_the_split(tmp_path, value):
    t, event, X = _simulate(n=50, seed=3)
    with pytest.raises(ValueError, match="n_intervals must be an integer of at least 1"):
        _model(tmp_path, t, event, X, n_levels=4, n_intervals=value)


def test_a_numpy_integer_is_a_valid_n_intervals(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, n_levels=5, n_intervals=np.int64(5))
    assert model.follow_up_split.cutpoints.size == 5


def test_a_numpy_array_is_a_valid_grid(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, cutpoints=np.array(CUTPOINTS))
    np.testing.assert_array_equal(model.follow_up_split.cutpoints, CUTPOINTS)


# --- baseline_submodel in the config: the model builds the submodel of the levels

GAMMA = {"type": "gamma", "alpha": 3.0, "beta": 0.5}
BETA = {"type": "beta", "alpha": 4.0, "beta": 2.0, "support": (-1.0, 1.0)}
BASELINE_SUBMODELS = {
    "regression": (RegressionSubModel, {"fixed_effects_prior_precision": 0.01}),
    "ar1": (AR1SubModel, {"phi": 0.5, "ph_phi": BETA, "tau": 3.0, "ph_tau": GAMMA}),
    "ar2": (
        AR2SubModel,
        {
            "pacf1": 0.5,
            "ph_pacf1": BETA,
            "pacf2": 0.1,
            "ph_pacf2": BETA,
            "tau": 3.0,
            "ph_tau": GAMMA,
        },
    ),
    "rw1": (RW1SubModel, {"tau": 3.0, "ph_tau": GAMMA}),
    "rw2": (RW2SubModel, {"tau": 3.0, "ph_tau": GAMMA}),
}


def _baseline_dict(name):
    return {"type": name, **copy.deepcopy(BASELINE_SUBMODELS[name][1])}


def _built(root, X, name="regression", folder="covariates", **grid):
    """Model that builds the submodel of the levels from the config."""
    grid = grid or {"cutpoints": CUTPOINTS}
    covariates = _regression(root / folder, X)
    return SurvivalModel(
        submodels=[covariates],
        survival_model_config=_survival_config(
            root, baseline_submodel=_baseline_dict(name), **grid
        ),
    )


def _by_hand(root, X, name, cutpoints=CUTPOINTS):
    """The same model with the submodel of the levels written by hand: the
    identity as design matrix and, for the random walks, the starts of the
    intervals as locations."""
    cls, settings = BASELINE_SUBMODELS[name]
    folder = root / "by_hand" / "baseline"
    _save_design(folder, np.eye(len(cutpoints)), dense=False)
    if name in ("rw1", "rw2"):
        np.save(folder / "locations.npy", np.asarray(cutpoints, dtype=float))
    config = {"type": name, "input_dir": f"{folder}", **copy.deepcopy(settings)}
    if name == "regression":
        config["n_fixed_effects"] = len(cutpoints)
    levels = cls(config=submodels_config.parse_config(config))
    covariates = _regression(root / "by_hand" / "covariates", X)
    return SurvivalModel(
        submodels=[levels, covariates],
        baseline_submodel=levels,
        survival_model_config=_survival_config(root, cutpoints=cutpoints),
        input_dir=root,
    )


def test_the_model_builds_the_submodel_of_the_levels(tmp_path):
    t, event, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    submodels = [covariates]
    model = SurvivalModel(
        submodels=submodels,
        survival_model_config=_survival_config(
            tmp_path, cutpoints=CUTPOINTS, baseline_submodel=_baseline_dict("regression")
        ),
    )

    # one free level per interval, before the submodels that were given
    row, interval, _, _ = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_allclose(_dense(model.a), np.hstack([np.eye(4)[interval], X[row]]))
    assert isinstance(model.baseline_submodel, RegressionSubModel)
    assert model.submodels == [model.baseline_submodel, covariates]
    assert model.baseline_submodel.n_latent_parameters == 4
    # the list of the caller is left as it was
    assert submodels == [covariates]


@pytest.mark.parametrize("name", list(BASELINE_SUBMODELS))
def test_the_built_submodel_is_the_one_written_by_hand(tmp_path, name):
    _, _, X = _subjects(tmp_path, n=400, seed=7)
    built = _built(tmp_path, X, name)
    by_hand = _by_hand(tmp_path, X, name)

    assert type(built.baseline_submodel) is BASELINE_SUBMODELS[name][0]
    np.testing.assert_allclose(_dense(built.a), _dense(by_hand.a))
    np.testing.assert_allclose(get_host(built.theta_external), get_host(by_hand.theta_external))
    np.testing.assert_allclose(
        _dense(built.construct_Q_prior()), _dense(by_hand.construct_Q_prior()), rtol=1e-14
    )
    if by_hand.c is None:
        assert built.c is None
    else:
        np.testing.assert_allclose(get_host(built.c), get_host(by_hand.c))
        np.testing.assert_allclose(get_host(built.e), get_host(by_hand.e))

    x, sd = _mode_and_sd(built, tmp_path)
    x_ref, sd_ref = _mode_and_sd(by_hand, tmp_path)
    np.testing.assert_allclose(x, x_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sd, sd_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["rw1", "rw2"])
def test_a_random_walk_lives_on_the_starts_of_the_intervals(tmp_path, name):
    t, _, X = _subjects(tmp_path)
    model = _built(tmp_path, X, name, n_intervals=5)

    starts = np.linspace(0.0, t.max(), 6)[:-1]
    np.testing.assert_allclose(get_host(model.baseline_submodel.locations), starts)
    np.testing.assert_allclose(model.follow_up_split.cutpoints, starts)
    assert model.baseline_submodel.n_latent_parameters == 5


def test_the_model_writes_nothing_next_to_the_inputs(tmp_path):
    _, _, X = _subjects(tmp_path)
    _save_design(tmp_path / "covariates", X, dense=False)
    before = sorted(tmp_path.rglob("*"))
    SurvivalModel(
        submodels=[_regression_on(tmp_path / "covariates", 2)],
        survival_model_config=_survival_config(
            tmp_path, cutpoints=CUTPOINTS, baseline_submodel=_baseline_dict("rw1")
        ),
    )
    assert sorted(tmp_path.rglob("*")) == before


def test_the_inputs_of_the_built_submodel_live_as_long_as_the_model(tmp_path):
    _, _, X = _subjects(tmp_path)
    model = _built(tmp_path, X, "rw1")
    folder = Path(model.baseline_submodel.config.input_dir)

    np.testing.assert_array_equal(scipy.sparse.load_npz(folder / "a.npz").toarray(), np.eye(4))
    np.testing.assert_array_equal(np.load(folder / "locations.npy"), CUTPOINTS)

    del model
    gc.collect()
    assert not folder.exists()


def test_the_number_of_free_levels_is_the_number_of_intervals(tmp_path):
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    with pytest.raises(ValueError, match="n_fixed_effects"):
        SurvivalModel(
            submodels=[covariates],
            survival_model_config=_survival_config(
                tmp_path,
                cutpoints=CUTPOINTS,
                baseline_submodel={"type": "regression", "n_fixed_effects": 3},
            ),
        )
    assert covariates.a.shape == (50, 2)


def test_the_built_submodel_can_be_the_only_one(tmp_path):
    # without submodels, y.npy is read from the folder of the config
    t, event, _ = _subjects(tmp_path, n=400, seed=7)
    model = SurvivalModel(
        submodels=[],
        survival_model_config=_survival_config(
            tmp_path, cutpoints=CUTPOINTS, baseline_submodel=_baseline_dict("regression")
        ),
    )

    _, interval, exposure, d = _split_loop(t, event, CUTPOINTS)
    np.testing.assert_allclose(_dense(model.a), np.eye(4)[interval])
    x, _ = _mode_and_sd(model, tmp_path)
    # mode of exp(b_k) with the N(0, 1 / 0.01) prior: close to events / exposure
    rate = np.bincount(interval, weights=d) / np.bincount(interval, weights=exposure)
    np.testing.assert_allclose(np.exp(x), rate, rtol=1e-3)


def test_with_a_built_submodel_the_times_come_from_the_folder_of_the_first_submodel(tmp_path):
    (tmp_path / "A").mkdir()
    t, event, X = _subjects(tmp_path / "A")
    np.save(tmp_path / "y.npy", t[::-1])
    np.save(tmp_path / "event.npy", event)
    model = _built(tmp_path, X, folder="A/covariates")

    split = model.follow_up_split
    np.testing.assert_allclose(np.bincount(split.row, weights=split.exposure), t)
    np.testing.assert_allclose(get_host(model.y), split.exposure)


def test_the_given_baseline_submodel_is_kept_on_the_model(tmp_path):
    t, event, X = _simulate(n=50, seed=3)
    model = _model(tmp_path, t, event, X, cutpoints=CUTPOINTS)
    assert model.baseline_submodel is model.submodels[1]


@pytest.mark.parametrize("name", list(PARAMETRIC))
def test_without_a_split_there_is_no_baseline_submodel(tmp_path, name):
    _, _, X = _subjects(tmp_path)
    model = SurvivalModel(
        submodels=[_regression(tmp_path / "covariates", X)],
        survival_model_config=_survival_config(tmp_path, model=name, **PARAMETRIC[name]),
    )
    assert model.baseline_submodel is None


def test_a_baseline_submodel_given_twice_is_rejected(tmp_path):
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X)
    levels = _regression(tmp_path / "baseline", np.eye(4))
    with pytest.raises(ValueError, match="either"):
        SurvivalModel(
            submodels=[covariates, levels],
            baseline_submodel=levels,
            survival_model_config=_survival_config(
                tmp_path, cutpoints=CUTPOINTS, baseline_submodel=_baseline_dict("rw1")
            ),
        )
    assert (covariates.a.shape, levels.a.shape) == ((50, 2), (4, 4))


def test_a_rejected_model_with_a_built_submodel_leaves_the_submodels_as_they_were(tmp_path):
    _, _, X = _subjects(tmp_path)
    covariates = _regression(tmp_path / "covariates", X[:-1])
    with pytest.raises(ValueError, match="one per subject"):
        SurvivalModel(
            submodels=[covariates],
            survival_model_config=_survival_config(
                tmp_path, cutpoints=CUTPOINTS, baseline_submodel=_baseline_dict("rw1")
            ),
        )
    assert covariates.a.shape == (49, 2)
