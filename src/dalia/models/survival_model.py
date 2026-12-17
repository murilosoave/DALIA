# Copyright 2024-2025 DALIA authors. All rights reserved.

import os
import shutil
import tempfile
import weakref
from pathlib import Path

import numpy as np
import scipy.sparse

from dalia import NDArray, sp, xp
from dalia.configs.likelihood_config import LikelihoodConfig
from dalia.configs.models_config import SurvivalModelConfig
from dalia.configs.submodels_config import SubModelConfig
from dalia.core.model import Model
from dalia.core.submodel import SubModel
from dalia.submodels import (
    AR1SubModel,
    AR2SubModel,
    RegressionSubModel,
    RW1SubModel,
    RW2SubModel,
    SpatioTemporalSubModel,
)
from dalia.submodels.random_walk import RandomWalkSubModel
from dalia.utils.survival import FollowUpSplit, split_follow_up

# Arguments of the constructor that became settings of the config.
_MOVED_TO_CONFIG = ("likelihood_config", "cutpoints", "n_intervals")

# Submodels the model can build for the interval levels, by the type of the
# baseline_submodel config.
_BASELINE_SUBMODELS: dict[str, type[SubModel]] = {
    "regression": RegressionSubModel,
    "ar1": AR1SubModel,
    "ar2": AR2SubModel,
    "rw1": RW1SubModel,
    "rw2": RW2SubModel,
}


class SurvivalModel(Model):
    """Proportional hazards survival model h(t | x_i) = h0(t) * exp(eta_i).

    The model setting of the config selects the baseline hazard h0:

    =================== =====================================================
    model               what the model does
    =================== =====================================================
    exponential         h0(t) = 1, inputs used as they are
    weibull             h0(t) = alpha * t^(alpha - 1), inputs used as they are
    gompertz            h0(t) = exp(alpha * t), inputs used as they are
    piecewise_constant  h0(t) = exp(b_k) for c_k < t <= c_(k+1): splits the
                        follow-up at the cutpoints c_k and fits the
                        exponential baseline on the pieces
    =================== =====================================================

    The inputs have one row per subject: y.npy holds the survival times and
    the event file the event indicators.

    With exponential, weibull and gompertz the model is a Model with the
    prop_hazards_survival likelihood and that baseline.

    With piecewise_constant the model splits the follow-up of each subject at
    the cutpoints with split_follow_up and fits the exponential proportional
    hazards model on the pieces, with the time spent in the interval in the
    place of the survival time. This is the same likelihood (the Poisson
    trick, see split_follow_up). The interval levels b_k are the latent
    parameters of the baseline submodel, which is given in one of two ways:

    - its config as baseline_submodel in survival_model_config, e.g.
      {"type": "rw1", "tau": 3.0, "ph_tau": {...}}: the model builds the
      submodel, with one level per interval;
    - the submodel itself as the baseline_submodel argument, for a design
      matrix over the intervals that is not the identity.

    Parameters
    ----------
    submodels : list[SubModel]
        The terms of the linear predictor, in the order of the latent field
        (as in Model, a spatio-temporal submodel is moved to the front). The
        design matrices have one row per subject, except the one of
        baseline_submodel. A baseline submodel that the model builds is not
        listed: it is placed before the submodels given here.
    survival_model_config : SurvivalModelConfig
        The model, the folder of the event file, the settings of the baseline
        (e.g. alpha and ph_alpha of weibull) and, for piecewise_constant, the
        grid: exactly one of cutpoints (the starts of the intervals, the first
        is 0) and n_intervals (intervals of equal width between 0 and the
        largest time), see split_follow_up. Its baseline_submodel, only with
        piecewise_constant, is the config of the submodel of the interval
        levels, without input_dir: a regression (free levels), ar1, ar2, rw1
        or rw2 submodel. The model builds it with the identity as design
        matrix, one level per interval. A random walk gets the starts of the
        intervals as locations, so tau is the precision of the increments over
        one unit of time (R-INLA: inla.coxph, control.hazard).
    baseline_submodel : SubModel, optional
        Only with piecewise_constant, in the place of baseline_submodel in the
        config: the submodel of submodels that holds the interval levels b_k.
        Its design matrix has one row per interval: the identity gives one
        level per interval, free with a RegressionSubModel and smoothed with
        an AR1SubModel.

    Attributes
    ----------
    survival_model_config : SurvivalModelConfig
        The config the model was built from.
    follow_up_split : FollowUpSplit or None
        With piecewise_constant, the pieces: subject, interval, exposure and
        event of each row of the model, and the cutpoints used. None with the
        other models.
    baseline_submodel : SubModel or None
        With piecewise_constant, the submodel of the interval levels, built by
        the model or given to it. None with the other models.

    Notes
    -----
    With piecewise_constant the design matrices of the submodels are replaced
    by their versions with one row per piece, so a submodel cannot be given to
    a second model, and each submodel can be listed once. Covariates that
    change between the intervals need the pieces to be written by hand:
    split_follow_up and a plain Model.

    A SubModel reads its inputs from a folder: the ones of a baseline submodel
    that the model builds are written to a temporary folder, which is removed
    with the model.

    The intrinsic submodels (rw1, rw2) declare their identifiability
    constraints on the levels: the sum of the levels is zero, so the submodels
    need an intercept, and with rw2 the levels have no linear trend along the
    starts of the intervals either.
    """

    def __init__(
        self,
        submodels: list[SubModel],
        survival_model_config: SurvivalModelConfig,
        baseline_submodel: SubModel | None = None,
        **kwargs,
    ) -> None:
        """Initializes the model."""
        for name in _MOVED_TO_CONFIG:
            if name in kwargs:
                raise TypeError(
                    f"SurvivalModel does not take {name}: the model and its settings "
                    "are given in survival_model_config."
                )
        if not isinstance(survival_model_config, SurvivalModelConfig):
            raise TypeError(
                "survival_model_config has to be a SurvivalModelConfig, got: "
                f"{type(survival_model_config).__name__}"
            )

        self.survival_model_config: SurvivalModelConfig = survival_model_config
        self.follow_up_split: FollowUpSplit | None = None
        self.baseline_submodel: SubModel | None = None

        model = survival_model_config.model
        if model == "piecewise_constant":
            in_config = survival_model_config.baseline_submodel is not None
            if baseline_submodel is None and not in_config:
                raise ValueError(
                    "piecewise_constant needs baseline_submodel, the submodel that "
                    "holds the interval levels: the submodel itself or its config in "
                    "survival_model_config."
                )
            if baseline_submodel is not None and in_config:
                raise ValueError(
                    "baseline_submodel is given either as a submodel or as a config "
                    "in survival_model_config, got both."
                )
            submodels = self._split_follow_up(submodels, baseline_submodel, kwargs)
        elif baseline_submodel is not None:
            raise ValueError(
                f"baseline_submodel is only used by piecewise_constant, got it with model {model!r}."
            )

        kwargs.setdefault("modeltype", "Survival Model")
        super().__init__(submodels, survival_model_config.likelihood_config, **kwargs)

    def _split_follow_up(
        self,
        submodels: list[SubModel],
        baseline_submodel: SubModel | None,
        kwargs: dict,
    ) -> list[SubModel]:
        """Split the follow-up and give every design matrix one row per piece.

        Without baseline_submodel, the submodel of the interval levels is built
        from the config. Returns the submodels of the model: the ones given,
        after the built one.
        """
        config = self.survival_model_config
        built = baseline_submodel is None
        if len({id(submodel) for submodel in submodels}) < len(submodels):
            raise ValueError(
                "A submodel is listed more than once in submodels: each submodel "
                "can be listed once, its design matrix is split once."
            )
        if not built and not any(
            submodel is baseline_submodel for submodel in submodels
        ):
            raise ValueError("baseline_submodel has to be one of the submodels.")

        # Times and events of the subjects, from the files a Model reads. Model
        # moves the spatio-temporal submodels to the front, so the last of them
        # ends up first and gives the folder of y.npy. Without submodels, it is
        # the folder of the config.
        first = next(
            (s for s in reversed(submodels) if isinstance(s, SpatioTemporalSubModel)),
            submodels[0] if submodels else None,
        )
        if "input_dir" in kwargs:
            input_dir = Path(kwargs["input_dir"])
        elif first is None:
            input_dir = Path(config.input_dir)
        else:
            input_dir = Path(os.path.dirname(first.config.input_dir))
        t: NDArray = np.load(input_dir / "y.npy")
        event: NDArray = np.load(Path(config.input_dir) / config.event)

        split = split_follow_up(
            t, event, cutpoints=config.cutpoints, n_intervals=config.n_intervals
        )

        if built:
            # A SubModel reads its inputs from a folder: the ones of the built
            # submodel are written to a temporary folder, removed with the model.
            folder = tempfile.mkdtemp(prefix="dalia_survival_baseline_")
            weakref.finalize(self, shutil.rmtree, folder, ignore_errors=True)
            baseline_submodel = _build_baseline_submodel(
                config.baseline_submodel, split.cutpoints, folder
            )
            # The list of the caller is left as it was. Model reads y.npy next
            # to the folder of its first submodel, which is now the built one.
            submodels = [baseline_submodel, *submodels]
            kwargs["input_dir"] = input_dir

        # One row per piece in every design matrix. All of them are checked
        # before any is replaced, so a rejected model leaves the submodels as
        # they were.
        pieces = []
        for i, submodel in enumerate(submodels):
            if submodel is baseline_submodel:
                rows, unit, n_rows = split.interval, "interval", split.cutpoints.size
            else:
                rows, unit, n_rows = split.row, "subject", t.size
            if submodel.a.shape[0] != n_rows:
                raise ValueError(
                    f"The design matrix of submodel {i} has {submodel.a.shape[0]} rows, "
                    f"expected one per {unit}, {n_rows}."
                )
            pieces.append(rows)
        for submodel, rows in zip(submodels, pieces):
            submodel.a = _take_rows(submodel.a, rows)

        self.follow_up_split = split
        self.baseline_submodel = baseline_submodel
        return submodels

    def _load_observations(self, input_dir: Path) -> NDArray:
        """Return the time each piece spends in its interval, or y.npy without a split."""
        if self.follow_up_split is None:
            return super()._load_observations(input_dir)
        return self.follow_up_split.exposure

    def _load_event(self, likelihood_config: LikelihoodConfig) -> NDArray | None:
        """Return the event indicator of each piece, or None without a split."""
        if self.follow_up_split is None:
            return super()._load_event(likelihood_config)
        return self.follow_up_split.event


def _build_baseline_submodel(
    config: SubModelConfig, cutpoints: NDArray, folder: str
) -> SubModel:
    """Build the submodel of the interval levels: one level per interval.

    Its inputs are written to folder: the identity as design matrix and, for a
    random walk, the starts of the intervals as locations.
    """
    n_intervals = int(cutpoints.size)
    settings = {"input_dir": folder}
    if config.type == "regression":
        if "n_fixed_effects" in config.model_fields_set and (
            config.n_fixed_effects != n_intervals
        ):
            raise ValueError(
                f"baseline_submodel has n_fixed_effects {config.n_fixed_effects}, but "
                f"there are {n_intervals} intervals: it can be left out, the model "
                "sets one level per interval."
            )
        settings["n_fixed_effects"] = n_intervals

    submodel_class = _BASELINE_SUBMODELS[config.type]
    scipy.sparse.save_npz(
        Path(folder) / "a.npz", scipy.sparse.identity(n_intervals, format="csr")
    )
    if issubclass(submodel_class, RandomWalkSubModel):
        np.save(Path(folder) / "locations.npy", np.asarray(cutpoints, dtype=float))
    return submodel_class(config=config.model_copy(update=settings))


def _take_rows(a, rows: NDArray):
    """Return the rows of the design matrix a, keeping its storage."""
    rows = xp.asarray(rows)
    if sp.sparse.issparse(a):
        return sp.sparse.csc_matrix(a.tocsr()[rows])
    return a[rows]
