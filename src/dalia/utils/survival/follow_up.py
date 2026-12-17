# Copyright 2024-2025 DALIA authors. All rights reserved.

from dataclasses import dataclass

import numpy as np


@dataclass
class FollowUpSplit:
    """The pieces of the follow-up of the subjects, see split_follow_up.

    Attributes
    ----------
    row : np.ndarray
        Subject of each piece, integer. Shape (N,).
    interval : np.ndarray
        Interval of each piece, integer. Shape (N,).
    exposure : np.ndarray
        Time of the subject spent in the interval of each piece, all > 0.
        Shape (N,).
    event : np.ndarray
        Event indicator of each piece: the one of the subject on its last
        piece, 0 on the others. Shape (N,).
    cutpoints : np.ndarray
        The grid that was used, the starts of the intervals. Shape (K,).
    """

    row: np.ndarray
    interval: np.ndarray
    exposure: np.ndarray
    event: np.ndarray
    cutpoints: np.ndarray


def split_follow_up(
    t,
    event,
    cutpoints=None,
    n_intervals: int | None = None,
) -> FollowUpSplit:
    """Split the follow-up of each subject at the cutpoints.

    Interval k is (c_k, c_(k+1)] and the last interval is open. Subject i gets
    one piece for every interval k with c_k < t_i. A time on a cutpoint belongs
    to the interval that ends there, so no piece has zero exposure.

    Parameters
    ----------
    t : array_like
        Survival times of the subjects, finite and strictly positive. Shape (n,)
        (a column is flattened).
    event : array_like
        Event indicators of the subjects, 0 or 1. Shape (n,).
    cutpoints : array_like, optional
        Starts of the intervals, finite and strictly increasing, the first is
        0. Shape (K,). Exactly one of cutpoints and n_intervals is given.
    n_intervals : int, optional
        Number of intervals of equal width between 0 and the largest time.
        The cutpoints are then linspace(0, max(t), n_intervals + 1)[:-1].

    Returns
    -------
    split : FollowUpSplit
        The pieces, ordered by subject, then by interval, and the grid used.
        Host (numpy) arrays.

    Raises
    ------
    ValueError
        If the grid or the data do not follow the rules above.

    Notes
    -----
    With a piecewise constant baseline hazard exp(b_k) on interval k and the
    linear predictor eta_ik = eta_i + b_k on piece k of subject i, the survival
    log-likelihood of subject i is

        sum_k [ d_ik * eta_ik - exposure_ik * exp(eta_ik) ],

    where d_ik is the event of the piece. This is the log-likelihood of the
    exponential proportional hazards model on the pieces, with the exposure in
    the place of the time. The Poisson log-likelihood of
    d_ik ~ Poisson(exposure_ik * exp(eta_ik)) is the same up to the constant
    sum d_ik * log(exposure_ik).

    Examples
    --------
    >>> split = split_follow_up(t, event, n_intervals=4)
    >>> a_covariates = X[split.row]
    >>> a_baseline = np.eye(len(split.cutpoints))[split.interval]

    In DALIA, split.exposure is saved as y.npy and split.event as event.npy,
    a_covariates and a_baseline are the design matrices of two submodels, and
    the likelihood is prop_hazards_survival with baseline exponential.
    """
    t = np.asarray(t, dtype=float).ravel()
    event = np.asarray(event, dtype=float).ravel()

    if (cutpoints is None) == (n_intervals is None):
        raise ValueError("Give exactly one of cutpoints and n_intervals.")

    if t.size == 0:
        raise ValueError("t must contain at least one subject.")
    if event.shape != t.shape:
        raise ValueError(
            f"t and event must have the same length, got {t.size} and {event.size}."
        )
    if not np.all(np.isfinite(t)) or not np.all(t > 0):
        raise ValueError("t must be finite and strictly positive.")
    if not np.all((event == 0) | (event == 1)):
        raise ValueError("event must contain only 0 and 1.")

    if cutpoints is not None:
        cutpoints = np.array(cutpoints, dtype=float)
        if cutpoints.ndim != 1 or cutpoints.size == 0:
            raise ValueError("cutpoints must be a non-empty one-dimensional array.")
        if not np.all(np.isfinite(cutpoints)):
            raise ValueError("cutpoints must be finite.")
        if cutpoints[0] != 0.0:
            raise ValueError("cutpoints must start at 0.")
        if not np.all(np.diff(cutpoints) > 0):
            raise ValueError("cutpoints must be strictly increasing.")
    else:
        if (
            isinstance(n_intervals, (bool, np.bool_))
            or not isinstance(n_intervals, (int, np.integer))
            or n_intervals < 1
        ):
            raise ValueError("n_intervals must be an integer of at least 1.")
        cutpoints = np.linspace(0.0, t.max(), int(n_intervals) + 1)[:-1]

    # (c_k, c_(k+1)]: the last interval of each subject
    last = np.searchsorted(cutpoints, t, side="left") - 1

    n_pieces = last + 1
    row = np.repeat(np.arange(t.size), n_pieces)
    first_piece = np.cumsum(n_pieces) - n_pieces
    interval = np.arange(row.size) - np.repeat(first_piece, n_pieces)

    ends = np.append(cutpoints[1:], np.inf)
    exposure = np.minimum(t[row], ends[interval]) - cutpoints[interval]

    piece_event = np.where(interval == last[row], event[row], 0.0)

    return FollowUpSplit(
        row=row,
        interval=interval,
        exposure=exposure,
        event=piece_event,
        cutpoints=cutpoints,
    )
