"""Generate the data, the inputs and the reference solution of the piecewise constant PH example.

Simulates right-censored data from the proportional hazards model with a piecewise
constant baseline,

    h(t | x) = exp(b_k + eta),   c_k < t <= c_(k+1),   eta = A @ x,

and splits the follow-up of every subject with dalia.utils.survival.split_follow_up
into one piece per interval the subject lives through. The model is then fitted as
the exponential baseline on the pieces, with the exposure in the place of the time.
Writes, next to this script,

    data.csv                         one row per subject, columns time, event, x1, x2
                                     (event: 1 = observed, 0 = right censored)
    y.npy                            exposure of each piece
    event.npy                        event indicator of each piece
    inputs_covariates/a.npz          covariates repeated on the pieces, columns
                                     (x1, x2), no intercept
    inputs_baseline/a.npz            interval indicators of the pieces, one column
                                     per interval
    subjects/y.npy                   survival time of each subject
    subjects/event.npy               event indicator of each subject
    subjects/inputs_covariates/a.npz covariates, one row per subject
    subjects/inputs_baseline/a.npz   identity, one row per interval, for a baseline
                                     submodel written by hand
    reference_outputs/x_ref.npy      mode of (x1, x2, b_0, ..., b_3)
    reference_outputs/sd_ref.npy     standard deviations of the Gaussian approximation
                                     at the mode

The files in subjects/ are the inputs of run_survival_model.py, where
dalia.models.SurvivalModel does the split itself and builds the submodel of
the interval levels. The identity in subjects/inputs_baseline is only needed
when that submodel is written by hand and given to the model.

The reference does not use DALIA. It splits the follow-up with its own plain loop
(exposure in the interval, event indicator of the piece), and finds the mode of the
Poisson-form log-likelihood

    sum_ik [ d_ik * (eta_i + b_k) - exposure_ik * exp(eta_i + b_k) ]

with the priors x_j ~ N(0, 1 / PRIOR_PRECISION) and b_k ~ N(0, 1 / PRIOR_PRECISION)
by a plain Newton iteration. There are no hyperparameters.

Needs numpy, scipy and DALIA (for split_follow_up). Run:  python generate_inputs.py
"""

from pathlib import Path

import numpy as np
import scipy.sparse as sparse

from dalia.utils.survival import split_follow_up

BASE_DIR = Path(__file__).resolve().parent

SEED = 20261209
N = 2000
BETA_TRUE = (0.5, -0.7)  # x1, x2; no intercept, the b_k are the intercepts
CUTPOINTS = (0.0, 0.5, 1.0, 2.0)  # start of each interval; the last one is open
LOG_RATES_TRUE = (-0.5, 0.0, 0.4, 0.8)  # b_k
DROPOUT_RATE = 0.1  # rate of the exponential random drop-out time
STUDY_END = 4.0  # administrative censoring time

PRIOR_PRECISION = 0.001  # for the coefficients and for the b_k


def simulate(n: int, seed: int) -> np.ndarray:
    """Right-censored piecewise constant PH data, columns time, event, x1, x2."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.binomial(1, 0.5, size=n)
    eta = BETA_TRUE[0] * x1 + BETA_TRUE[1] * x2

    cutpoints = np.array(CUTPOINTS)
    rates = np.exp(np.array(LOG_RATES_TRUE))
    # Cumulative baseline hazard at the cutpoints; H(T) = E * exp(-eta), E ~ Exp(1),
    # inverted within the interval that contains the target value.
    h_cut = np.concatenate([[0.0], np.cumsum(rates[:-1] * np.diff(cutpoints))])
    target = rng.exponential(size=n) * np.exp(-eta)
    k = np.searchsorted(h_cut, target, side="right") - 1
    t_event = cutpoints[k] + (target - h_cut[k]) / rates[k]

    t_cens = np.minimum(rng.exponential(scale=1.0 / DROPOUT_RATE, size=n), STUDY_END)
    return np.column_stack(
        [np.minimum(t_event, t_cens), (t_event <= t_cens).astype(int), x1, x2]
    )


def split_loop(time, event):
    """One piece per subject and interval the subject lives through, by plain loops.

    Interval k is (c_k, c_(k+1)]; the last interval is open. Returns the subject,
    the interval, the exposure and the event indicator of each piece.
    """
    ends = list(CUTPOINTS[1:]) + [np.inf]
    row, interval, exposure, d = [], [], [], []
    for i in range(time.size):
        for k in range(len(CUTPOINTS)):
            if CUTPOINTS[k] < time[i]:
                row.append(i)
                interval.append(k)
                exposure.append(min(time[i], ends[k]) - CUTPOINTS[k])
                d.append(event[i] if time[i] <= ends[k] else 0.0)
    return np.array(row), np.array(interval), np.array(exposure), np.array(d)


def reference(x_design, time, event):
    """Mode and standard deviations of (x1, x2, b_0, ..., b_(K-1)) by Newton."""
    n_intervals = len(CUTPOINTS)
    row, interval, exposure, d = split_loop(time, event)
    indicators = np.zeros((row.size, n_intervals))
    indicators[np.arange(row.size), interval] = 1.0
    a = np.hstack([x_design[row], indicators])
    q_prior = PRIOR_PRECISION * np.eye(a.shape[1])

    x = np.zeros(a.shape[1])
    for _ in range(100):
        w = exposure * np.exp(a @ x)
        step = np.linalg.solve(
            q_prior + a.T @ (a * w[:, None]), a.T @ (d - w) - q_prior @ x
        )
        x = x + step
        if np.max(np.abs(step)) < 1e-12:
            break
    else:
        raise RuntimeError("Newton iteration did not converge")
    w = exposure * np.exp(a @ x)
    q_cond = q_prior + a.T @ (a * w[:, None])
    return x, np.sqrt(np.diag(np.linalg.inv(q_cond))), interval, d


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
    x_design = np.column_stack([x1, x2])

    # One piece per subject and interval: every design matrix gets one row per piece
    split = split_follow_up(time, event, cutpoints=CUTPOINTS)
    n_intervals = len(split.cutpoints)

    (BASE_DIR / "inputs_covariates").mkdir(exist_ok=True)
    (BASE_DIR / "inputs_baseline").mkdir(exist_ok=True)
    (BASE_DIR / "reference_outputs").mkdir(exist_ok=True)

    np.save(BASE_DIR / "y.npy", split.exposure)
    np.save(BASE_DIR / "event.npy", split.event)
    sparse.save_npz(
        BASE_DIR / "inputs_covariates" / "a.npz",
        sparse.csr_matrix(x_design[split.row]),
    )
    sparse.save_npz(
        BASE_DIR / "inputs_baseline" / "a.npz",
        sparse.csr_matrix(np.eye(n_intervals)[split.interval]),
    )

    # One row per subject, for SurvivalModel (run_survival_model.py)
    subjects = BASE_DIR / "subjects"
    (subjects / "inputs_covariates").mkdir(parents=True, exist_ok=True)
    (subjects / "inputs_baseline").mkdir(exist_ok=True)
    np.save(subjects / "y.npy", time)
    np.save(subjects / "event.npy", event)
    sparse.save_npz(
        subjects / "inputs_covariates" / "a.npz", sparse.csr_matrix(x_design)
    )
    sparse.save_npz(
        subjects / "inputs_baseline" / "a.npz",
        sparse.identity(n_intervals, format="csr"),
    )

    x_ref, sd_ref, interval, d = reference(x_design, time, event)
    np.save(BASE_DIR / "reference_outputs" / "x_ref.npy", x_ref)
    np.save(BASE_DIR / "reference_outputs" / "sd_ref.npy", sd_ref)

    print(f"n = {len(time)}, events = {int(event.sum())}, pieces = {split.row.size}")
    events_per_interval = [int(d[interval == k].sum()) for k in range(len(CUTPOINTS))]
    print(f"events per interval: {events_per_interval}")
    print(f"latent mode:      {x_ref}")
    print(f"latent sd:        {sd_ref}")


if __name__ == "__main__":
    main()
