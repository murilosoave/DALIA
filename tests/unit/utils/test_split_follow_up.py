import numpy as np
import pytest

from dalia.utils.survival import FollowUpSplit, split_follow_up

T = np.array([0.3, 1.2, 2.5, 0.8, 4.0, 1.7])
EVENT = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
CUTPOINTS = [0.0, 1.0, 2.0]
ROW = [0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 5, 5]
INTERVAL = [0, 0, 1, 0, 1, 2, 0, 0, 1, 2, 0, 1]
EXPOSURE = [0.3, 1.0, 0.2, 1.0, 1.0, 0.5, 0.8, 1.0, 1.0, 2.0, 1.0, 0.7]
PIECE_EVENT = [1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1]


def _assert_hand_case(split):
    np.testing.assert_array_equal(split.row, ROW)
    np.testing.assert_array_equal(split.interval, INTERVAL)
    np.testing.assert_allclose(split.exposure, EXPOSURE, rtol=1e-12)
    np.testing.assert_array_equal(split.event, PIECE_EVENT)


def _split_loop(t, event, cutpoints):
    """The split as a plain double loop over subjects and intervals."""
    ends = list(cutpoints[1:]) + [np.inf]
    row, interval, exposure, d = [], [], [], []
    for i in range(len(t)):
        for k in range(len(cutpoints)):
            if cutpoints[k] < t[i]:
                row.append(i)
                interval.append(k)
                exposure.append(min(t[i], ends[k]) - cutpoints[k])
                d.append(event[i] if t[i] <= ends[k] else 0.0)
    return np.array(row), np.array(interval), np.array(exposure), np.array(d)


def test_hand_case():
    split = split_follow_up(T, EVENT, cutpoints=CUTPOINTS)
    assert isinstance(split, FollowUpSplit)
    _assert_hand_case(split)
    np.testing.assert_array_equal(split.cutpoints, CUTPOINTS)
    assert split.row.dtype.kind == "i" and split.interval.dtype.kind == "i"
    assert split.exposure.dtype == np.float64
    assert split.event.dtype == np.float64
    assert split.cutpoints.dtype == np.float64


def test_a_time_on_a_cutpoint_belongs_to_the_interval_that_ends_there():
    split = split_follow_up([1.0, 2.0], [1, 1], cutpoints=CUTPOINTS)
    np.testing.assert_array_equal(split.row, [0, 1, 1])
    np.testing.assert_array_equal(split.interval, [0, 0, 1])
    np.testing.assert_array_equal(split.exposure, [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(split.event, [1.0, 0.0, 1.0])


def test_one_interval_is_the_exponential_model():
    split = split_follow_up(T, EVENT, cutpoints=[0.0])
    np.testing.assert_array_equal(split.row, np.arange(6))
    np.testing.assert_array_equal(split.interval, np.zeros(6))
    np.testing.assert_array_equal(split.exposure, T)
    np.testing.assert_array_equal(split.event, EVENT)


def test_an_interval_nobody_reaches_gets_no_piece():
    split = split_follow_up(T, EVENT, cutpoints=[0.0, 1.0, 2.0, 100.0])
    _assert_hand_case(split)
    assert split.cutpoints.shape == (4,)


@pytest.mark.parametrize("n_intervals", [4, np.int64(4)])
def test_n_intervals_gives_equal_widths_up_to_the_largest_time(n_intervals):
    split = split_follow_up(T, EVENT, n_intervals=n_intervals)
    np.testing.assert_allclose(split.cutpoints, [0.0, 1.0, 2.0, 3.0], rtol=1e-15)
    expected = split_follow_up(T, EVENT, cutpoints=[0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(split.row, expected.row)
    np.testing.assert_array_equal(split.interval, expected.interval)
    np.testing.assert_allclose(split.exposure, expected.exposure, rtol=1e-12)
    np.testing.assert_array_equal(split.event, expected.event)


def test_subjects_tied_at_the_largest_time_end_the_last_interval():
    split = split_follow_up([4.0, 4.0, 4.0, 1.0], [0, 0, 1, 1], n_intervals=4)
    np.testing.assert_array_equal(np.bincount(split.row), [4, 4, 4, 1])
    assert np.all(split.exposure > 0)
    np.testing.assert_array_equal(np.bincount(split.row, split.event), [0, 0, 1, 1])


def test_matches_a_plain_loop_and_keeps_time_and_events_per_subject():
    rng = np.random.default_rng(0)
    t = rng.exponential(size=500)
    t = np.where(rng.random(500) < 0.3, np.ceil(t * 2) / 2, t)  # 30% on a half unit
    event = rng.binomial(1, 0.7, size=500).astype(float)
    cutpoints = np.array([0.0, 0.5, 1.0, 2.0])
    split = split_follow_up(t, event, cutpoints=cutpoints)

    row, interval, exposure, d = _split_loop(t, event, cutpoints)
    np.testing.assert_array_equal(split.row, row)
    np.testing.assert_array_equal(split.interval, interval)
    np.testing.assert_allclose(split.exposure, exposure, rtol=1e-15)
    np.testing.assert_array_equal(split.event, d)

    assert np.all(split.exposure > 0)
    assert np.all(np.diff(split.row) >= 0)
    np.testing.assert_allclose(np.bincount(split.row, split.exposure), t, rtol=1e-12)
    np.testing.assert_array_equal(np.bincount(split.row, split.event), event)


@pytest.mark.parametrize(
    "t, event",
    [
        (list(T), list(EVENT)),
        (T.reshape(-1, 1), EVENT.reshape(-1, 1)),
        (T, EVENT.astype(bool)),
        (T, EVENT.astype(int)),
    ],
)
def test_other_forms_of_the_same_input(t, event):
    _assert_hand_case(split_follow_up(t, event, cutpoints=np.array(CUTPOINTS)))


def test_integer_times():
    split = split_follow_up(np.array([1, 3]), [1, 0], cutpoints=[0, 2])
    np.testing.assert_array_equal(split.exposure, [1.0, 2.0, 1.0])
    assert split.exposure.dtype == np.float64


def test_inputs_are_not_modified():
    t, event, cutpoints = T.copy(), EVENT.copy(), np.array(CUTPOINTS)
    split_follow_up(t, event, cutpoints=cutpoints)
    np.testing.assert_array_equal(t, T)
    np.testing.assert_array_equal(event, EVENT)
    np.testing.assert_array_equal(cutpoints, CUTPOINTS)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"cutpoints": CUTPOINTS, "n_intervals": 3},
        {"cutpoints": []},
        {"cutpoints": [0.5, 1.0]},
        {"cutpoints": [0.0, 1.0, 1.0]},
        {"cutpoints": [0.0, 2.0, 1.0]},
        {"cutpoints": [0.0, np.inf]},
        {"cutpoints": [0.0, np.nan]},
        {"n_intervals": 0},
        {"n_intervals": -1},
        {"n_intervals": 2.5},
        {"n_intervals": True},
    ],
)
def test_bad_grid_raises(kwargs):
    with pytest.raises(ValueError):
        split_follow_up(T, EVENT, **kwargs)


@pytest.mark.parametrize(
    "t, event",
    [
        ([1.0, 0.0], [1, 0]),
        ([1.0, -2.0], [1, 0]),
        ([1.0, np.nan], [1, 0]),
        ([1.0, np.inf], [1, 0]),
        ([1.0, 2.0], [1, 2]),
        ([1.0, 2.0], [1, 0.5]),
        ([1.0, 2.0], [1, np.nan]),
        ([1.0, 2.0], [1]),
        ([], []),
    ],
)
@pytest.mark.parametrize("grid", [{"cutpoints": [0.0, 1.0]}, {"n_intervals": 2}])
def test_bad_data_raises(t, event, grid):
    with pytest.raises(ValueError):
        split_follow_up(t, event, **grid)


@pytest.mark.parametrize("grid", [{"cutpoints": [0.0, 1.0]}, {"n_intervals": 2}])
def test_no_subjects_raises(grid):
    with pytest.raises(ValueError, match="at least one subject"):
        split_follow_up([], [], **grid)
