import numpy as np

from dalia import xp
from dalia.configs.likelihood_config import BASELINE_CONFIGS, ExponentialBaselineConfig
from dalia.likelihoods.survival_baselines import (
    BASELINES,
    ExponentialBaseline,
    SurvivalBaseline,
)
from dalia.utils import get_host


def test_registries_have_the_same_keys():
    assert set(BASELINES) == set(BASELINE_CONFIGS)
    assert all(issubclass(cls, SurvivalBaseline) for cls in BASELINES.values())


def test_exponential_baseline():
    baseline = BASELINES["exponential"](ExponentialBaselineConfig(type="exponential"))
    assert isinstance(baseline, ExponentialBaseline)
    t = xp.asarray([0.5, 1.0, 7.25])
    theta = xp.array([])
    log_h0 = baseline.log_hazard(t, theta)
    H0 = baseline.cumulative_hazard(t, theta)
    assert isinstance(log_h0, xp.ndarray) and isinstance(H0, xp.ndarray)
    np.testing.assert_array_equal(get_host(log_h0), np.zeros(3))
    np.testing.assert_array_equal(get_host(H0), np.array([0.5, 1.0, 7.25]))
