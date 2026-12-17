"""Model subclasses can build the observations in memory instead of reading files."""

import numpy as np
import scipy.sparse

from dalia.configs import likelihood_config, submodels_config
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel
from dalia.utils import get_host

Y = np.array([0.4, 1.5, 0.7, 2.0])
EVENT = np.array([1.0, 0.0, 0.0, 1.0])


class InMemoryModel(Model):
    def _load_observations(self, input_dir):
        return Y

    def _load_event(self, likelihood_config):
        return EVENT


def _build(root, model_class):
    (root / "regression").mkdir()
    scipy.sparse.save_npz(root / "regression" / "a.npz", scipy.sparse.csr_matrix(np.ones((4, 1))))
    regression = RegressionSubModel(
        config=submodels_config.parse_config(
            {
                "type": "regression",
                "input_dir": f"{root}/regression",
                "n_fixed_effects": 1,
                "fixed_effects_prior_precision": 0.001,
            }
        )
    )
    return model_class(
        submodels=[regression],
        likelihood_config=likelihood_config.parse_config(
            {"type": "prop_hazards_survival", "baseline": {"type": "exponential"}, "input_dir": f"{root}"}
        ),
    )


def test_a_subclass_can_give_y_and_the_event_in_memory(tmp_path):
    # no y.npy and no event.npy on disk
    model = _build(tmp_path, InMemoryModel)
    np.testing.assert_array_equal(get_host(model.y), Y)
    np.testing.assert_array_equal(get_host(model.likelihood.event), EVENT)
    assert model.n_observations == 4


def test_the_model_reads_y_and_the_event_from_the_files(tmp_path):
    np.save(tmp_path / "y.npy", 2 * Y)
    np.save(tmp_path / "event.npy", 1 - EVENT)
    model = _build(tmp_path, Model)
    np.testing.assert_array_equal(get_host(model.y), 2 * Y)
    np.testing.assert_array_equal(get_host(model.likelihood.event), 1 - EVENT)
