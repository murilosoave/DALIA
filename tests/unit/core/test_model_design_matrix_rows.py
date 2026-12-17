import numpy as np
import pytest
import scipy.sparse

from dalia.configs import likelihood_config, submodels_config
from dalia.core.model import Model
from dalia.submodels import RegressionSubModel


def _model(root, n_y, n_rows, dense):
    """Poisson model with one regression submodel per entry of n_rows.

    Submodel i has n_rows[i] rows and i + 2 columns, stored dense (a.npy) if
    dense[i], else sparse (a.npz). y.npy has n_y entries.
    """
    rng = np.random.default_rng(0)
    np.save(root / "y.npy", np.ones(n_y))
    submodels = []
    for i, (rows, is_dense) in enumerate(zip(n_rows, dense)):
        a = rng.normal(size=(rows, i + 2))
        (root / f"regression_{i}").mkdir()
        if is_dense:
            np.save(root / f"regression_{i}" / "a.npy", a)
        else:
            scipy.sparse.save_npz(root / f"regression_{i}" / "a.npz", scipy.sparse.csr_matrix(a))
        submodels.append(
            RegressionSubModel(
                config=submodels_config.parse_config(
                    {
                        "type": "regression",
                        "input_dir": f"{root}/regression_{i}",
                        "n_fixed_effects": i + 2,
                        "fixed_effects_prior_precision": 0.001,
                    }
                )
            )
        )
    return Model(
        submodels=submodels,
        likelihood_config=likelihood_config.parse_config({"type": "poisson", "input_dir": f"{root}"}),
    )


STORAGE = [(False, False), (True, True), (False, True), (True, False)]


@pytest.mark.parametrize("n_rows", [(6, 10), (10, 6)])
@pytest.mark.parametrize("dense", STORAGE)
def test_submodels_with_different_numbers_of_rows_are_rejected(tmp_path, n_rows, dense):
    with pytest.raises(ValueError, match="different numbers of rows") as error:
        _model(tmp_path, n_y=10, n_rows=n_rows, dense=dense)
    assert str(list(n_rows)) in str(error.value)


@pytest.mark.parametrize("dense", STORAGE)
def test_design_matrices_need_one_row_per_observation(tmp_path, dense):
    with pytest.raises(ValueError, match="6 rows but y has 10 observations"):
        _model(tmp_path, n_y=10, n_rows=(6, 6), dense=dense)


@pytest.mark.parametrize("is_dense", [False, True])
def test_a_single_submodel_needs_one_row_per_observation(tmp_path, is_dense):
    with pytest.raises(ValueError, match="6 rows but y has 10 observations"):
        _model(tmp_path, n_y=10, n_rows=(6,), dense=(is_dense,))


@pytest.mark.parametrize("dense", STORAGE)
def test_matching_design_matrices_build_the_model(tmp_path, dense):
    model = _model(tmp_path, n_y=10, n_rows=(10, 10), dense=dense)
    assert model.a.shape == (10, 5)
    assert model.n_observations == 10
