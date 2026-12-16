"""Checks of the synthetic data generators of the integration tests.

The finite element matrices of `data_generators.py` are compared to the ones
assembled by scikit-fem (skipped if it is not installed) and to the temporal
matrices provided with the examples.
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from .data_generators import (
    planar_mesh,
    projection_matrix,
    spatial_fem_matrices,
    temporal_fem_matrices,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

# The matrices are equal up to the round-off of the assembly
RTOL = 1e-12

# Meshes of the integration tests, and a mesh with different sizes in x and y
MESH_SIZES = [(8, 8), (10, 10), (15, 15), (16, 16), (7, 13)]


def _max_rel_diff(mat, ref) -> float:
    """Largest entry of `mat - ref`, relative to the largest entry of `ref`."""
    mat, ref = sp.csr_matrix(mat), sp.csr_matrix(ref)
    return abs(mat - ref).max() / abs(ref).max()


def _lumped(mass_matrix):
    """Lumped (row sum) version of a consistent mass matrix."""
    return sp.diags(np.asarray(mass_matrix.sum(axis=1)).ravel())


@pytest.mark.parametrize("nx, ny", MESH_SIZES)
def test_spatial_matrices_against_scikit_fem(nx, ny):
    skfem = pytest.importorskip("skfem")
    from skfem.models.poisson import laplace, mass

    nodes, triangles = planar_mesh(nx, ny)
    c0, g1, g2, g3 = spatial_fem_matrices(nodes, triangles)

    mesh = skfem.MeshTri(nodes.T.copy(), triangles.T.copy())
    basis = skfem.Basis(mesh, skfem.ElementTriP1())
    c0_ref = _lumped(mass.assemble(basis))
    g1_ref = laplace.assemble(basis)
    c0_inv = sp.diags(1.0 / c0_ref.diagonal())
    g2_ref = g1_ref @ c0_inv @ g1_ref
    g3_ref = g2_ref @ c0_inv @ g1_ref

    assert _max_rel_diff(c0, c0_ref) <= RTOL
    assert _max_rel_diff(g1, g1_ref) <= RTOL
    assert _max_rel_diff(g2, g2_ref) <= RTOL
    assert _max_rel_diff(g3, g3_ref) <= RTOL


@pytest.mark.parametrize("nx, ny", MESH_SIZES)
def test_projection_matrix_against_scikit_fem(nx, ny):
    skfem = pytest.importorskip("skfem")

    nodes, triangles = planar_mesh(nx, ny)
    locations = np.random.default_rng(0).uniform(0.0, 1.0, size=(500, 2))
    # . the nodes are projected too, as in the spatio-temporal tests
    locations = np.vstack((nodes, locations))
    a = projection_matrix(nodes, nx, ny, locations)

    mesh = skfem.MeshTri(nodes.T.copy(), triangles.T.copy())
    basis = skfem.Basis(mesh, skfem.ElementTriP1())
    a_ref = basis.probes(locations.T.copy())

    assert _max_rel_diff(a, a_ref) <= RTOL


@pytest.mark.parametrize("nt, dt", [(6, 1.0), (10, 1.0), (12, 1.0), (9, 0.37)])
def test_temporal_matrices_against_scikit_fem(nt, dt):
    skfem = pytest.importorskip("skfem")
    from skfem.models.poisson import laplace, mass

    m0, _, m2 = temporal_fem_matrices(nt, dt)

    mesh = skfem.MeshLine(np.arange(nt) * dt)
    basis = skfem.Basis(mesh, skfem.ElementLineP1())

    assert _max_rel_diff(m0, _lumped(mass.assemble(basis))) <= RTOL
    assert _max_rel_diff(m2, laplace.assemble(basis)) <= RTOL


@pytest.mark.parametrize("example", ["gst_small", "pst_small", "gst_medium"])
def test_temporal_matrices_against_examples(example):
    """The generator reproduces the temporal matrices provided with the examples."""
    input_dir = EXAMPLES_DIR / example / "inputs_spatio_temporal"
    m0_ref, m1_ref, m2_ref = (
        sp.load_npz(input_dir / f"{name}.npz") for name in ("m0", "m1", "m2")
    )

    # The examples use a unit time step
    m0, m1, m2 = temporal_fem_matrices(nt=m0_ref.shape[0], dt=1.0)

    assert _max_rel_diff(m0, m0_ref) <= RTOL
    assert _max_rel_diff(m1, m1_ref) <= RTOL
    assert _max_rel_diff(m2, m2_ref) <= RTOL
