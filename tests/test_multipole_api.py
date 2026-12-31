"""Multipoles in the functions (`basis=`) and the trispectrum in multipoles."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleTrispectrum,
    estimate_polyspectrum,
)
from reference_multipoles import _routes, full_grid_shells


SHAPE = (16, 16, 16)


@pytest.fixture(scope="module")
def maps():
    rng = np.random.default_rng(131)
    x1 = rng.standard_normal(SHAPE) ** 2  # non-Gaussian: a connected trispectrum
    return jnp.fft.rfftn(x1), jnp.fft.rfftn(x1 + 0.5 * rng.standard_normal(SHAPE))


@pytest.mark.parametrize("configuration", [(1, 2), (2, 2), (1, 2, 2, 3), (1, 2, 2, 1)])
def test_multipole_counts_are_the_binned_counts_over_every_bin(maps, configuration):
    grid = cryospectra.FrequencyGrid(SHAPE)
    multipoles = MultipoleTrispectrum(grid, *configuration, basis=HarmonicBasis(max_l=1))(*maps)
    binned = BinnedTrispectrum(grid, *configuration)(*maps)
    assert float(multipoles.n_quadrilaterals) == float(jnp.sum(binned.n_quadrilaterals))


@pytest.mark.parametrize("shells", [(0, 1, 1), (1, 1, 1), (0, 1, 2)])
def test_free_fourth_leg_counts_match_brute_force(maps, shells):
    k1, k2, k3 = shells
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = MultipoleTrispectrum(grid, k1, k2, k3, basis=HarmonicBasis(max_l=1))(*maps)
    shell, k = full_grid_shells(SHAPE)
    first, second = _routes(shell, k, SHAPE, k1, k2), _routes(shell, k, SHAPE, k3, "all")
    expected = sum(len(v) * len(second.get(K, [])) for K, v in first.items())
    assert float(sums.n_quadrilaterals) == expected


@pytest.mark.parametrize("configuration", [(1, 2), (1, 2, 2, 3)])
def test_monopole_trispectrum_is_the_count_weighted_binned_trispectrum(maps, configuration):
    grid = cryospectra.FrequencyGrid(SHAPE)
    r1 = maps[0]
    multipoles = MultipoleTrispectrum(grid, *configuration)(r1, r1)  # monopole first
    binned = BinnedTrispectrum(grid, *configuration)(r1, r1)
    values, counts = np.asarray(estimate_polyspectrum(binned)), np.asarray(binned.n_quadrilaterals)
    keep = counts > 0
    expected = np.sum(values[keep] * counts[keep]) / np.sum(counts[keep])
    np.testing.assert_allclose(float(estimate_polyspectrum(multipoles)[0]), expected, rtol=1e-9)


def test_functions_match_the_estimators(maps):
    r1, r2 = maps
    grid = cryospectra.FrequencyGrid(SHAPE)
    for shells in ((1, 2), (0, 1, 1), (1, 2, 2, 3)):
        np.testing.assert_allclose(
            cryospectra.trispectrum(r1, grid, *shells, basis=HarmonicBasis(max_l=1)),
            estimate_polyspectrum(
                MultipoleTrispectrum(grid, *shells, basis=HarmonicBasis(max_l=1))(r1, r1)
            ),
            rtol=1e-12,
            equal_nan=True,
        )
    stack = jnp.stack([r1, r2])
    batched = cryospectra.trispectrum(stack, grid, 1, 2, basis=HarmonicBasis(max_l=1))
    np.testing.assert_allclose(
        batched[1],
        cryospectra.trispectrum(r2, grid, 1, 2, basis=HarmonicBasis(max_l=1)),
        rtol=1e-12,
    )
    # choosing multipoles is indexing, by the names the estimator lists
    estimator = MultipoleTrispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=1))
    sums = estimator(r1, r2)
    values = cryospectra.estimate_polyspectrum(sums, normalization="power", connected=False)
    i = estimator.multipole_names.index("l=(1,1,0)")
    expected = sums.cross[i] / np.sqrt(sums.self_1[0] * sums.self_2[0])  # monopole's self sums
    np.testing.assert_allclose(values[i], expected, rtol=1e-12)
    # the bispectrum functions too, binned without a basis, in multipoles with one
    full = cryospectra.bispectrum(r1, grid, 1, 2, basis=HarmonicBasis(max_l=2))
    low = cryospectra.bispectrum(r1, grid, 1, 2, basis=HarmonicBasis(max_l=1))
    np.testing.assert_allclose(low, full[..., : low.shape[-1]], rtol=1e-12)


def test_shell_arguments_with_a_basis(maps):
    r1, _ = maps
    grid = cryospectra.FrequencyGrid(SHAPE)
    with pytest.raises(ValueError, match="omit `shell_3`"):
        cryospectra.bispectrum(r1, grid, 1, 2, 2, basis=HarmonicBasis(max_l=1))
    with pytest.raises(ValueError, match="or a `basis`"):
        cryospectra.bispectrum(r1, grid, 1, 2)
