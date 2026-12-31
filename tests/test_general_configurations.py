"""General trispectrum configurations: input 2 on shells (k3, k4) across the same diagonal."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum
from reference_trispectrum import brute


SHAPE = (16, 16, 16)


def test_general_configuration_matches_brute_force():
    rng = np.random.default_rng(4)
    grid = cryospectra.FrequencyGrid(SHAPE)
    x1, x2 = rng.standard_normal(SHAPE), rng.standard_normal(SHAPE)
    sums = BinnedTrispectrum(grid, 1, 2, 1, 3)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    expected, counts = brute(x1, x2, grid, 1, 2, 1, 3)
    n_points = np.prod(SHAPE)
    np.testing.assert_allclose(np.asarray(sums.cross) * n_points**2, expected, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(np.asarray(sums.n_quadrilaterals), counts)
    # no pairings across different shells: the disconnected cross term vanishes
    np.testing.assert_allclose(np.asarray(sums.disconnected_cross), 0.0)
    np.testing.assert_allclose(np.asarray(sums.n_disconnected), 0.0)


@pytest.mark.parametrize("swap", [False, True])
def test_matching_shells_reproduce_the_diagonal(swap):
    rng = np.random.default_rng(5)
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    r1, r2 = (jnp.fft.rfftn(rng.standard_normal((16, 16, 16))) for _ in range(2))
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    s1, s2 = s1[:4], s2[:4]
    diagonal = BinnedTrispectrum(grid, s1, s2)(r1, r2)
    general = BinnedTrispectrum(grid, s1, s2, *((s2, s1) if swap else (s1, s2)))(r1, r2)
    for name in (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
        "n_quadrilaterals",
        "n_disconnected",
    ):
        np.testing.assert_allclose(
            getattr(general, name), getattr(diagonal, name), rtol=1e-12, atol=1e-12
        )


def test_general_configurations_with_pairs_match_single_pairs():
    rng = np.random.default_rng(6)
    grid = cryospectra.FrequencyGrid(SHAPE)
    stack = jnp.stack([jnp.fft.rfftn(rng.standard_normal(SHAPE)) for _ in range(3)])
    estimator = BinnedTrispectrum(grid, 1, 2, 1, 3)
    pairs = np.triu_indices(3, 1)
    many = estimator(stack, None, pairs=pairs)
    for k, (i, j) in enumerate(zip(*pairs, strict=True)):
        single = estimator(stack[i], stack[j])
        np.testing.assert_allclose(many.cross[k], single.cross, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(many.self_2[k], single.self_2, rtol=1e-10, atol=1e-12)
