"""The statistics as functions: single inputs, batches and pairs, against the estimators."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedPowerspectrum,
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)
from reference_trispectrum import brute


DEGREE_1 = HarmonicBasis(max_l=1)
DEGREE_2 = HarmonicBasis(max_l=2)


SHAPE = (16, 16, 16)


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(7)
    base = rng.standard_normal(SHAPE) ** 2
    stack = jnp.stack([jnp.fft.rfftn(base + 0.4 * rng.standard_normal(SHAPE)) for _ in range(3)])
    grid = cryospectra.FrequencyGrid(SHAPE, 1.3)
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    return stack, grid, s1[:3], s2[:3]


def test_powerspectrum_and_fsc(setup):
    stack, grid, _, _ = setup
    np.testing.assert_allclose(
        cryospectra.powerspectrum(stack[0], grid),
        estimate_polyspectrum(BinnedPowerspectrum(grid)(stack[0])),
    )
    batch = cryospectra.powerspectrum(stack, grid)
    assert batch.shape == (3, grid.n_shells)
    np.testing.assert_allclose(batch[2], cryospectra.powerspectrum(stack[2], grid), rtol=1e-12)
    single = cryospectra.fsc(stack[0], stack[1], grid)
    np.testing.assert_allclose(
        single, correlate_shells(BinnedPowerspectrum(grid)(stack[0], stack[1]))
    )
    matched = cryospectra.fsc(stack, stack[::-1], grid)  # pairs (0, 2), (1, 1), (2, 0)
    np.testing.assert_allclose(matched[0], cryospectra.fsc(stack[0], stack[2], grid), rtol=1e-12)
    within = cryospectra.fsc(stack, None, grid, pairs=np.triu_indices(3, 1))
    np.testing.assert_allclose(within[0], single, rtol=1e-12)


def test_tsc_connected_multipoles_and_batches(setup):
    stack, grid, s1, s2 = setup
    plain = cryospectra.tsc(stack[0], stack[1], grid, s1, s2)
    sums = BinnedTrispectrum(grid, s1, s2)(stack[0], stack[1])
    np.testing.assert_allclose(plain, correlate_shells(sums))
    np.testing.assert_allclose(
        cryospectra.tsc(stack[0], stack[1], grid, s1, s2, connected=True),
        correlate_shells(sums, connected=True),
    )
    within = cryospectra.tsc(stack, None, grid, s1, s2, connected=True, pairs=np.triu_indices(3, 1))
    np.testing.assert_allclose(within[0], correlate_shells(sums, connected=True), rtol=1e-10)
    # multipole sums give their monopole, which weights every quadrilateral equally: the TSC
    # over all |K| bins
    multipole = MultipoleTrispectrum(grid, s1[:1], s2[:1], basis=DEGREE_1)(stack[0], stack[1])
    binned = BinnedTrispectrum(grid, s1[:1], s2[:1])(stack[0], stack[1]).sum_wavevector_bins()
    np.testing.assert_allclose(correlate_shells(multipole), correlate_shells(binned), rtol=1e-8)


def test_binned_trispectrum_matches_brute_force():
    rng = np.random.default_rng(8)
    grid = cryospectra.FrequencyGrid(SHAPE, 1.3)
    x = rng.standard_normal(SHAPE) ** 2
    values = cryospectra.trispectrum(
        jnp.fft.rfftn(x), grid, 1, 2, 1, 3
    )  # no repeated shells: all connected
    total, counts = brute(x, x, grid, 1, 2, 1, 3)
    n_points = math.prod(SHAPE)
    expected = (
        np.where(counts > 0, total / np.where(counts > 0, counts, 1), np.nan) * 1.3**9 / n_points
    )
    np.testing.assert_allclose(np.asarray(values), expected, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_clear_errors(setup):
    stack, grid, s1, s2 = setup
    with pytest.raises(ValueError, match="second input"):
        cryospectra.fsc(stack[0], None, grid)
    with pytest.raises(ValueError, match="same length"):
        cryospectra.fsc(stack, stack[:2], grid)
