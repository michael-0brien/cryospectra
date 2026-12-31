"""Degrees above 2, for the bispectrum and the 2D trispectrum, against the brute force."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis, MultipoleBispectrum, MultipoleTrispectrum
from test_anisotropic_bispectrum import _brute_force as _bispectrum_brute_force
from test_anisotropic_trispectrum import _brute_force as _trispectrum_brute_force
from test_degree_sets import _maps


@pytest.mark.parametrize(
    "shape, pair, basis",
    [
        pytest.param((12, 12, 12), (1, 2), HarmonicBasis(max_l=4), marks=pytest.mark.validation),
        pytest.param(
            (12, 12, 12),
            (1, 2),
            HarmonicBasis(l=(0, 3, 4), L=(0, 1, 3)),
            marks=[pytest.mark.validation, pytest.mark.gpu],
        ),
        ((24, 24), (2, 3), HarmonicBasis(max_l=4, max_L=4)),
    ],
)
def test_bispectrum(shape, pair, basis):
    x1, x2 = _maps(shape, 2)
    grid = cryospectra.FrequencyGrid(shape)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    sums = MultipoleBispectrum(grid, *pair, basis=basis)(r1, r1, r2)
    expected = _bispectrum_brute_force(x1, x2, pair, basis)
    got = np.prod(shape) * np.asarray(sums.cross)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def test_trispectrum_2d():
    shape, pair = (24, 24), (2, 3)
    basis = HarmonicBasis(l=(0, 1, 4), L=(0, 3))  # rotating total 3 = 4 - 1 + 0
    x1, x2 = _maps(shape, 3)
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleTrispectrum(grid, *pair, basis=basis)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    total, disconnected = _trispectrum_brute_force(
        np.fft.fftn(x1), np.fft.fftn(x2), pair, pair, basis, shape
    )
    n2 = np.prod(shape) ** 2
    scale = np.abs(total).max()
    np.testing.assert_allclose(n2 * np.asarray(sums.cross), total, rtol=1e-9, atol=1e-9 * scale)
    np.testing.assert_allclose(
        n2 * np.asarray(sums.disconnected_cross), disconnected, rtol=1e-9, atol=1e-9 * scale
    )


def test_degree_2_values_are_unchanged_inside_degree_4():
    shape = (16, 16, 16)
    x1, x2 = _maps(shape, 4)
    grid = cryospectra.FrequencyGrid(shape)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    low = MultipoleBispectrum(grid, [1, 2], [2, 3])(r1, r1, r2)
    high = MultipoleBispectrum(grid, [1, 2], [2, 3], basis=HarmonicBasis(max_l=4))(r1, r1, r2)
    n = low.cross.shape[-1]
    np.testing.assert_allclose(
        high.cross[..., :n], low.cross, rtol=1e-12, atol=1e-12 * np.abs(low.cross).max()
    )
