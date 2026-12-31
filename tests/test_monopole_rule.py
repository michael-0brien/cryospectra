"""One pattern for every estimator: the monopole of each multipole estimator is the binned
estimator, added over the length the multipoles leave free."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleBispectrum,
    MultipolePowerspectrum,
    MultipoleTrispectrum,
)


CASES = [((16, 16, 16), (1, 2)), ((32, 32), (2, 3))]


def _inputs(shape):
    rng = np.random.default_rng(0)
    x1 = rng.standard_normal(shape) ** 2
    return jnp.fft.rfftn(x1), jnp.fft.rfftn(x1 + 0.5 * rng.standard_normal(shape))


def _close(a, b):
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10 * np.abs(b).max())


@pytest.mark.parametrize("shape, pair", CASES)
def test_power_spectrum(shape, pair):
    r1, r2 = _inputs(shape)
    grid = cryospectra.FrequencyGrid(shape)
    multipoles = MultipolePowerspectrum(grid, HarmonicBasis(max_l=2, max_L=2))(r1, r2)
    binned = BinnedPowerspectrum(grid)(r1, r2)
    for name in ("cross", "self_1", "self_2"):
        _close(getattr(multipoles, name)[:, 0], getattr(binned, name))


@pytest.mark.parametrize("shape, pair", CASES)
def test_bispectrum_summed_over_the_third_leg(shape, pair):
    r1, r2 = _inputs(shape)
    grid = cryospectra.FrequencyGrid(shape)
    multipoles = MultipoleBispectrum(grid, *pair, basis=HarmonicBasis(max_l=2, max_L=2))(r1, r1, r2)
    third = np.arange(grid.n_shells)
    binned = BinnedBispectrum(grid, pair[0], pair[1], third)(r1, r1, r2)
    _close(multipoles.cross[0], np.sum(binned.cross))
    # the self sums too: both run over the K the cross sum runs over, so the shells k3
    # partition the multipoles' (every K the pair reaches)
    for name in ("self_1", "self_2"):
        _close(getattr(multipoles, name), np.sum(getattr(binned, name)))
    _close(multipoles.n_triangles, np.sum(binned.n_triangles))


@pytest.mark.parametrize("shape, pair", CASES)
def test_trispectrum_added_over_the_diagonal(shape, pair):
    r1, r2 = _inputs(shape)
    grid = cryospectra.FrequencyGrid(shape)
    multipoles = MultipoleTrispectrum(grid, *pair, basis=HarmonicBasis(max_l=1, max_L=1))(r1, r2)
    binned = BinnedTrispectrum(grid, *pair)(r1, r2).sum_wavevector_bins()
    for name in (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
    ):
        _close(getattr(multipoles, name)[..., 0], getattr(binned, name))
