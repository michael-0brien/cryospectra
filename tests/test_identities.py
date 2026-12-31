"""Algebraic identities, over random maps and configurations, in 3D and 2D."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)


pytestmark = pytest.mark.validation


def _setting(seed):
    rng = np.random.default_rng(seed)
    shape = (16, 16, 16) if seed % 2 else (28, 28)
    grid = cryospectra.FrequencyGrid(shape)
    quads = np.stack(grid.valid_shell_quadruplets(1))
    config = quads[:, rng.integers(quads.shape[1])]
    x1 = rng.standard_normal(shape)
    x2 = 0.7 * x1 + rng.standard_normal(shape)
    return rng, grid, tuple(int(c) for c in config), x1, x2


def _close(a, b, rtol=1e-9):
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * np.nanmax(np.abs(a)), equal_nan=True)


@pytest.mark.parametrize("seed", range(6))
def test_a_map_against_itself_gives_one(seed):
    _, grid, (k1, k2, _, _), x1, _ = _setting(seed)
    r = jnp.fft.rfftn(x1)
    assert np.allclose(np.asarray(correlate_shells(BinnedPowerspectrum(grid)(r, r)))[1:], 1.0)
    sums = BinnedTrispectrum(grid, k1, k2)(r, r)
    reachable = np.asarray(sums.n_quadrilaterals) > np.asarray(sums.n_disconnected)
    assert np.allclose(np.asarray(correlate_shells(sums))[reachable], 1.0)
    # connected, with the connected-fraction threshold at zero: wherever the map's connected
    # self sum is positive (a negative one cannot normalize, so it is nan), exactly 1
    connected = np.asarray(correlate_shells(sums, connected=True, minimum_connected_fraction=0.0))
    defined = connected[reachable][np.isfinite(connected[reachable])]
    assert defined.size > 0 and np.allclose(defined, 1.0)
    if len(grid.real_shape) == 3:
        multipoles = MultipoleTrispectrum(grid, k1, k2, basis=HarmonicBasis(max_l=1))(r, r)
        assert np.isclose(float(correlate_shells(multipoles)), 1.0)  # the monopole


@pytest.mark.parametrize("seed", range(6))
def test_exchanging_the_maps_and_their_shells(seed):
    _, grid, (k1, k2, k3, k4), x1, x2 = _setting(seed)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    for connected in (False, True):  # any configuration: the power-normalized cross-trispectrum
        forward = estimate_polyspectrum(
            BinnedTrispectrum(grid, k1, k2, k3, k4)(r1, r2),
            normalization="power",
            connected=connected,
        )
        backward = estimate_polyspectrum(
            BinnedTrispectrum(grid, k3, k4, k1, k2)(r2, r1),
            normalization="power",
            connected=connected,
        )
        _close(forward, backward)
    diagonal = BinnedTrispectrum(grid, k1, k2)
    _close(correlate_shells(diagonal(r1, r2)), correlate_shells(diagonal(r2, r1)))


@pytest.mark.parametrize("seed", range(6))
def test_scaling(seed):
    rng, grid, (k1, k2, k3, k4), x1, x2 = _setting(seed)
    a, b = -1.7, 0.4
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    s1, s2 = jnp.fft.rfftn(a * x1), jnp.fft.rfftn(b * x2)
    estimator = BinnedTrispectrum(grid, k1, k2, k3, k4, parity="both")
    base, scaled = estimator(r1, r2), estimator(s1, s2)
    # connected values are compared where each map's connected share is at least 20%, as
    # correlate_shells requires: elsewhere (these maps are Gaussian) they divide by cancellation
    defined = np.all(np.asarray(cryospectra.connected_fraction(base)) >= 0.2, axis=-1)
    for connected in (False, True):
        before = np.asarray(estimate_polyspectrum(base, normalization="power", connected=connected))
        after = np.asarray(
            estimate_polyspectrum(scaled, normalization="power", connected=connected)
        )
        if connected:
            before, after = np.where(defined, before, np.nan), np.where(defined, after, np.nan)
        _close(before, after)
    own, own_scaled = estimator(r1, r1), estimator(s1, s1)
    _close(estimate_polyspectrum(own_scaled), a**4 * np.asarray(estimate_polyspectrum(own)))
    if k1 != k2:  # with k1 = k2 the odd part is exactly zero
        _close(
            estimate_polyspectrum(base, normalization="power", parity="odd"),
            estimate_polyspectrum(scaled, normalization="power", parity="odd"),
        )
        _close(
            estimate_polyspectrum(own_scaled, parity="odd"),
            a**4 * np.asarray(estimate_polyspectrum(own, parity="odd")),
        )
    _close(
        estimate_polyspectrum(BinnedPowerspectrum(grid)(s1, s1)),
        a**2 * np.asarray(estimate_polyspectrum(BinnedPowerspectrum(grid)(r1, r1))),
    )
    bi = BinnedBispectrum(grid, k1, k2, max(k1, k2))
    _close(
        estimate_polyspectrum(bi(s1, s1, s1)),
        a**3 * np.asarray(estimate_polyspectrum(bi(r1, r1, r1))),
    )


@pytest.mark.parametrize("seed", range(4))
def test_pooling_order_does_not_matter(seed):
    _, grid, _, x1, x2 = _setting(seed)
    quads = np.stack(grid.valid_shell_quadruplets(1))[:, :10]
    sums = BinnedTrispectrum(grid, *quads, parity="both")(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    one = sums.sum_wavevector_bins().sum_shell_pairs()
    two = sums.sum_shell_pairs().sum_wavevector_bins()
    for name in (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "odd_cross",
        "n_quadrilaterals",
    ):
        _close(getattr(one, name), getattr(two, name))


@pytest.mark.parametrize("seed", range(6))
def test_odd_part_reverses_when_map_1s_shells_swap(seed):
    _, grid, (k1, k2, k3, k4), x1, x2 = _setting(seed)
    if k1 == k2:
        k2 = k1 + 1 if k1 + 1 <= max(k3, k4) else k1 - 1
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    forward = BinnedTrispectrum(grid, k1, k2, k3, k4, parity="both")(r1, r2)
    swapped = BinnedTrispectrum(grid, k2, k1, k3, k4, parity="both")(r1, r2)
    _close(forward.odd_cross, -np.asarray(swapped.odd_cross))
    _close(forward.cross, swapped.cross)
