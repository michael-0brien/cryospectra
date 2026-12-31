"""Invariances: shifts, rotations, mirror images and units."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import ndimage

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    BinnedTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)


pytestmark = pytest.mark.validation

SHAPE = (24, 24, 24)


def _blobs(shape, seed, spacing=1.0, chiral=True):
    """A smooth, chiral object in physical units (angstroms): Gaussian blobs along a helix
    plus a few random ones, sampled on a grid of the given spacing over a fixed box."""
    rng = np.random.default_rng(seed)
    box = shape[0] * spacing
    axes = [np.arange(n) * spacing - box / 2 for n in shape]
    z, y, x = np.meshgrid(*axes, indexing="ij")
    t = np.linspace(0, 3 * np.pi, 9)
    centres = [(4 * np.cos(u), 4 * np.sin(u) if chiral else 0.0, 1.2 * u - 5) for u in t]
    centres += [tuple(rng.uniform(-6, 6, 3)) for _ in range(4)]
    field = np.zeros(shape)
    for cx, cy, cz in centres:
        field += np.exp(-((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / (2 * 1.6**2))
    return field


def _spectra(volume, grid):
    """Power spectrum, a few bispectra and trispectra (even and odd) of one map."""
    r = jnp.fft.rfftn(volume)
    sums = BinnedTrispectrum(grid, [1, 1, 2], [2, 3, 3], parity="both")(r, r)
    return (
        np.asarray(estimate_polyspectrum(BinnedPowerspectrum(grid)(r, r))),
        np.asarray(
            estimate_polyspectrum(BinnedBispectrum(grid, [1, 1, 2], [2, 3, 3], [2, 3, 4])(r, r, r))
        ),
        np.asarray(estimate_polyspectrum(sums)),
        np.asarray(estimate_polyspectrum(sums, parity="odd")),
    )


def _assert_same(a, b, sign=1.0, rtol=1e-9):
    for x, y in zip(a, b, strict=True):
        scale = np.nanmax(np.abs(x))
        np.testing.assert_allclose(
            sign * np.asarray(y), x, rtol=rtol, atol=rtol * scale, equal_nan=True
        )


def test_integer_shifts_change_nothing():
    grid = cryospectra.FrequencyGrid(SHAPE)
    volume = _blobs(SHAPE, 81)
    shifted = np.roll(volume, (3, -5, 7), axis=(0, 1, 2))
    _assert_same(_spectra(volume, grid), _spectra(shifted, grid))
    # a common shift leaves the TSC alone; a relative one does not
    other = volume + 0.3 * _blobs(SHAPE, 82)
    estimator = BinnedTrispectrum(grid, 1, 2)
    base = correlate_shells(estimator(jnp.fft.rfftn(volume), jnp.fft.rfftn(other)))
    common = correlate_shells(
        estimator(jnp.fft.rfftn(shifted), jnp.fft.rfftn(np.roll(other, (3, -5, 7), axis=(0, 1, 2))))
    )
    np.testing.assert_allclose(common, base, rtol=1e-9, equal_nan=True)
    relative = correlate_shells(
        estimator(jnp.fft.rfftn(volume), jnp.fft.rfftn(np.roll(other, 4, axis=2)))
    )
    assert np.nanmax(np.abs(np.asarray(relative) - np.asarray(base))) > 0.05


def test_quarter_turns_keep_the_hand_and_axis_swaps_reverse_it():
    grid = cryospectra.FrequencyGrid(SHAPE)
    volume = _blobs(SHAPE, 83)
    reference = _spectra(volume, grid)
    assert np.nanmax(np.abs(reference[3])) > 1e-6 * np.nanmax(np.abs(reference[2]))  # chiral
    for axes in ((0, 1), (1, 2), (0, 2)):
        _assert_same(reference, _spectra(np.rot90(volume, 1, axes=axes), grid))  # proper
    swapped = _spectra(np.swapaxes(volume, 1, 2), grid)  # a mirror image
    _assert_same(reference[:3], swapped[:3])
    _assert_same(reference[3:], swapped[3:], sign=-1.0)


def test_arbitrary_rotations_agree_once_the_box_is_padded():
    # A bin averages products of Fourier coefficients over discrete configurations. For a
    # compact object, products of three or four coefficients oscillate quickly, and a box that
    # just holds the object samples them too coarsely: binned higher-order spectra then change
    # with the object's orientation. The change falls as the box grows around the object.
    small = _blobs(SHAPE, 84)
    turned = ndimage.rotate(small, 37.0, axes=(1, 2), reshape=False, order=3, mode="constant")
    turned = ndimage.rotate(turned, -23.0, axes=(0, 1), reshape=False, order=3, mode="constant")
    errors = []
    for size in (24, 48, 72):
        pad = (size - SHAPE[0]) // 2
        grid = cryospectra.FrequencyGrid(
            (size,) * 3, shell_width=1 / 24
        )  # the same physical shells
        r_a, r_b = (jnp.fft.rfftn(np.pad(v, pad)) for v in (small, turned))
        bi = BinnedBispectrum(grid, [1, 1, 2], [2, 3, 3], [2, 3, 4])
        tri = BinnedTrispectrum(grid, [1, 1, 2], [2, 3, 3], parity="both")
        b_a, b_b = (np.asarray(estimate_polyspectrum(bi(r, r, r))) for r in (r_a, r_b))
        s_a, s_b = tri(r_a, r_a), tri(r_b, r_b)
        t_a, t_b = (np.asarray(estimate_polyspectrum(x, connected=False)) for x in (s_a, s_b))
        o_a, o_b = (np.asarray(estimate_polyspectrum(x, parity="odd")) for x in (s_a, s_b))
        scale = np.nanmax(np.abs(t_a))
        errors.append(
            (
                np.nanmax(np.abs(b_b - b_a)) / np.nanmax(np.abs(b_a)),
                np.nanmax(np.abs(t_b - t_a)) / scale,
                np.nanmax(np.abs(o_b - o_a)) / scale,
            )
        )
    errors = np.asarray(errors)
    assert np.all(errors[-1] < errors[0]), errors  # convergence with padding
    assert np.all(errors[-1] < [0.02, 0.1, 0.005]), errors  # small at three times the object


def _correlations(x, y, pad, grid):
    """FSC, TSC and connected TSC of two maps, padded."""
    r1, r2 = jnp.fft.rfftn(np.pad(x, pad)), jnp.fft.rfftn(np.pad(y, pad))
    sums = BinnedTrispectrum(grid, [1, 1, 2], [2, 3, 3])(r1, r2)
    return (
        np.asarray(correlate_shells(BinnedPowerspectrum(grid)(r1, r2)))[1:6],
        np.asarray(correlate_shells(sums)),
        np.asarray(correlate_shells(sums, connected=True, minimum_connected_fraction=0.0)),
    )


def test_correlations_of_maps_rotated_together_converge_with_padding():
    # The same effect for the correlations: a map and a modified copy, rotated together.
    # The FSC is barely affected; the TSC needs a box about three times the structure.
    a = _blobs(SHAPE, 84)
    b = a + 0.6 * np.roll(_blobs(SHAPE, 85, chiral=False), (2, -1, 1), axis=(0, 1, 2))

    def turn(v):
        v = ndimage.rotate(v, 37.0, axes=(1, 2), reshape=False, order=3, mode="constant")
        return ndimage.rotate(v, -23.0, axes=(0, 1), reshape=False, order=3, mode="constant")

    turned = (turn(a), turn(b))
    changes = []
    for size in (24, 72):
        pad = (size - SHAPE[0]) // 2
        grid = cryospectra.FrequencyGrid((size,) * 3, shell_width=1 / 24)
        original, rotated = _correlations(a, b, pad, grid), _correlations(*turned, pad, grid)
        changes.append([np.nanmax(np.abs(u - v)) for u, v in zip(original, rotated, strict=True)])
    tight, padded = np.asarray(changes)
    assert np.all(padded < [0.005, 0.03, 0.03]), padded  # FSC, TSC, connected TSC
    assert np.all(padded[1:] < tight[1:]), (tight, padded)


def test_physical_units_do_not_depend_on_sampling():
    # the same object and box at 1 A and 0.5 A voxels, with the same physical shell width
    coarse_shape, fine_shape = (24, 24, 24), (48, 48, 48)
    width = 1.5 / 24  # in inverse angstroms
    coarse = cryospectra.FrequencyGrid(coarse_shape, grid_spacing=1.0, shell_width=width * 1.0)
    fine = cryospectra.FrequencyGrid(fine_shape, grid_spacing=0.5, shell_width=width * 0.5)
    a = _spectra(_blobs(coarse_shape, 85, spacing=1.0), coarse)
    b = _spectra(_blobs(fine_shape, 85, spacing=0.5), fine)
    for x, y in zip(a, b, strict=True):
        n = min(x.shape[-1], y.shape[-1])
        x, y = x[..., :n], y[..., :n]
        keep = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > 1e-3 * np.nanmax(np.abs(x)))
        rel = np.abs(y[keep] - x[keep]) / np.nanmax(np.abs(x))
        assert rel.max() < 0.02, rel.max()
