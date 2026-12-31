"""Checks against cryojax's FSC binning and brute-force sums over quadrilaterals."""

import itertools

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import _legacy as legacy
import cryospectra
from _legacy import make_frequencies, make_radial_frequencies
from cryospectra._engines.internal import make_mode_weights, sum_in_shells


def _volumes(shape, seed=0, mix=0.6):
    x1 = np.asarray(jr.normal(jr.key(seed), shape))
    x2 = mix * x1 + np.asarray(jr.normal(jr.key(seed + 1), shape))
    return x1, x2


def _blobs(shape, centers, width):
    grids = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    out = np.zeros(shape)
    for c in centers:
        out += np.exp(-sum((g - ci) ** 2 for g, ci in zip(grids, c, strict=True)) / (2 * width**2))
    return out


# --- Shells ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 14, 16), (9, 9, 9), (32, 32), (7, 10)])
def test_conventions_match_cryojax(shape):
    """Frequency grids, bins, shells and weights reproduce cryojax's, so results are comparable."""
    ndimage = pytest.importorskip("cryojax.ndimage")
    from cryojax.ndimage._fourier_statistics import (
        _make_binning_weights,
        _make_radial_frequency_bins,
    )

    rfftn_shape = (*shape[:-1], shape[-1] // 2 + 1)
    np.testing.assert_allclose(
        make_frequencies(shape), ndimage.make_frequency_grid(shape), atol=1e-7
    )
    radial = make_radial_frequencies(shape)
    np.testing.assert_allclose(radial, ndimage.make_radial_frequency_grid(shape), atol=1e-7)
    bins = legacy.make_shell_bins(rfftn_shape)
    np.testing.assert_allclose(
        bins, _make_radial_frequency_bins(rfftn_shape, 0.0, np.sqrt(2) / 2), rtol=1e-6
    )
    np.testing.assert_array_equal(
        make_mode_weights(rfftn_shape, shape),
        np.broadcast_to(_make_binning_weights(rfftn_shape, shape), rfftn_shape),
    )


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 14, 16), (32, 32)])
def test_shells_reproduce_cryojax_fsc(shape):
    ndimage = pytest.importorskip("cryojax.ndimage")
    x1, x2 = _volumes(shape)
    f1, f2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    radial = make_radial_frequencies(shape)
    bins = legacy.make_shell_bins(f1.shape)
    index = legacy.make_shell_indices(radial, bins)
    terms = jnp.stack([(f1 * f2.conj()).real, abs(f1) ** 2, abs(f2) ** 2], -1)
    sums = sum_in_shells(index, terms * make_mode_weights(f1.shape, shape)[..., None], bins.size)
    compute = (
        ndimage.compute_fourier_shell_correlation
        if len(shape) == 3
        else ndimage.compute_fourier_ring_correlation
    )
    expected, _, _ = compute(f1, f2, ndimage.make_radial_frequency_grid(shape), real_shape=shape)
    np.testing.assert_allclose(sums[:, 0] / np.sqrt(sums[:, 1] * sums[:, 2]), expected, rtol=1e-6)


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 14, 16)])
def test_shell_width(shape):
    radial = make_radial_frequencies(shape)
    default = legacy.make_shell_bins(radial.shape)
    explicit = legacy.make_shell_bins(radial.shape, shell_width=1.0 / max(radial.shape))
    np.testing.assert_allclose(default, explicit)
    wide = legacy.make_shell_bins(radial.shape, shell_width=2.3 / max(radial.shape))
    expected = np.digitize(radial, wide, right=True)
    expected[(0,) * expected.ndim] = wide.size  # the zero mode belongs to no shell
    np.testing.assert_array_equal(legacy.make_shell_indices(radial, wide), expected)


# --- 4FSC against direct sums ---------------------------------------------------------


def _brute_force(x1, x2, shell_pair, leg_angle_order=0, shell_width=None):
    """Direct sums over quadrilaterals on the full `fftn` grid."""
    shape = x1.shape
    bins = np.asarray(
        legacy.make_shell_bins((*shape[:-1], shape[-1] // 2 + 1), shell_width=shell_width)
    )
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij"), -1)
    shell = np.digitize(np.linalg.norm(k, axis=-1), bins, right=True)
    shell[(0,) * len(shape)] = -1
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    index = lambda v: tuple(int(round(c * n)) % n for c, n in zip(v, shape, strict=True))
    paths = {}
    for p1 in zip(*np.nonzero(shell == shell_pair[0]), strict=True):
        for p2 in zip(*np.nonzero(shell == shell_pair[1]), strict=True):
            paths.setdefault(index(k[p1] + k[p2]), []).append((p1, p2))
    out = np.zeros((8, bins.size))
    for key, routes in paths.items():
        b = shell[key]
        if b < 0 or b >= bins.size:
            continue
        for (a1, a2), (c1, c2) in itertools.product(routes, routes):
            mu = k[a1] @ k[c1] / (np.linalg.norm(k[a1]) * np.linalg.norm(k[c1]))
            # the order-2 leg-angle weight: P_2(mu) in 3D, cos(2 theta) = 2 mu^2 - 1 in 2D
            p2 = 0.5 * (3 * mu**2 - 1) if len(shape) == 3 else 2 * mu**2 - 1
            leg = 1.0 if leg_angle_order == 0 else p2
            out[0, b] += leg * (f1[a1] * f1[a2] * np.conj(f2[c1] * f2[c2])).real
            out[1, b] += leg * (f1[a1] * f1[a2] * np.conj(f1[c1] * f1[c2])).real
            out[2, b] += leg * (f2[a1] * f2[a2] * np.conj(f2[c1] * f2[c2])).real
            out[6, b] += 1
        for a1, a2 in routes:
            out[3, b] += (f1[a1] * np.conj(f2[a1]) * f1[a2] * np.conj(f2[a2])).real
            out[4, b] += abs(f1[a1] * f1[a2]) ** 2
            out[5, b] += abs(f2[a1] * f2[a2]) ** 2
            out[7, b] += 1
    return out


@pytest.mark.parametrize("leg_angle_order", [0, 2])
@pytest.mark.parametrize(
    "shape,shell_pair,shell_width",
    [
        ((12, 12, 12), (1, 2), None),
        ((10, 12, 12), (2, 1), None),
        ((12, 12, 12), (0, 2), None),
        ((12, 12, 12), (0, 1), 1.3 / 12),
        ((24, 24), (3, 5), None),
        ((20, 26), (4, 2), None),
        ((24, 24), (1, 3), 1.5 / 24),
    ],
)
def test_sums_match_quadrilaterals(shape, shell_pair, shell_width, leg_angle_order):
    x1, x2 = _volumes(shape)
    result = legacy.compute_4fsc(
        jnp.fft.rfftn(x1),
        jnp.fft.rfftn(x2),
        make_radial_frequencies(shape),
        *shell_pair,
        real_shape=shape,
        shell_width=shell_width,
        frequencies=make_frequencies(shape),
        leg_angle_order=leg_angle_order,
    )
    expected = _brute_force(x1, x2, shell_pair, leg_angle_order, shell_width)
    n = np.prod(shape)
    got = n**2 * np.stack(  # each pair-map transform carries 1 / n_points
        [
            result.cross,
            result.self_1,
            result.self_2,
            result.disconnected_cross,
            result.disconnected_1,
            result.disconnected_2,
        ]
    )
    np.testing.assert_allclose(got, expected[:6], rtol=1e-8, atol=1e-6 * np.abs(expected).max())
    np.testing.assert_allclose(result.n_quadrilaterals, expected[6])
    np.testing.assert_allclose(result.n_disconnected, expected[7])


# --- Behaviour ------------------------------------------------------------------------


def test_unreachable_bins_are_nan_and_total_skips_them():
    shape = (24, 24, 24)
    x1, x2 = _volumes(shape)
    result = legacy.compute_4fsc(
        jnp.fft.rfftn(x1),
        jnp.fft.rfftn(x2),
        make_radial_frequencies(shape),
        2,
        7,
        real_shape=shape,
    )
    reachable = np.asarray(result.n_quadrilaterals) > 0
    assert not reachable[0] and reachable.sum() > 3
    assert np.all(np.isnan(np.asarray(cryospectra.correlate_shells(result))[~reachable]))
    assert np.isfinite(float(cryospectra.correlate_shells(result.sum_wavevector_bins())))


def test_rejects_equal_shells_and_wraparound():
    shape = (16, 16, 16)
    f = jnp.fft.rfftn(np.zeros(shape))
    radial = make_radial_frequencies(shape)
    with pytest.raises(ValueError):
        legacy.compute_4fsc(f, f, radial, 3, 3, real_shape=shape)
    with pytest.raises(ValueError):
        legacy.compute_4fsc(f, f, radial, 5, 6, real_shape=shape)


def test_connected_4fsc_ignores_structure_without_phases_and_noise():
    shape = (32, 32, 32)
    rng = np.random.default_rng(0)
    structure = _blobs(shape, rng.uniform(9, 23, (60, 3)), 1.2)
    phases = np.angle(np.fft.fftn(rng.standard_normal(shape)))
    random_phase = np.fft.ifftn(np.abs(np.fft.fftn(structure)) * np.exp(1j * phases)).real
    radial = make_radial_frequencies(shape)
    for volume, has_structure in [(structure, True), (random_phase, False)]:
        a, b = (volume + volume.std() * rng.standard_normal(shape) for _ in range(2))
        total = legacy.compute_4fsc(
            jnp.fft.rfftn(a), jnp.fft.rfftn(b), radial, 6, 7, real_shape=shape
        ).sum_wavevector_bins()
        fraction = float(np.min(cryospectra.connected_fraction(total)))
        if has_structure:
            assert (
                fraction > 0.3
                and abs(float(cryospectra.correlate_shells(total, connected=True)) - 1) < 0.1
            )
        else:
            assert abs(fraction) < 0.1 and np.isnan(
                float(cryospectra.correlate_shells(total, connected=True))
            )


def test_valid_shell_pairs_stay_below_nyquist():
    shape = (24, 24, 24)
    radial = make_radial_frequencies(shape)
    upper = np.asarray(legacy.make_shell_bins(radial.shape))
    shell_1, shell_2 = legacy.make_valid_shell_pairs(radial.shape)
    assert shell_1.size > 0 and shell_1.shape == shell_2.shape
    assert np.all(shell_1 < shell_2) and np.all(upper[shell_1] + upper[shell_2] <= 0.5 + 1e-9)


@pytest.mark.parametrize("leg_angle_order", [0, 2])
def test_many_pairs_match_single_pairs(leg_angle_order):
    shape = (24, 24, 24)
    x1, x2 = _volumes(shape)
    f1, f2, radial = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_radial_frequencies(shape)
    options = dict(
        real_shape=shape, frequencies=make_frequencies(shape), leg_angle_order=leg_angle_order
    )
    shell_1, shell_2 = np.array([[1, 2], [0, 3]]), np.array([[2, 3], [4, 6]])
    many = legacy.compute_4fsc(f1, f2, radial, shell_1, shell_2, batch_size=2, **options)
    assert many.cross.shape == (2, 2, many.wavevector_bins.size)
    for index in np.ndindex(shell_1.shape):
        single = legacy.compute_4fsc(f1, f2, radial, shell_1[index], shell_2[index], **options)
        for name in ("cross", "self_1", "self_2", "disconnected_cross", "n_quadrilaterals"):
            np.testing.assert_allclose(
                getattr(many, name)[index], getattr(single, name), rtol=1e-9, atol=1e-12
            )


def test_broadcasting_shells():
    shape = (24, 24, 24)
    x1, x2 = _volumes(shape)
    f1, f2, radial = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_radial_frequencies(shape)
    k = np.arange(1, 5)
    result = legacy.compute_4fsc(f1, f2, radial, k, k + 1, real_shape=shape)
    assert cryospectra.correlate_shells(
        result, connected=True, minimum_connected_fraction=0.0
    ).shape == (4, result.wavevector_bins.size)
    assert cryospectra.correlate_shells(result.sum_wavevector_bins()).shape == (4,)
    fixed = legacy.compute_4fsc(f1, f2, radial, 1, k[1:], real_shape=shape)
    np.testing.assert_allclose(fixed.cross[0], result.cross[0])  # both are the pair (1, 2)


# --- The ordinary FSC (and FRC) ----------------------------------------------------------


@pytest.mark.parametrize("shape", [(16, 16, 16), (12, 14, 15), (32, 32), (17, 20)])
@pytest.mark.parametrize("threshold", [0.5, 0.143])
def test_fsc_matches_cryojax(shape, threshold):
    ndimage = pytest.importorskip("cryojax.ndimage")
    x1, x2 = _volumes(shape)
    f1, f2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    curve, bins, at = legacy.compute_fsc(
        f1, f2, make_radial_frequencies(shape), 1.3, threshold, real_shape=shape
    )
    compute = (
        ndimage.compute_fourier_shell_correlation
        if len(shape) == 3
        else ndimage.compute_fourier_ring_correlation
    )
    expected = compute(
        f1, f2, ndimage.make_radial_frequency_grid(shape), 1.3, threshold, real_shape=shape
    )
    np.testing.assert_allclose(curve, expected[0], rtol=1e-6)
    np.testing.assert_allclose(bins, expected[1], rtol=1e-6)
    np.testing.assert_allclose(at, expected[2], rtol=1e-6)


@pytest.mark.parametrize("shape", [(16, 16, 16), (32, 32)])
def test_fsc_of_identical_volumes_is_one(shape):
    x, _ = _volumes(shape)
    f = jnp.fft.rfftn(x)
    curve, _, _ = legacy.compute_fsc(f, f, make_radial_frequencies(shape), real_shape=shape)
    finite = np.isfinite(curve)
    np.testing.assert_allclose(np.asarray(curve)[finite], 1.0, rtol=1e-6)


@pytest.mark.parametrize("shape", [(16, 16, 16), (32, 32)])
def test_fsc_uses_the_4fsc_shells(shape):
    """With a custom width, the FSC's shells are the 4FSC's shells."""
    x1, x2 = _volumes(shape)
    f1, f2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    radial = make_radial_frequencies(shape)
    width = 1.7 / shape[0]
    curve, bins, _ = legacy.compute_fsc(f1, f2, radial, real_shape=shape, shell_width=width)
    index = np.asarray(
        legacy.make_shell_indices(radial, legacy.make_shell_bins(f1.shape, shell_width=width))
    )
    w = np.asarray(make_mode_weights(f1.shape, shape))
    a, b = np.asarray(f1), np.asarray(f2)
    for s in (0, 3, 6):
        m = index == s
        expected = np.sum(w[m] * (a[m] * b[m].conj()).real) / np.sqrt(
            np.sum(w[m] * abs(a[m]) ** 2) * np.sum(w[m] * abs(b[m]) ** 2)
        )
        np.testing.assert_allclose(curve[s], expected, rtol=1e-6)
