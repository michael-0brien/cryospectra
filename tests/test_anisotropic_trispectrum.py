"""Rotating (anisotropic) trispectrum multipoles: the engine (the two-step coupling of the
tripolar harmonics, in its coefficient tables) against the basis itself, by brute force over
every quadrilateral, for the cross, self and disconnected sums."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis, MultipoleTrispectrum, correlate_shells
from reference_multipoles import _routes, full_grid_shells
from test_rotations import _rotate_map_90


BASIS = HarmonicBasis(max_l=1, max_L=2)  # every intermediate l12 in 0..2, totals 1, 2


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    blob = np.zeros(shape)
    blob[(slice(1, 5),) * len(shape)] = 1.0
    x1 = blob + 0.3 * rng.standard_normal(shape) ** 2
    return x1, x1 + 0.3 * rng.standard_normal(shape)


def _brute_force(fa, fb, first, second, basis, shape):
    """Every quadrilateral p1 + p2 = p3 + p4 = K != 0 with p1, p2 on map a's shells and p3, p4
    on map b's: (total, disconnected) of fa(p1) fa(p2) fb*(p3) fb*(p4) basis(p1, p2, p3), with
    the real or imaginary part by inversion parity. Disconnected: {p3, p4} = {p1, p2}, found by
    comparing grid indices, each quadrilateral once. All quadrilaterals are gathered first, so
    the basis is evaluated in one call."""
    n_dims = len(shape)
    shell, k = full_grid_shells(shape)
    norm = np.linalg.norm(k, axis=-1, keepdims=True)
    unit = np.where(norm > 0, k / np.where(norm > 0, norm, 1), 0.0)
    routes_a, routes_b = _routes(shell, k, shape, *first), _routes(shell, k, shape, *second)
    legs = [[], [], [], []]
    for K, pairs_a in routes_a.items():
        pairs_b = routes_b.get(K, [])
        if not pairs_b or not np.any(k[K]):
            continue
        a, b = (np.array([p[i] for p in pairs_a]) for i in (0, 1))
        c, d = (np.array([p[i] for p in pairs_b]) for i in (0, 1))
        for leg, values, axis in ((0, a, 1), (1, b, 1), (2, c, 0), (3, d, 0)):
            tiled = np.repeat(values, len(c), axis=0) if axis == 1 else np.tile(values, (len(a), 1))
            legs[leg].append(tiled)
    a, b, c, d = (np.concatenate(leg) for leg in legs)
    product = fa[tuple(a.T)] * fa[tuple(b.T)] * np.conj(fb[tuple(c.T)] * fb[tuple(d.T)])
    weights = np.asarray(basis(unit[tuple(a.T)], unit[tuple(b.T)], unit[tuple(c.T)]))
    same = lambda u, v: np.all(u == v, axis=-1)  # noqa: E731
    disconnected_parts = (same(a, c) & same(b, d)) | (same(a, d) & same(b, c))
    total = product @ weights
    disconnected = (product * disconnected_parts) @ weights
    odd = np.asarray(basis._inversion_odd(n_dims, 3))
    part = lambda z: np.where(odd, np.imag(z), np.real(z))  # noqa: E731
    return part(total), part(disconnected)


@pytest.mark.parametrize("configuration", [(1, 2), (1, 1), (1, 2, 2, 1), (0, 1, 1, 2)])
def test_sums_are_the_basis_weighted_sums_3d(configuration):
    shape = (12, 12, 12)
    x1, x2 = _maps(shape, sum(configuration))
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleTrispectrum(grid, *configuration, basis=BASIS)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )
    first = configuration[:2]
    second = configuration[2:] if len(configuration) == 4 else first
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    n2 = np.prod(shape) ** 2
    for (fa, fb, a_shells, b_shells), (total_name, disconnected_name) in (
        ((f1, f2, first, second), ("cross", "disconnected_cross")),
        ((f1, f1, first, first), ("self_1", "disconnected_1")),
        ((f2, f2, second, second), ("self_2", "disconnected_2")),
    ):
        total, disconnected = _brute_force(fa, fb, a_shells, b_shells, BASIS, shape)
        scale = np.max(np.abs(total))
        np.testing.assert_allclose(
            n2 * np.asarray(getattr(sums, total_name)),
            total,
            rtol=1e-9,
            atol=1e-9 * scale,
            err_msg=total_name,
        )
        np.testing.assert_allclose(
            n2 * np.asarray(getattr(sums, disconnected_name)),
            disconnected,
            rtol=1e-9,
            atol=1e-9 * scale,
            err_msg=disconnected_name,
        )


def test_isotropic_prefix_is_unchanged_and_rotation_is_exact_3d():
    shape = (16, 16, 16)
    x1, x2 = _maps(shape, 7)
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=2, max_L=2)
    estimator = MultipoleTrispectrum(grid, [1, 2], [2, 2], basis=basis)
    sums = estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    isotropic = MultipoleTrispectrum(grid, [1, 2], [2, 2])(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    n = isotropic.cross.shape[-1]
    for name in (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
    ):
        # the same values to rounding: the larger table changes the order of summation
        expected = np.asarray(getattr(isotropic, name))
        np.testing.assert_allclose(
            getattr(sums, name)[..., :n], expected, rtol=1e-12, atol=1e-12 * np.abs(expected).max()
        )
    assert sums.cross.shape[-1] == 323
    after = estimator(jnp.fft.rfftn(_rotate_map_90(x1, 3)), jnp.fft.rfftn(_rotate_map_90(x2, 3)))
    rotation = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = cryospectra.rotate_multipoles(sums, rotation)
    for name in ("cross", "self_1", "disconnected_cross"):
        expected = np.asarray(getattr(after, name))
        np.testing.assert_allclose(
            getattr(rotated, name),
            expected,
            rtol=1e-8,
            atol=1e-9 * np.abs(expected).max(),
            err_msg=name,
        )
    np.testing.assert_allclose(
        correlate_shells(rotated, connected=True),
        correlate_shells(after, connected=True),
        rtol=1e-8,
        atol=1e-9,
    )


BASIS_2D = HarmonicBasis(max_l=2, max_L=3)  # even and odd total orders M


@pytest.mark.parametrize("configuration", [(2, 3), (2, 2), (2, 3, 3, 2), (1, 2, 2, 3)])
def test_sums_are_the_basis_weighted_sums_2d(configuration):
    shape = (24, 24)
    x1, x2 = _maps(shape, 10 + sum(configuration))
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleTrispectrum(grid, *configuration, basis=BASIS_2D)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )
    first = configuration[:2]
    second = configuration[2:] if len(configuration) == 4 else first
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    n2 = np.prod(shape) ** 2
    for (fa, fb, a_shells, b_shells), (total_name, disconnected_name) in (
        ((f1, f2, first, second), ("cross", "disconnected_cross")),
        ((f1, f1, first, first), ("self_1", "disconnected_1")),
        ((f2, f2, second, second), ("self_2", "disconnected_2")),
    ):
        total, disconnected = _brute_force(fa, fb, a_shells, b_shells, BASIS_2D, shape)
        scale = np.max(np.abs(total))
        np.testing.assert_allclose(
            n2 * np.asarray(getattr(sums, total_name)),
            total,
            rtol=1e-9,
            atol=1e-9 * scale,
            err_msg=total_name,
        )
        np.testing.assert_allclose(
            n2 * np.asarray(getattr(sums, disconnected_name)),
            disconnected,
            rtol=1e-9,
            atol=1e-9 * scale,
            err_msg=disconnected_name,
        )


def test_isotropic_prefix_is_unchanged_and_rotation_is_exact_2d():
    shape = (32, 32)
    x1, x2 = _maps(shape, 20)
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipoleTrispectrum(grid, [2, 3], [3, 3], basis=BASIS_2D)
    sums = estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    isotropic = MultipoleTrispectrum(grid, [2, 3], [3, 3])(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    n = isotropic.cross.shape[-1]
    for name in (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
    ):
        # the same sums, to rounding: the contraction's matrix products differ in size
        np.testing.assert_allclose(
            getattr(sums, name)[..., :n], getattr(isotropic, name), rtol=1e-12, atol=0
        )
    after = estimator(jnp.fft.rfftn(_rotate_map_90(x1, 2)), jnp.fft.rfftn(_rotate_map_90(x2, 2)))
    rotated = cryospectra.rotate_multipoles(sums, jnp.asarray(np.pi / 2))
    for name in ("cross", "self_1", "disconnected_cross"):
        expected = np.asarray(getattr(after, name))
        np.testing.assert_allclose(
            getattr(rotated, name),
            expected,
            rtol=1e-8,
            atol=1e-9 * np.abs(expected).max(),
            err_msg=name,
        )


@pytest.mark.parametrize(
    "shape, configuration, basis",
    [((12, 12, 12), (0, 0, 1), BASIS), ((24, 24), (1, 2, 2), BASIS_2D)],
)
def test_three_shells(shape, configuration, basis):
    # map 2's second leg on any shell: map 2's self sums are defined for the monopole only
    x1, x2 = _maps(shape, 30)
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleTrispectrum(grid, *configuration, basis=basis)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )
    first, second = configuration[:2], (configuration[2], "all")
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    n2 = np.prod(shape) ** 2
    total, disconnected = _brute_force(f1, f2, first, second, basis, shape)
    scale = np.max(np.abs(total))
    np.testing.assert_allclose(n2 * np.asarray(sums.cross), total, rtol=1e-9, atol=1e-9 * scale)
    np.testing.assert_allclose(
        n2 * np.asarray(sums.disconnected_cross), disconnected, rtol=1e-9, atol=1e-9 * scale
    )
    assert np.isfinite(sums.self_2[0]) and np.all(np.isnan(np.asarray(sums.self_2[1:])))
