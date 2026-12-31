"""Milestone 1: the isotropic basis and the brute-force reference."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from scipy.special import eval_legendre

import _legacy as legacy
from _legacy import make_frequencies, make_radial_frequencies
from cryospectra import HarmonicBasis
from cryospectra._basis.spherical_harmonics import real_spherical_harmonics
from cryospectra._isotropic_basis import (
    _cartesian_basis_function,
    _evaluate_basis_function,
    _evaluate_basis_function_2d,
    _random_directions,
    coupling,
    is_parity_odd,
    multipoles,
    multipoles_2d,
)
from reference_multipoles import brute_force_multipoles


RNG = np.random.default_rng(0)


# --- Harmonics -------------------------------------------------------------------------


@pytest.mark.parametrize("order", [0, 1, 2])
def test_addition_theorem(order):
    a, b = _random_directions(500, RNG), _random_directions(500, RNG)
    ya, yb = (np.asarray(real_spherical_harmonics(order, v)) for v in (a, b))
    lhs = 4 * np.pi / (2 * order + 1) * np.sum(ya * yb, axis=0)
    np.testing.assert_allclose(lhs, eval_legendre(order, np.sum(a * b, 1)), atol=1e-12)


# --- Basis functions -------------------------------------------------------------------


def test_there_are_fifteen_multipoles_four_odd():
    assert len(multipoles()) == 15
    assert sorted(ch for ch in multipoles() if is_parity_odd(ch)) == [
        (1, 1, 1),
        (1, 2, 2),
        (2, 1, 2),
        (2, 2, 1),
    ]


@pytest.mark.parametrize("multipole", multipoles())
def test_basis_function_properties(multipole):
    a, b, c = (_random_directions(400, RNG) for _ in range(3))
    P = _evaluate_basis_function(multipole, a, b, c)
    # matches its Cartesian formula up to one constant
    cartesian = _cartesian_basis_function(multipole, a, b, c)
    ratio = P / cartesian
    assert np.std(ratio) < 1e-9 * abs(np.mean(ratio))
    # unchanged by a rotation of all three directions
    R = Rotation.random(random_state=3).as_matrix()
    np.testing.assert_allclose(
        _evaluate_basis_function(multipole, a @ R.T, b @ R.T, c @ R.T), P, atol=1e-10
    )
    # inversion multiplies by (-1)^(l1 + l2 + l3)
    sign = -1 if is_parity_odd(multipole) else 1
    np.testing.assert_allclose(
        _evaluate_basis_function(multipole, -a, -b, -c), sign * P, atol=1e-12
    )
    # normalized: the mean of P^2 over directions is sum G^2 / (4 pi)^3 = 1
    np.testing.assert_allclose(np.sum(coupling(multipole) ** 2), (4 * np.pi) ** 3)


def test_closed_forms():
    a, b, c = (_random_directions(300, RNG) for _ in range(3))
    mu = np.sum(a * b, 1)
    # P_{l l 0}(a, b, c) = sqrt(2l + 1) P_l(a . b)
    for order in (1, 2):
        np.testing.assert_allclose(
            _evaluate_basis_function((order, order, 0), a, b, c),
            np.sqrt(2 * order + 1) * eval_legendre(order, mu),
            atol=1e-10,
        )
    # P_111 is proportional to the triple product, positive for a right-handed triad
    triple = np.sum(a * np.cross(b, c), 1)
    ratio = _evaluate_basis_function((1, 1, 1), a, b, c) / triple
    assert np.std(ratio) < 1e-9 and np.mean(ratio) > 0


# --- Brute-force reference ---------------------------------------------------------------


def _volumes(shape, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(shape)
    return x1, 0.6 * x1 + rng.standard_normal(shape)


SHAPE, PAIR = (12, 12, 12), (1, 2)


@pytest.fixture(scope="module")
def reference():
    x1, x2 = _volumes(SHAPE)
    real, raw = brute_force_multipoles(x1, x2, PAIR, multipoles())
    return x1, x2, real, raw


def test_reference_sums_are_real_or_imaginary_by_parity(reference):
    *_, raw = reference
    for ch, v in raw.items():
        leftover = v.real if is_parity_odd(ch) else v.imag
        assert np.all(np.abs(leftover) <= 1e-9 * np.abs(v).max())


def test_reference_monopole_matches_compute_4fsc(reference):
    x1, x2, real, _ = reference
    result = legacy.compute_4fsc(
        jnp.fft.rfftn(x1),
        jnp.fft.rfftn(x2),
        make_radial_frequencies(SHAPE),
        *PAIR,
        real_shape=SHAPE,
    ).sum_wavevector_bins()
    n2 = np.prod(SHAPE) ** 2  # compute_trispectrum_sums's sums carry 1 / n_points^2
    expected = n2 * np.array(
        [
            result.cross,
            result.self_1,
            result.self_2,
            result.disconnected_cross,
            result.disconnected_1,
            result.disconnected_2,
        ]
    )
    np.testing.assert_allclose(real[(0, 0, 0)], expected, rtol=1e-9)


def test_reference_leg_angle_multipole_matches_compute_4fsc(reference):
    x1, x2, real, _ = reference
    result = legacy.compute_4fsc(
        jnp.fft.rfftn(x1),
        jnp.fft.rfftn(x2),
        make_radial_frequencies(SHAPE),
        *PAIR,
        real_shape=SHAPE,
        frequencies=make_frequencies(SHAPE),
        leg_angle_order=2,
    ).sum_wavevector_bins()
    n2 = np.prod(SHAPE) ** 2
    # P_202 = sqrt(5) P_2(cos theta_13); the leg-angle option weights by P_2 itself
    expected = np.sqrt(5) * n2 * np.array([result.cross, result.self_1, result.self_2])
    np.testing.assert_allclose(real[(2, 0, 2)][:3], expected, rtol=1e-9)


@pytest.mark.gpu
def test_reference_is_unchanged_by_shifts_and_grid_rotations(reference):
    x1, x2, real, _ = reference
    shifted = brute_force_multipoles(
        np.roll(x1, (2, -3, 1), (0, 1, 2)), np.roll(x2, (2, -3, 1), (0, 1, 2)), PAIR, multipoles()
    )[0]
    rotated = brute_force_multipoles(
        np.rot90(x1, 1, (0, 2)), np.rot90(x2, 1, (0, 2)), PAIR, multipoles()
    )[0]
    for ch in multipoles():
        np.testing.assert_allclose(
            shifted[ch], real[ch], rtol=1e-8, atol=1e-8 * np.abs(real[ch]).max()
        )
        np.testing.assert_allclose(
            rotated[ch], real[ch], rtol=1e-8, atol=1e-8 * np.abs(real[ch]).max()
        )


def test_mirroring_flips_parity_odd_multipoles(reference):
    x1, x2, real, _ = reference
    # point inversion through the grid origin: F(p) -> F(-p) = F*(p)
    invert = lambda x: np.roll(x[::-1, ::-1, ::-1], 1, (0, 1, 2))
    mirrored = brute_force_multipoles(invert(x1), invert(x2), PAIR, multipoles())[0]
    for ch in multipoles():
        sign = -1 if is_parity_odd(ch) else 1
        np.testing.assert_allclose(
            mirrored[ch], sign * real[ch], rtol=1e-8, atol=1e-8 * np.abs(real[ch]).max()
        )


# --- FFT estimator (milestone 2) ---------------------------------------------------------

TERMS = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


@pytest.mark.parametrize(
    "shape,pair", [((12, 12, 12), (1, 2)), ((12, 12, 12), (2, 1)), ((12, 10, 14), (1, 2))]
)
def test_estimator_matches_brute_force(shape, pair):
    x1, x2 = _volumes(shape, seed=4)
    expected, _ = brute_force_multipoles(x1, x2, pair, multipoles())
    result = legacy.compute_4fsc_multipoles(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_frequencies(shape), *pair, real_shape=shape
    )
    n2 = np.prod(shape) ** 2  # sums are divided by n_points^2, as in compute_trispectrum_sums
    for i, ch in enumerate(result._labels):
        got = n2 * np.array([float(getattr(result, name)[i]) for name in TERMS])
        np.testing.assert_allclose(
            got, expected[ch], rtol=1e-9, atol=1e-9 * np.abs(expected[ch]).max()
        )


def test_estimator_broadcasts_shells():
    shape = (24, 24, 24)
    x1, x2 = _volumes(shape)
    f1, f2, grid = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_frequencies(shape)
    k = np.arange(1, 4)
    many = legacy.compute_4fsc_multipoles(f1, f2, grid, k, k + 1, real_shape=shape)
    assert many.cross.shape == (3, len(multipoles()))
    one = legacy.compute_4fsc_multipoles(f1, f2, grid, 2, 3, real_shape=shape)
    np.testing.assert_allclose(many.cross[1], one.cross)


def test_estimator_works_with_a_cold_coupling_cache():
    # The coefficients are cached; computing them first inside `jit` once failed.
    coupling.cache_clear()
    shape = (24, 24, 24)
    x1, x2 = _volumes(shape)
    result = legacy.compute_4fsc_multipoles(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_frequencies(shape), 2, 3, real_shape=shape
    )
    assert np.all(np.isfinite(np.asarray(result.cross)))


# --- Two dimensions ------------------------------------------------------------------------


def test_2d_multipoles():
    multipoles = multipoles_2d()
    assert len(multipoles) == 19
    assert sum(c[3] == "sin" for c in multipoles) == 9
    assert all(sum(c[:3]) == 0 for c in multipoles)


@pytest.mark.parametrize("multipole", multipoles_2d())
def test_2d_basis_function_properties(multipole):
    def unit(n):
        t = RNG.uniform(0, 2 * np.pi, n)
        return np.stack([np.cos(t), np.sin(t)], -1)

    def rotate(v, t):
        return np.stack(
            [np.cos(t) * v[:, 0] - np.sin(t) * v[:, 1], np.sin(t) * v[:, 0] + np.cos(t) * v[:, 1]],
            -1,
        )

    a, b, c = unit(300), unit(300), unit(300)
    P = _evaluate_basis_function_2d(multipole, a, b, c)
    np.testing.assert_allclose(
        _evaluate_basis_function_2d(multipole, rotate(a, 0.8), rotate(b, 0.8), rotate(c, 0.8)),
        P,
        atol=1e-12,
    )
    mirror = np.array([-1.0, 1.0])
    sign = -1 if is_parity_odd(multipole) else 1
    np.testing.assert_allclose(
        _evaluate_basis_function_2d(multipole, a * mirror, b * mirror, c * mirror),
        sign * P,
        atol=1e-12,
    )


@pytest.mark.parametrize("shape,pair", [((16, 16), (2, 3)), ((16, 16), (3, 2)), ((14, 18), (1, 3))])
def test_2d_estimator_matches_brute_force(shape, pair):
    x1, x2 = _volumes(shape, seed=5)
    expected, raw = brute_force_multipoles(x1, x2, pair, multipoles_2d())
    for v in raw.values():  # every 2D coefficient is real
        assert np.all(np.abs(v.imag) <= 1e-9 * max(np.abs(v).max(), 1e-30))
    result = legacy.compute_4fsc_multipoles(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_frequencies(shape), *pair, real_shape=shape
    )
    assert result._labels == multipoles_2d()
    n2 = np.prod(shape) ** 2
    for i, ch in enumerate(result._labels):
        got = n2 * np.array([float(getattr(result, name)[i]) for name in TERMS])
        np.testing.assert_allclose(
            got, expected[ch], rtol=1e-9, atol=1e-9 * np.abs(expected[ch]).max()
        )


def test_2d_rotations_shifts_and_mirrors():
    shape = (24, 24)
    x1, x2 = _volumes(shape, seed=6)
    compute = lambda a, b: legacy.compute_4fsc_multipoles(
        jnp.fft.rfftn(a), jnp.fft.rfftn(b), make_frequencies(shape), 3, 5, real_shape=shape
    )
    base = compute(x1, x2)
    scale = np.abs(np.asarray(base.cross)).max()
    rotated = compute(np.rot90(x1), np.rot90(x2))
    shifted = compute(np.roll(x1, (3, -5), (0, 1)), np.roll(x2, (3, -5), (0, 1)))
    # a mirror through the origin of the grid: (x, y) -> (-x, y)
    mirror = lambda x: np.roll(x[:, ::-1], 1, 1)
    mirrored = compute(mirror(x1), mirror(x2))
    sign = np.array([-1.0 if is_parity_odd(c) else 1.0 for c in base._labels])
    for name in TERMS:
        b = np.asarray(getattr(base, name))
        np.testing.assert_allclose(getattr(rotated, name), b, atol=1e-9 * scale)
        np.testing.assert_allclose(getattr(shifted, name), b, atol=1e-9 * scale)
        np.testing.assert_allclose(getattr(mirrored, name), sign * b, atol=1e-9 * scale)


def test_2d_broadcasting_and_monopole():
    shape = (32, 32)
    x1, x2 = _volumes(shape)
    f1, f2, grid = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2), make_frequencies(shape)
    k = np.arange(2, 6)
    many = legacy.compute_4fsc_multipoles(f1, f2, grid, k, k + 1, real_shape=shape)
    assert many.cross.shape == (4, 19)
    one = legacy.compute_4fsc_multipoles(f1, f2, grid, 3, 4, real_shape=shape)
    np.testing.assert_allclose(many.cross[1], one.cross, rtol=1e-12)
    # (0, 0, 0) is the 4FSC summed over |K|, as in 3D
    four = legacy.compute_4fsc(
        f1, f2, make_radial_frequencies(shape), 3, 4, real_shape=shape
    ).sum_wavevector_bins()
    np.testing.assert_allclose(one.cross[..., 0], four.cross, rtol=1e-9)  # monopole first
    np.testing.assert_allclose(one.disconnected_cross[..., 0], four.disconnected_cross, rtol=1e-9)


def _multipoles(volumes, shape, pair, **options):
    f1, f2 = (jnp.fft.rfftn(v) for v in volumes)
    return legacy.compute_4fsc_multipoles(
        f1, f2, make_frequencies(shape), *pair, real_shape=shape, **options
    )


TERMS_TO_COMPARE = (
    "cross",
    "self_1",
    "self_2",
    "disconnected_cross",
    "disconnected_1",
    "disconnected_2",
)


def _assert_same_sums(a, b):
    assert a._labels == b._labels
    for name in TERMS_TO_COMPARE:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("shape, pair", [(SHAPE, PAIR), ((24, 24), (2, 3))])
def test_lower_degrees_are_a_prefix(shape, pair):
    # selection is indexing: the multipoles of a lower leg degree are exactly the first ones of
    # a higher degree, with the same values, in 3D and 2D
    volumes = _volumes(shape, seed=6)
    full = _multipoles(volumes, shape, pair)
    for max_l in (0, 1):
        low = _multipoles(volumes, shape, pair, basis=HarmonicBasis(max_l=max_l))
        n = len(low._labels)
        assert low._labels == full._labels[:n]
        assert low.multipole_names == full.multipole_names[:n]
        for name in TERMS_TO_COMPARE:
            np.testing.assert_allclose(
                getattr(low, name), getattr(full, name)[..., :n], rtol=1e-10, atol=1e-12
            )
