"""`HarmonicBasis`: the functions that weight every configuration of a multipole statistic."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis, MultipoleBispectrum, MultipoleTrispectrum
from cryospectra._isotropic_basis import evaluate_basis_function, evaluate_basis_function_2d
from reference_multipoles import _routes, full_grid_shells


def _directions(n, n_dims, seed):
    v = np.random.default_rng(seed).standard_normal((n, n_dims))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _rotation(seed):
    """A random rotation matrix, built from a unit quaternion (w, x, y, z), scalar first, as
    cryoJAX's SO3 does."""
    w, x, y, z = (q := np.random.default_rng(seed).standard_normal(4)) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


# --- The functions themselves --------------------------------------------------------------


@pytest.mark.parametrize("max_l", [0, 1, 2])
def test_matches_the_reference_functions(max_l):
    basis = HarmonicBasis(max_l=max_l)
    a, b, c = (_directions(300, 3, s) for s in (1, 2, 3))
    w = np.asarray(basis(a, b, c))
    for i, label in enumerate(basis._labels(3, 3)):
        np.testing.assert_allclose(w[:, i], evaluate_basis_function(label, a, b, c), atol=1e-12)
    a2, b2, c2 = (_directions(300, 2, s) for s in (4, 5, 6))
    w = np.asarray(basis(a2, b2, c2))
    for i, label in enumerate(basis._labels(2, 3)):
        np.testing.assert_allclose(
            w[:, i], evaluate_basis_function_2d(label, a2, b2, c2), atol=1e-12
        )
    # bispectrum: sqrt(2l + 1) P_l of the angle in 3D; 1, sqrt(2) cos and sin of l times it in 2D
    cos = np.sum(a * b, axis=-1)
    legendre = [np.ones_like(cos), cos, (3 * cos**2 - 1) / 2]
    expected = np.stack([math.sqrt(2 * l + 1) * legendre[l] for l in range(max_l + 1)], -1)
    np.testing.assert_allclose(np.asarray(basis(a, b)), expected, atol=1e-12)
    d = np.arctan2(a2[:, 1], a2[:, 0]) - np.arctan2(b2[:, 1], b2[:, 0])
    columns = [np.ones_like(d)]
    columns += [math.sqrt(2) * f(l * d) for l in range(1, max_l + 1) for f in (np.cos, np.sin)]
    np.testing.assert_allclose(np.asarray(basis(a2, b2)), np.stack(columns, -1), atol=1e-12)


def test_order_and_names():
    basis = HarmonicBasis(max_l=2)
    for n_dims in (2, 3):
        for n_legs in (2, 3):
            labels, names = basis._labels(n_dims, n_legs), basis._names(n_dims, n_legs)
            assert len(names) == len(set(names)) == len(labels)
            directions = [_directions(50, n_dims, s) for s in range(n_legs)]
            np.testing.assert_allclose(np.asarray(basis(*directions))[:, 0], 1.0)  # monopole first
            for max_l in (0, 1):  # lower degrees are a prefix
                low = HarmonicBasis(max_l=max_l)._labels(n_dims, n_legs)
                assert labels[: len(low)] == low
    assert basis._names(3, 3)[:2] == ("l=(0,0,0)", "l=(0,1,1)")
    assert basis._names(2, 2) == (
        "m=(0,0) cos",
        "m=(1,-1) cos",
        "m=(1,-1) sin",
        "m=(2,-2) cos",
        "m=(2,-2) sin",
    )


@pytest.mark.parametrize("n_legs", [2, 3])
def test_rotation_degree_0_functions_do_not_change_under_rotation(n_legs):
    basis = HarmonicBasis(max_l=2)
    directions = [_directions(200, 3, s) for s in range(n_legs)]
    for seed in range(3):
        R = _rotation(seed)
        rotated = [d @ R.T for d in directions]
        np.testing.assert_allclose(basis(*rotated), basis(*directions), atol=1e-12)
    directions = [_directions(200, 2, s) for s in range(n_legs)]
    for alpha in (0.3, 1.7, -2.4):
        R = np.array([[math.cos(alpha), -math.sin(alpha)], [math.sin(alpha), math.cos(alpha)]])
        rotated = [d @ R.T for d in directions]
        np.testing.assert_allclose(basis(*rotated), basis(*directions), atol=1e-12)


@pytest.mark.parametrize("n_legs", [2, 3])
def test_parity(n_legs):
    basis = HarmonicBasis(max_l=2)
    # inversion: every direction reversed; the declared sign, in 3D and 2D
    for n_dims in (3, 2):
        directions = [_directions(100, n_dims, s) for s in range(n_legs)]
        odd = np.asarray(basis._inversion_odd(n_dims, n_legs))
        signs = np.where(odd, -1.0, 1.0)
        np.testing.assert_allclose(
            basis(*(-d for d in directions)), basis(*directions) * signs, atol=1e-12
        )
    # 2D mirror (y -> -y): the sines change sign, the cosines do not
    directions = [_directions(100, 2, s) for s in range(n_legs)]
    mirrored = [d * np.array([1.0, -1.0]) for d in directions]
    sines = np.asarray([name.endswith("sin") for name in basis._names(2, n_legs)])
    np.testing.assert_allclose(
        basis(*mirrored), basis(*directions) * np.where(sines, -1.0, 1.0), atol=1e-12
    )


def test_mean_square_is_one():
    basis = HarmonicBasis(max_l=2)
    for n_dims in (2, 3):
        for n_legs in (2, 3):
            directions = [_directions(200_000, n_dims, 10 + s) for s in range(n_legs)]
            np.testing.assert_allclose(
                np.mean(np.asarray(basis(*directions)) ** 2, axis=0), 1.0, atol=0.03
            )


def test_arguments_are_validated():
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="non-negative integer"):
            HarmonicBasis(max_l=bad)  # type: ignore[arg-type]
    high = HarmonicBasis(max_l=4, max_L=4)  # any degree for one leg
    assert len(high._labels(3, 1)) == 25
    complete = HarmonicBasis(max_l=4, max_L=8)  # every coupling of two legs of degree <= 4
    assert len(complete._labels(3, 2)) == 625  # the bispectrum takes any degree: (l + 1)^4
    assert len(high._labels(2, 3)) > 0  # so does the 2D trispectrum
    with pytest.raises(NotImplementedError, match="up to 2"):  # the 3D trispectrum stops at 2
        high._labels(3, 3)
    rotating = HarmonicBasis(max_l=2, max_L=1)  # the basis evaluates rotating functions
    assert len(rotating._labels(3, 3)) > len(HarmonicBasis(max_l=2)._labels(3, 3))
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    for estimator in (MultipoleBispectrum, MultipoleTrispectrum):  # both compute them
        assert len(estimator(grid, 1, 2, basis=rotating).multipole_names) > 0
    basis = HarmonicBasis(max_l=2)
    with pytest.raises(ValueError, match="one direction per free leg"):
        basis()
    with pytest.raises(ValueError, match="1, 2 or 3 free legs"):
        basis(*(_directions(5, 3, s) for s in range(4)))
    with pytest.raises(ValueError, match="2 or 3 components"):
        basis(_directions(5, 4, 0), _directions(5, 4, 1))
    with pytest.raises(ValueError, match="must be equal"):  # one leg: a degree is a rotation degree
        basis._labels(3, 1)


def test_transformations():
    basis = HarmonicBasis(max_l=2)
    a, b, c = (jnp.asarray(_directions(16, 3, s)) for s in range(3))
    np.testing.assert_allclose(jax.jit(basis)(a, b, c), basis(a, b, c), atol=1e-12)
    np.testing.assert_allclose(jax.vmap(basis)(a, b, c), basis(a, b, c), atol=1e-12)
    gradient = jax.grad(lambda v: jnp.sum(basis(v, b, c) ** 2))(a)
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert hash(basis) == hash(HarmonicBasis(max_l=2)) and basis == HarmonicBasis(max_l=2)


# --- The contract: estimators weight configurations by exactly these functions ------------


def _brute_force(x1, x2, first_pair, second_pair, basis, n_dims):
    """sum over configurations of F1(p1) F1(p2) F2*(p3) F2*(p4) basis(p1, p2, p3), from
    every configuration on the full grid, with the real or imaginary part as declared."""
    shape = x1.shape
    shell, k = full_grid_shells(shape)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    first = _routes(shell, k, shape, *first_pair)
    second = _routes(shell, k, shape, *second_pair)
    unit = k / np.where(
        np.linalg.norm(k, axis=-1, keepdims=True) > 0, np.linalg.norm(k, axis=-1, keepdims=True), 1
    )
    total = 0.0
    for K, pairs_1 in first.items():
        pairs_2 = second.get(K, [])
        if not pairs_2:
            continue
        a, b = (np.array([p[i] for p in pairs_1]) for i in (0, 1))
        c, d = (np.array([p[i] for p in pairs_2]) for i in (0, 1))
        products = (f1[tuple(a.T)] * f1[tuple(b.T)])[:, None] * np.conj(
            f2[tuple(c.T)] * f2[tuple(d.T)]
        )[None, :]
        weights = np.asarray(
            basis(
                np.broadcast_to(unit[tuple(a.T)][:, None], (len(a), len(c), n_dims)),
                np.broadcast_to(unit[tuple(b.T)][:, None], (len(a), len(c), n_dims)),
                np.broadcast_to(unit[tuple(c.T)][None, :], (len(a), len(c), n_dims)),
            )
        )
        total = total + np.einsum("ij,ijm->m", products, weights)
    odd = np.asarray(basis._inversion_odd(n_dims, 3))
    return np.where(odd, np.imag(total), np.real(total))


@pytest.mark.parametrize(
    "shape, configuration",
    [
        pytest.param((12, 12, 12), (1, 2), marks=[pytest.mark.validation, pytest.mark.gpu]),
        pytest.param((12, 12, 12), (1, 2, 2, 1), marks=[pytest.mark.validation, pytest.mark.gpu]),
        pytest.param((12, 12, 12), (1, 1, 2, 1), marks=[pytest.mark.validation, pytest.mark.gpu]),
        pytest.param(
            (12, 12, 12), (0, 0, 1), marks=pytest.mark.validation
        ),  # three shells: map 2's second leg on any shell
        ((24, 24), (2, 3)),
        ((24, 24), (2, 3, 3, 2)),
        ((24, 24), (1, 2, 2)),
    ],
)
def test_trispectrum_sums_are_the_basis_weighted_sums(shape, configuration):
    rng = np.random.default_rng(sum(configuration) + len(shape))
    x1 = rng.standard_normal(shape) ** 2
    x2 = x1 + 0.5 * rng.standard_normal(shape)
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=2)
    estimator = MultipoleTrispectrum(grid, *configuration, basis=basis)
    sums = estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    assert estimator.multipole_names == sums.multipole_names == basis._names(len(shape), 3)
    first = configuration[:2]
    if len(configuration) == 2:
        second = first
    elif len(configuration) == 3:
        second = (configuration[2], "all")
    else:
        second = configuration[2:]
    expected = _brute_force(x1, x2, first, second, basis, len(shape))
    got = np.prod(shape) ** 2 * np.asarray(sums.cross)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))


@pytest.mark.parametrize(
    "shape, pair",
    [pytest.param((12, 12, 12), (1, 2), marks=pytest.mark.validation), ((24, 24), (2, 3))],
)
def test_bispectrum_sums_are_the_basis_weighted_sums(shape, pair):
    rng = np.random.default_rng(len(shape))
    x1 = rng.standard_normal(shape) ** 2
    x2 = x1 + 0.5 * rng.standard_normal(shape)
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=2)
    sums = MultipoleBispectrum(grid, *pair, basis=basis)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )
    shell, k = full_grid_shells(shape)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    unit = k / np.where(
        np.linalg.norm(k, axis=-1, keepdims=True) > 0, np.linalg.norm(k, axis=-1, keepdims=True), 1
    )
    total = 0.0
    for K, routes in _routes(shell, k, shape, *pair).items():
        a, b = (np.array([r[i] for r in routes]) for i in (0, 1))
        weights = np.asarray(basis(unit[tuple(a.T)], unit[tuple(b.T)]))
        total = total + np.conj(f2[K]) * np.einsum(
            "i,im->m", f1[tuple(a.T)] * f1[tuple(b.T)], weights
        )
    expected = np.real(total)
    got = np.prod(shape) * np.asarray(sums.cross)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))
    assert sums.multipole_names == basis._names(len(shape), 2)


@pytest.mark.parametrize("n_legs", [2, 3])
@pytest.mark.parametrize("n_dims", [2, 3])
def test_parities_say_which_functions_a_mirror_image_flips(n_dims, n_legs):
    basis = HarmonicBasis(max_l=2)
    directions = [_directions(100, n_dims, 20 + s) for s in range(n_legs)]
    mirror = np.ones(n_dims)
    mirror[-1] = -1.0  # reflect the last component: y in 2D, z in 3D
    flipped = np.asarray(basis._parities(n_dims, n_legs)) == "odd"
    np.testing.assert_allclose(
        basis(*(d * mirror for d in directions)),
        basis(*directions) * np.where(flipped, -1.0, 1.0),
        atol=1e-12,
    )
    shape = (16,) * n_dims
    grid = cryospectra.FrequencyGrid(shape)
    estimator = (MultipoleTrispectrum if n_legs == 3 else MultipoleBispectrum)(grid, 1, 2)
    assert estimator.multipole_parities == basis._parities(n_dims, n_legs)
    r = jnp.fft.rfftn(np.random.default_rng(0).standard_normal(shape))
    sums = estimator(r, r) if n_legs == 3 else estimator(r, r, r)
    assert sums.multipole_parities == estimator.multipole_parities
