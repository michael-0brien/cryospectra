"""Rotating (anisotropic) bispectrum multipoles: the engine's per-leg expansion (derived here)
against the basis itself, their normalization, rotation, and the functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis, MultipoleBispectrum, estimate_polyspectrum
from reference_multipoles import _routes, full_grid_shells
from test_rotations import _rotate_map_90


BASIS = HarmonicBasis(max_l=2, max_L=2)
CASES = [((12, 12, 12), (1, 2)), ((24, 24), (2, 3))]
# the 3D brute force is slow: it runs only where JAX has a GPU
CONTRACT_CASES = [
    pytest.param(*CASES[0], marks=[pytest.mark.validation, pytest.mark.gpu]),
    CASES[1],
]


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    blob = np.zeros(shape)
    blob[(slice(1, 5),) * len(shape)] = 1.0  # anisotropic structure
    x1 = blob + 0.3 * rng.standard_normal(shape) ** 2
    return x1, x1 + 0.3 * rng.standard_normal(shape)


def _brute_force(x1, x3, pair, basis):
    """sum over p1 in k1, p2 in k2 of F1(p1) F1(p2) F3*(p1 + p2) basis(p1, p2), on the full
    grid, with the real or imaginary part as each function's inversion parity requires."""
    shape = x1.shape
    n_dims = len(shape)
    shell, k = full_grid_shells(shape)
    f1, f3 = np.fft.fftn(x1), np.fft.fftn(x3)
    norm = np.linalg.norm(k, axis=-1, keepdims=True)
    unit = np.where(norm > 0, k / np.where(norm > 0, norm, 1), 0.0)
    total = 0.0
    for K, routes in _routes(shell, k, shape, *pair).items():
        a, b = (np.array([r[i] for r in routes]) for i in (0, 1))
        weights = np.asarray(basis(unit[tuple(a.T)], unit[tuple(b.T)]))
        total = total + np.conj(f3[K]) * np.einsum(
            "i,im->m", f1[tuple(a.T)] * f1[tuple(b.T)], weights
        )
    odd = np.asarray(basis._inversion_odd(n_dims, 2))
    return np.where(odd, np.imag(total), np.real(total))


@pytest.mark.parametrize("shape, pair", CONTRACT_CASES)
def test_sums_are_the_basis_weighted_sums(shape, pair):
    x1, x3 = _maps(shape, 0)
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleBispectrum(grid, *pair, basis=BASIS)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x1), jnp.fft.rfftn(x3)
    )
    expected = _brute_force(x1, x3, pair, BASIS)
    got = np.prod(shape) * np.asarray(sums.cross)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.max(np.abs(expected)))
    isotropic = MultipoleBispectrum(grid, *pair)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x1), jnp.fft.rfftn(x3)
    )
    n = isotropic.cross.shape[-1]
    # the same prefix, to rounding: the two are separately compiled programs
    np.testing.assert_allclose(sums.cross[..., :n], isotropic.cross, rtol=1e-12, atol=0)
    assert np.max(np.abs(got[n:])) > 1e-6 * np.max(np.abs(got))  # rotating entries are there


@pytest.mark.parametrize("shape, pair", CASES)
def test_rotate_gives_the_sums_of_the_rotated_maps(shape, pair):
    x1, x3 = _maps(shape, 2)
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipoleBispectrum(grid, *pair, basis=BASIS)

    def sums_of(a, c):
        r1, r3 = jnp.fft.rfftn(a), jnp.fft.rfftn(c)
        return estimator(r1, r1, r3)

    n_dims = len(shape)
    before = sums_of(x1, x3)
    after = sums_of(_rotate_map_90(x1, n_dims), _rotate_map_90(x3, n_dims))
    if n_dims == 3:
        rotation = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    else:
        rotation = jnp.asarray(np.pi / 2)
    rotated = cryospectra.rotate_multipoles(before, rotation)
    scale = np.max(np.abs(np.asarray(after.cross)))
    np.testing.assert_allclose(rotated.cross, after.cross, rtol=1e-9, atol=1e-9 * scale)
    np.testing.assert_allclose(
        estimate_polyspectrum(rotated), estimate_polyspectrum(after), rtol=1e-9, atol=1e-9
    )
    assert not np.allclose(before.cross, after.cross)


def test_pairs_functions_and_transformations():
    shape, pair = CASES[0]
    x1, x3 = _maps(shape, 3)
    grid = cryospectra.FrequencyGrid(shape)
    r1, r3 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x3)
    estimator = MultipoleBispectrum(grid, *pair, basis=BASIS)
    single = estimator(r1, r1, r3)
    stack = jnp.stack([r1, r3])
    by_pairs = estimator(stack, None, None, pairs=(np.array([0, 1]), np.array([1, 0])))
    np.testing.assert_allclose(by_pairs.cross[0], single.cross, rtol=1e-10)
    np.testing.assert_allclose(
        cryospectra.bispectrum(r1, grid, *pair, basis=BASIS),
        estimate_polyspectrum(estimator(r1, r1, r1)),
        rtol=1e-12,
    )

    def run(x):
        return cryospectra.bispectrum(jnp.fft.rfftn(x), grid, *pair, basis=BASIS)

    np.testing.assert_allclose(
        jax.jit(run)(jnp.asarray(x1)), run(jnp.asarray(x1)), rtol=1e-10, atol=1e-14
    )
    gradient = jax.grad(lambda x: jnp.sum(run(x) ** 2))(jnp.asarray(x1))
    assert np.all(np.isfinite(np.asarray(gradient)))
