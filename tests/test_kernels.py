"""The XLA kernels: `contract_legs` against a direct sum, its gradient, and its memory bound."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cryospectra import XLAKernels
from cryospectra._engines.kernels import contract_legs


jax.config.update("jax_enable_x64", True)


def _legs(shape, sizes=(3, 4, 2), seed=0):
    rng = np.random.default_rng(seed)
    return tuple(jnp.asarray(rng.standard_normal((n, *shape))) for n in sizes)


def _direct(a, b, c, n_points):
    a, b, c = (x.reshape(x.shape[0], -1) for x in (a, b, c))
    table = jnp.einsum("ix,jx,kx->ijk", a, b, c, precision=jax.lax.Precision.HIGHEST)
    if n_points is not None:
        ab = jnp.einsum("ix,jx->ij", a, b, precision=jax.lax.Precision.HIGHEST)
        table = table - ab[..., None] * c.sum(-1) / n_points
    return table


# grid of 210 points, 12 products a_i b_j: chunks of 1, 7 (210 = 30 * 7), 17 (remainder 6), all
@pytest.mark.parametrize("max_elements", [1, 12 * 7, 12 * 17, 2**24])
@pytest.mark.parametrize("n_points", [None, 210.0])
def test_matches_the_direct_sum(max_elements, n_points):
    a, b, c = _legs((6, 7, 5))
    got = contract_legs(a, b, c, n_points, XLAKernels(max_contraction_elements=max_elements))
    np.testing.assert_allclose(got, _direct(a, b, c, n_points), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("max_elements", [12 * 17, 2**24])
def test_gradient_matches_the_direct_sum(max_elements):
    a, b, c = _legs((6, 7, 5), seed=1)
    kernels = XLAKernels(max_contraction_elements=max_elements)
    weights = jnp.asarray(np.random.default_rng(2).standard_normal((3, 4, 2)))

    def loss(f):
        return lambda a, b, c: jnp.sum(weights * f(a, b, c))

    got = jax.grad(loss(lambda *x: contract_legs(*x, 210.0, kernels)), (0, 1, 2))(a, b, c)
    want = jax.grad(loss(lambda *x: _direct(*x, 210.0)), (0, 1, 2))(a, b, c)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)


def test_memory_is_bounded_by_the_chunk_not_the_grid():
    """Chunks are sliced from the legs in place: temporaries scale with the chunk, not with the
    legs (a padded, transposed copy of the legs would cost their full size). The grid is large
    enough (432 MiB of legs) that a backend's fixed workspace, ~32 MiB on a GPU, does not count;
    the legs are only shapes, never allocated."""
    shape, sizes = (2**22 + 3,), (9, 9, 9)  # a grid no chunk divides: a shorter last chunk
    a, b, c = (jax.ShapeDtypeStruct((n, *shape), jnp.float32) for n in sizes)
    legs_bytes = sum(4 * n * shape[0] for n in sizes)
    kernels = XLAKernels(max_contraction_elements=2**16)  # 2**16 products: 256 KiB a chunk

    def forward(a, b, c):
        return contract_legs(a, b, c, float(shape[0]), kernels)

    def backward(a, b, c):
        return jax.grad(lambda *x: jnp.sum(forward(*x)), (0, 1, 2))(a, b, c)

    # forward: one chunk's products, not the legs (the padded, transposed copy cost their full
    # size). Backward: the gradients, the legs' size, are accumulated chunk by chunk; at most one
    # such buffer besides them (the copy cost twice the legs' size)
    for f, bound in ((forward, 0.25), (backward, 1.5)):
        temp = jax.jit(f).lower(a, b, c).compile().memory_analysis().temp_size_in_bytes
        assert temp < bound * legs_bytes, (f.__name__, temp, legs_bytes)


def _complex_legs(shape, sizes=(3, 4, 2), seed=0, dtype=jnp.complex128):
    rng = np.random.default_rng(seed)
    return tuple(
        jnp.asarray(rng.standard_normal((n, *shape)) + 1j * rng.standard_normal((n, *shape)), dtype)
        for n in sizes
    )


@pytest.mark.parametrize("max_elements", [12 * 17, 2**24])
@pytest.mark.parametrize("n_points", [None, 210.0])
def test_complex_legs_match_the_direct_sum(max_elements, n_points):
    """Complex legs are contracted as one real product of their stacked parts."""
    a, b, c = _complex_legs((6, 7, 5))
    got = contract_legs(a, b, c, n_points, XLAKernels(max_contraction_elements=max_elements))
    np.testing.assert_allclose(got, _direct(a, b, c, n_points), rtol=1e-12, atol=1e-12)
    mixed = contract_legs(a.real, b, c, n_points, XLAKernels())  # one real leg
    np.testing.assert_allclose(mixed, _direct(a.real, b, c, n_points), rtol=1e-12, atol=1e-12)


def test_complex_gradient_matches_the_direct_sum():
    a, b, c = _complex_legs((6, 7, 5), seed=3)
    kernels = XLAKernels(max_contraction_elements=12 * 17)
    weights = jnp.asarray(np.random.default_rng(4).standard_normal((3, 4, 2)))

    def loss(f):
        return lambda a, b, c: jnp.sum(weights * jnp.abs(f(a, b, c)) ** 2)

    got = jax.grad(loss(lambda *x: contract_legs(*x, 210.0, kernels)), (0, 1, 2))(a, b, c)
    want = jax.grad(loss(lambda *x: _direct(*x, 210.0)), (0, 1, 2))(a, b, c)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("precision", ["tf32x3", "tf32"])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_float64_ignores_the_precision(precision, dtype):
    """TensorFloat-32 applies only to float32: float64 is contracted exactly as with "highest"."""
    a, b, c = _complex_legs((6, 7, 5), dtype=dtype) if dtype == jnp.complex128 else _legs((6, 7, 5))
    got = contract_legs(a, b, c, 210.0, XLAKernels(precision=precision))
    np.testing.assert_array_equal(got, contract_legs(a, b, c, 210.0, XLAKernels()))


@pytest.mark.parametrize(
    "precision, tolerance", [("highest", 2e-6), ("tf32x3", 2e-6), ("tf32", 3e-3)]
)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_float32_precisions(precision, tolerance, dtype):
    """Each precision's float32 error, against float64; on a CPU every one is full float32."""
    shape, sizes = (64, 64), (5, 5, 5)
    if dtype == jnp.complex64:
        exact = _complex_legs(shape, sizes, seed=5)
    else:
        exact = _legs(shape, sizes, seed=5)
    legs = tuple(x.astype(dtype) for x in exact)
    run = jax.jit(lambda *x: contract_legs(*x, 4096.0, XLAKernels(precision=precision)))
    got, want = np.asarray(run(*legs)), np.asarray(_direct(*exact, 4096.0))
    error = np.abs(got - want).max() / np.abs(want).max()
    assert got.dtype == dtype
    assert error < (2e-6 if jax.default_backend() == "cpu" else tolerance), error
    if precision == "tf32" and jax.default_backend() == "gpu":
        assert error > 2e-5, "TensorFloat-32 should show: is the algorithm applied?"
