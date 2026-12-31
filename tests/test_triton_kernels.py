"""`TritonKernels`: the contraction's Triton primitives under every transform, against a float64
sum, and in the estimators against `XLAKernels`. On a CPU the primitives lower to XLA; on a CUDA
GPU, to the Triton kernels."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest


pytest.importorskip("jax_triton")

import cryospectra  # noqa: E402
from cryospectra import ExecutionOptions, TritonKernels, XLAKernels  # noqa: E402
from cryospectra._engines.kernels import contract_legs  # noqa: E402


jax.config.update("jax_enable_x64", True)

HIGHEST = jax.lax.Precision.HIGHEST
GPU = jax.default_backend() == "gpu"
SHAPES = ((3, 10, 31), (4, 10, 31), (2, 10, 31))  # 310 points: no block divides them


def _direct(a, b, c, n_points):
    a, b, c = (x.reshape(x.shape[0], -1) for x in (a, b, c))
    table = jnp.einsum("ix,jx,kx->ijk", a, b, c, precision=HIGHEST)
    if n_points is not None:
        ab = jnp.einsum("ix,jx->ij", a, b, precision=HIGHEST)
        table = table - ab[..., None] * c.sum(-1) / n_points
    return table


def _legs(is_complex, seed=0):
    rng = np.random.default_rng(seed)

    def leg(shape):
        x = rng.standard_normal(shape)
        return x + 1j * rng.standard_normal(shape) if is_complex else x

    exact = tuple(jnp.asarray(leg(s)) for s in SHAPES)
    single = tuple(x.astype(jnp.complex64 if is_complex else jnp.float32) for x in exact)
    tangents = tuple(jnp.asarray(leg(s)) for s in SHAPES)
    return single, exact, tangents, jnp.asarray(leg((3, 4, 2)))


def _close(got, want, tolerance):
    for g, w in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        g, w = np.asarray(g, np.complex128), np.asarray(w, np.complex128)
        assert np.abs(g - w).max() <= tolerance * np.abs(w).max(), np.abs(g - w).max()


def _transforms(f, weights, tangents):
    """The transforms checked, as functions of the three legs."""

    def loss(*legs):
        table = f(*legs)
        return jnp.sum(jnp.real(weights * table)) + jnp.sum(jnp.abs(table) ** 2)

    def cast(xs, like):
        return tuple(jnp.asarray(x, like.dtype) for x in xs)

    gradient = jax.grad(loss, (0, 1, 2))

    def grad_of_grad(*legs):
        def inner(*y):
            return sum(
                jnp.real(jnp.vdot(t, d))
                for t, d in zip(cast(tangents, y[0]), gradient(*y), strict=True)
            )

        return jax.grad(inner, (0, 1, 2))(*legs)

    def stack(x):
        return jnp.stack([x, 2 * x, -x])

    return {
        "forward": f,
        "grad": gradient,
        "jvp": lambda *x: jax.jvp(f, x, cast(tangents, x[0]))[1],
        "hvp": lambda *x: jax.jvp(gradient, x, cast(tangents, x[0]))[1],
        "grad of grad": grad_of_grad,
        "vmap a": lambda a, b, c: jax.vmap(f, (0, None, None))(stack(a), b, c),
        "vmap c": lambda a, b, c: jax.vmap(f, (None, None, 0))(a, b, stack(c)),
        "vmap a, b, c": lambda *x: jax.vmap(f)(*map(stack, x)),
        "vmap of grad": lambda *x: jax.vmap(gradient, (0, None, 0))(stack(x[0]), x[1], stack(x[2])),
    }


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("n_points", [None, 310.0])
def test_every_transform_matches_the_direct_sum(is_complex, n_points):
    single, exact, tangents, weights = _legs(is_complex)
    kernels = TritonKernels()
    got = _transforms(lambda *x: contract_legs(*x, n_points, kernels), weights, tangents)
    want = _transforms(lambda *x: _direct(*x, n_points), weights, tangents)
    for name in got:
        tolerance = 3e-5 if name in ("hvp", "grad of grad") else 1e-5
        try:
            _close(jax.jit(got[name])(*single), want[name](*exact), tolerance)
        except AssertionError as error:
            raise AssertionError(name) from error


@pytest.mark.parametrize("is_complex", [False, True])
def test_float64_is_the_xla_contraction(is_complex):
    _, exact, _, _ = _legs(is_complex)
    got = contract_legs(*exact, 310.0, TritonKernels())
    np.testing.assert_allclose(got, _direct(*exact, 310.0), rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not GPU, reason="the Triton kernels run on CUDA GPUs")
@pytest.mark.parametrize("is_complex", [False, True])
def test_derivatives_run_in_triton(is_complex):
    """Forward, gradient and Hessian-vector product: Triton calls, and no XLA matrix product
    (the K = 0 term's sums come from the kernel too)."""
    single, *_ = _legs(is_complex)

    def loss(*x):
        return jnp.sum(jnp.abs(contract_legs(*x, 310.0, TritonKernels())) ** 2)

    gradient = jax.grad(loss, (0, 1, 2))
    for f in (loss, gradient, lambda *x: jax.jvp(gradient, x, x)[1]):
        text = jax.jit(f).lower(*single).as_text()
        assert "triton" in text
        assert "dot_general" not in text


@pytest.mark.parametrize(
    "statistic, shape, basis",
    [
        ("trispectrum", (24, 24, 24), cryospectra.HarmonicBasis(max_l=2, max_L=0)),
        ("trispectrum", (48, 48), cryospectra.HarmonicBasis(max_l=4, max_L=0)),
        # the bispectrum contracts legs only for multipoles that depend on orientation
        ("bispectrum", (24, 24, 24), cryospectra.HarmonicBasis(max_l=2, max_L=2)),
        ("bispectrum", (48, 48), cryospectra.HarmonicBasis(max_l=2, max_L=2)),
    ],
)
def test_estimators_match_xla_kernels(statistic, shape, basis):
    rng = np.random.default_rng(7)
    maps = jnp.asarray(rng.standard_normal((2, *shape)), jnp.float32)
    grid = cryospectra.FrequencyGrid(shape)

    def make(kernels):
        execution = ExecutionOptions(kernels=kernels)
        if statistic == "bispectrum":
            estimator = cryospectra.MultipoleBispectrum(
                grid, 3, 4, basis=basis, execution=execution
            )
        else:
            estimator = cryospectra.MultipoleTrispectrum(
                grid, 3, 4, basis=basis, execution=execution
            )

        def cross(x):
            f1, f2 = (jnp.fft.rfftn(m) for m in x)
            return (estimator(f1, f1, f2) if statistic == "bispectrum" else estimator(f1, f2)).cross

        return cross, jax.grad(lambda x: jnp.sum(jnp.abs(cross(x))))

    (xla, xla_grad), (triton, triton_grad) = make(XLAKernels()), make(TritonKernels())
    _close(jax.jit(triton)(maps), jax.jit(xla)(maps), 1e-5)
    _close(jax.jit(triton_grad)(maps), jax.jit(xla_grad)(maps), 1e-4)


def test_options():
    assert TritonKernels() == TritonKernels() and hash(TritonKernels()) == hash(TritonKernels())
    assert TritonKernels(precision="tf32x3") != TritonKernels()
    assert ExecutionOptions(kernels=TritonKernels()).kernels == TritonKernels()
    with pytest.raises(ValueError, match="precision"):
        TritonKernels(precision="ieee")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_contraction_elements"):
        TritonKernels(max_contraction_elements=0)
    assert cryospectra.TritonKernels is TritonKernels
