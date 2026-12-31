"""Rotating multipoles and `rotate_multipoles` under the JAX transformations users apply: jit,
equinox.filter_jit, vmap, grad, single precision and batching."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BatchSizes,
    ExecutionOptions,
    HarmonicBasis,
    MultipoleBispectrum,
    MultipolePowerspectrum,
    MultipoleTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)


def _read(estimator):
    """The bispectrum has no shell correlation: its spectrum."""
    return estimate_polyspectrum if isinstance(estimator, MultipoleBispectrum) else correlate_shells


def _cases(n_dims):
    shape = (16,) * n_dims if n_dims == 3 else (32, 32)
    grid = cryospectra.FrequencyGrid(shape)
    pair = (1, 2) if n_dims == 3 else (2, 3)
    rotating = HarmonicBasis(max_l=1, max_L=2)
    return (
        shape,
        grid,
        {
            "power": MultipolePowerspectrum(grid, HarmonicBasis(max_l=2, max_L=2)),
            "bispectrum": MultipoleBispectrum(grid, *pair, basis=rotating),
            "trispectrum": MultipoleTrispectrum(grid, *pair, basis=rotating),
        },
    )


def _apply(estimator, r1, r2):
    if isinstance(estimator, MultipoleBispectrum):
        return estimator(r1, r1, r2)
    return estimator(r1, r2)


def _maps(shape, seed=0, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(shape) ** 2
    return jnp.asarray(x1, dtype), jnp.asarray(x1 + 0.5 * rng.standard_normal(shape), dtype)


@pytest.mark.parametrize("n_dims", [2, 3])
def test_jit_filter_jit_vmap_and_grad(n_dims):
    shape, _, estimators = _cases(n_dims)
    x1, x2 = _maps(shape)
    for name, estimator in estimators.items():

        def run(a, b, estimator=estimator):
            return _read(estimator)(_apply(estimator, jnp.fft.rfftn(a), jnp.fft.rfftn(b)))

        eager = np.asarray(run(x1, x2))
        floor = 1e-12 * np.nanmax(np.abs(eager))
        np.testing.assert_allclose(
            jax.jit(run)(x1, x2), eager, rtol=1e-10, atol=floor, equal_nan=True, err_msg=name
        )

        @eqx.filter_jit
        def passed(estimator, a, b):
            return _read(estimator)(_apply(estimator, jnp.fft.rfftn(a), jnp.fft.rfftn(b)))

        np.testing.assert_allclose(
            passed(estimator, x1, x2), eager, rtol=1e-10, atol=floor, equal_nan=True, err_msg=name
        )
        mapped = jax.vmap(run)(jnp.stack([x1, x2]), jnp.stack([x2, x1]))
        np.testing.assert_allclose(
            mapped[0], eager, rtol=1e-9, atol=floor, equal_nan=True, err_msg=name
        )

        def loss(a, run=run):
            values = run(a, x2)
            return jnp.sum(jnp.where(jnp.isfinite(values), values, 0.0) ** 2)

        assert np.all(np.isfinite(np.asarray(jax.grad(loss)(x1)))), name


@pytest.mark.parametrize("n_dims", [2, 3])
def test_single_precision_stays_single(n_dims):
    shape, _, estimators = _cases(n_dims)
    x1, x2 = _maps(shape, dtype=jnp.float32)
    for name, estimator in estimators.items():
        sums = _apply(estimator, jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
        assert _read(estimator)(sums).dtype == jnp.float32, name


def test_batching_changes_nothing():
    shape = (16, 16, 16)
    grid = cryospectra.FrequencyGrid(shape)
    x1, x2 = _maps(shape)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    rotating = HarmonicBasis(max_l=1, max_L=2)
    for make in (MultipoleBispectrum, MultipoleTrispectrum):
        whole = _apply(make(grid, [1, 2], [2, 2], basis=rotating), r1, r2)
        batched = _apply(
            make(
                grid,
                [1, 2],
                [2, 2],
                basis=rotating,
                execution=ExecutionOptions(batch_sizes=BatchSizes(shell=1)),
            ),
            r1,
            r2,
        )
        for name in whole.__dataclass_fields__:
            value = getattr(whole, name)
            if hasattr(value, "dtype") and value.dtype.kind == "f" and value.ndim:
                scale = np.nanmax(np.abs(np.asarray(value)))
                np.testing.assert_allclose(
                    getattr(batched, name), value, rtol=1e-10, atol=1e-12 * scale, equal_nan=True
                )


def test_rotate_under_transformations():
    shape, _, estimators = _cases(3)
    x1, x2 = _maps(shape)
    sums = _apply(estimators["trispectrum"], jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    q = jnp.asarray([0.9, 0.1, -0.3, 0.2])
    eager = cryospectra.rotate_multipoles(sums, q).cross
    np.testing.assert_allclose(
        jax.jit(lambda q: cryospectra.rotate_multipoles(sums, q).cross)(q),
        eager,
        rtol=1e-12,
        atol=1e-12,
    )
    many = jnp.stack([q, jnp.asarray([0.5, 0.5, 0.5, 0.5])])
    stacked = jax.vmap(lambda q: cryospectra.rotate_multipoles(sums, q).cross)(many)
    np.testing.assert_allclose(stacked[0], eager, rtol=1e-12, atol=1e-12)
    gradient = jax.grad(
        lambda q: jnp.sum(cryospectra.rotate_multipoles(sums, q).cross[..., 5:] ** 2)
    )(q)
    assert np.all(np.isfinite(np.asarray(gradient)))


def test_first_call_inside_jit_in_a_fresh_process():
    # The couplings are cached NumPy constants. Computed for the first time inside a user's
    # `jit`, they must still be concrete: a fresh process, so that nothing is cached yet.
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import jax, jax.numpy as jnp, numpy as np, cryospectra
        from cryospectra import HarmonicBasis
        from cryospectra import MultipoleBispectrum, MultipoleTrispectrum, correlate_shells
        from cryospectra import estimate_polyspectrum
        basis = HarmonicBasis(max_l=2, max_L=2)
        for shape, pair in (((16, 16, 16), (1, 2)), ((32, 32), (2, 3))):
            grid = cryospectra.FrequencyGrid(shape)
            bi = MultipoleBispectrum(grid, *pair, basis=basis)
            tri = MultipoleTrispectrum(grid, *pair, basis=basis)
            def run(a, b):
                r1, r2 = jnp.fft.rfftn(a), jnp.fft.rfftn(b)
                return estimate_polyspectrum(bi(r1, r1, r2)), correlate_shells(tri(r1, r2))
            x = jnp.asarray(np.random.default_rng(0).standard_normal(shape), jnp.float32)
            jax.block_until_ready(jax.jit(run)(x, x))
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        env=dict(os.environ, JAX_ENABLE_X64="0"), timeout=280,
    )  # fmt: skip
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]
