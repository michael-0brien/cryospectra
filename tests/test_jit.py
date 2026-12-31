"""Every entry point works under `jax.jit` and `equinox.filter_jit`, giving the eager results.

Arrays that set shapes (shells, pairs, group labels) must be concrete: closed over from outside
the transformed function, or tuples (static under `equinox.filter_jit`). Host-side constants (the
deconvolution's response matrices) are computed eagerly even when first reached inside a trace.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedTrispectrum,
    GridDeconvolution,
    HarmonicBasis,
    MultipoleBispectrum,
    MultipolePowerspectrum,
    MultipoleTrispectrum,
)
from cryospectra._engines import fisher, power_multipoles


jax.config.update("jax_enable_x64", True)

GRID = cryospectra.FrequencyGrid((16, 16, 16))
BASIS = HarmonicBasis(max_l=1, max_L=1)
TRANSFORMS = {"jax.jit": jax.jit, "eqx.filter_jit": eqx.filter_jit}


def _inputs():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((2, 16, 16, 16))
    return jnp.fft.rfftn(jnp.asarray(x), axes=(1, 2, 3))


def _close(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        scale = np.nanmax(np.abs(y)) if np.any(np.isfinite(y)) and y.size else 1.0
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12 * scale, equal_nan=True)


def _cold_caches():
    for cached in (
        fisher._fisher_matrix_of,
        fisher._coefficients,
        fisher._full_grid,
        power_multipoles._fisher_matrices,
    ):
        cached.cache_clear()


@pytest.mark.parametrize("transform", TRANSFORMS.values(), ids=TRANSFORMS.keys())
def test_regrouping_with_concrete_labels(transform):
    r = _inputs()
    binned = BinnedTrispectrum(GRID, [1, 2, 2], [2, 3, 2])(r[0], r[1])
    multipole = MultipoleTrispectrum(GRID, [1, 2, 2], [2, 3, 2])(r[0], r[1])
    shell_groups = np.array([0, 1, 0])
    bin_groups = np.arange(binned.cross.shape[-1]) // 2
    cases = [
        (lambda s: s.sum_shell_pairs(shell_groups), binned),
        (lambda s: s.sum_shell_pairs(shell_groups), multipole),
        (lambda s: s.sum_wavevector_bins(bin_groups), binned),
        (lambda s: s.sum_shell_pairs((0, 1, 0)), multipole),  # a tuple: static, never traced
    ]
    for regroup, sums in cases:
        _close(transform(regroup)(sums), regroup(sums))


@pytest.mark.parametrize("transform", TRANSFORMS.values(), ids=TRANSFORMS.keys())
def test_deconvolution_first_reached_inside_the_trace(transform):
    r = _inputs()
    bispectrum = MultipoleBispectrum(GRID, [1, 2], [2, 2], basis=BASIS)
    power = MultipolePowerspectrum(GRID, BASIS)
    for run in (
        lambda x: cryospectra.deconvolve(bispectrum(x[0], x[0], x[1]), GridDeconvolution()),
        lambda x: cryospectra.deconvolve(power(x[0], x[1]), GridDeconvolution()),
    ):
        _cold_caches()
        traced = transform(run)(r)
        _close(traced, run(r))


def test_estimators_as_arguments():
    """Under `equinox.filter_jit`, an estimator can be an argument: its configuration is static."""
    r = _inputs()
    cases = [
        (BinnedTrispectrum(GRID, [1, 2], [2, 3]), (r[0], r[1])),
        (MultipoleTrispectrum(GRID, 2, 3), (r[0], r[1])),
        (MultipoleBispectrum(GRID, 1, 2, basis=BASIS), (r[0], r[0], r[1])),
        (MultipolePowerspectrum(GRID, BASIS), (r[0], r[1])),
    ]
    call = eqx.filter_jit(lambda estimator, inputs: estimator(*inputs))
    for estimator, inputs in cases:
        _close(call(estimator, inputs), estimator(*inputs))
