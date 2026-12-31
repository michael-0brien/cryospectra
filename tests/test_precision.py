"""Every matrix product runs at full precision.

On a GPU, JAX's default precision lets float32 and complex64 matrix products run in TF32 (relative
errors near 1e-3). The library passes `precision=HIGHEST` to each one
(`cryospectra._internal.EXACT`). The first test checks the traced programs, so it fails on any
backend when a product lacks it; the second checks the float32 values themselves, which only a GPU
(or TPU) puts to the test.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BatchSizes,
    BinnedBispectrum,
    BinnedTrispectrum,
    ExecutionOptions,
    GridDeconvolution,
    HarmonicBasis,
    MultipoleBispectrum,
    MultipolePowerspectrum,
    MultipoleTrispectrum,
)


def _subjaxprs(value):
    if hasattr(value, "eqns"):
        yield value
    elif hasattr(value, "jaxpr") and hasattr(value.jaxpr, "eqns"):
        yield value.jaxpr
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _subjaxprs(v)


def _dot_precisions(jaxpr):
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            yield eqn.params["precision"]
        for value in eqn.params.values():
            for sub in _subjaxprs(value):
                yield from _dot_precisions(sub)


def _exact(precision) -> bool:
    if precision is None:
        return False
    parts = precision if isinstance(precision, tuple) else (precision,)
    return all(p == jax.lax.Precision.HIGHEST for p in parts)


def _programs():
    """(name, function, arguments) for each estimator family, regrouping method and reader."""
    rng = np.random.default_rng(0)
    grid_3d, grid_2d = cryospectra.FrequencyGrid((16, 16, 16)), cryospectra.FrequencyGrid((16, 16))
    r3 = jnp.fft.rfftn(
        jnp.asarray(rng.standard_normal((2, 16, 16, 16)), jnp.float32), axes=(1, 2, 3)
    )
    r2 = jnp.fft.rfftn(jnp.asarray(rng.standard_normal((2, 16, 16)), jnp.float32), axes=(1, 2))
    rotating = HarmonicBasis(max_l=1, max_L=1)
    pairs = (np.array([0, 0]), np.array([0, 1]))
    small = ExecutionOptions(batch_sizes=BatchSizes(harmonic=2, shell=1, pair=1))
    binned_t = BinnedTrispectrum(grid_3d, [1, 2], [2, 3], parity="both")
    multipole_t = MultipoleTrispectrum(grid_3d, 2, 3)
    multipole_t2 = MultipoleTrispectrum(grid_2d, 2, 3, basis=HarmonicBasis(max_l=2, max_L=0))
    multipole_b = MultipoleBispectrum(grid_3d, [1, 2], [2, 2], basis=rotating)
    multipole_p = MultipolePowerspectrum(grid_3d, rotating)
    n_bins = binned_t(r3[0], r3[1]).cross.shape[-1]  # |K| bins
    grouped_t = MultipoleTrispectrum(grid_3d, 2, 3, execution=small)
    grouped_b = MultipoleBispectrum(grid_3d, 1, 2, basis=rotating, execution=small)
    binned_b = BinnedBispectrum(grid_3d, [1, 2], [2, 2], [2, 3])
    two_pairs_t = MultipoleTrispectrum(grid_3d, [1, 2], [2, 3])
    rotation = jnp.asarray(np.eye(3)[[1, 2, 0]])  # a cyclic permutation: a proper rotation
    return [
        ("binned trispectrum", lambda x: binned_t(x[0], x[1]), r3),
        ("binned trispectrum, pairs", lambda x: binned_t(x, None, pairs=pairs), r3),
        ("multipole trispectrum", lambda x: multipole_t(x[0], x[1]), r3),
        (
            "multipole trispectrum, grouped",
            lambda x: grouped_t(x[0], x[1]),
            r3,
        ),
        ("multipole trispectrum, pairs", lambda x: multipole_t(x, None, pairs=pairs), r3),
        ("multipole trispectrum 2D", lambda x: multipole_t2(x[0], x[1]), r2),
        (
            "binned bispectrum",
            lambda x: binned_b(x[0], x[0], x[1]),
            r3,
        ),
        ("multipole bispectrum, rotating", lambda x: multipole_b(x[0], x[0], x[1]), r3),
        (
            "multipole bispectrum, grouped",
            lambda x: grouped_b(x[0], x[0], x[1]),
            r3,
        ),
        ("multipole power spectrum", lambda x: multipole_p(x[0], x[1]), r3),
        ("sum_wavevector_bins", lambda x: binned_t(x[0], x[1]).sum_wavevector_bins(), r3),
        (
            "sum_wavevector_bins, groups",
            lambda x: binned_t(x[0], x[1]).sum_wavevector_bins(np.arange(n_bins) // 2),
            r3,
        ),
        (
            "binned sum_shell_pairs, groups",
            lambda x: binned_t(x[0], x[1]).sum_shell_pairs(np.array([0, 0])),
            r3,
        ),
        (
            "multipole sum_shell_pairs, groups",
            lambda x: two_pairs_t(x[0], x[1]).sum_shell_pairs(np.array([0, 0])),
            r3,
        ),
        ("readers", lambda x: cryospectra.estimate_polyspectrum(multipole_t(x[0], x[1])), r3),
        ("tsc", lambda x: cryospectra.correlate_shells(binned_t(x[0], x[1])), r3),
        (
            "deconvolve",
            lambda x: cryospectra.deconvolve(multipole_b(x[0], x[0], x[1]), GridDeconvolution()),
            r3,
        ),
        (
            "rotate_multipoles",
            lambda x: cryospectra.rotate_multipoles(multipole_p(x[0], x[1]), rotation),
            r3,
        ),
        ("basis functions", lambda x: rotating(*(jnp.real(x[0, :4, 0, :3]),) * 2), r3),
    ]


PROGRAMS = _programs()


@pytest.mark.parametrize("name, fn, x", PROGRAMS, ids=[p[0] for p in PROGRAMS])
def test_every_matrix_product_is_exact(name, fn, x):
    precisions = list(_dot_precisions(jax.make_jaxpr(fn)(x).jaxpr))
    inexact = [p for p in precisions if not _exact(p)]
    assert not inexact, f"{name}: {len(inexact)} of {len(precisions)} matrix products not HIGHEST"


def test_the_check_sees_products():
    """The programs do hold matrix products (so the check above is not vacuous)."""
    counts = {
        name: len(list(_dot_precisions(jax.make_jaxpr(fn)(x).jaxpr))) for name, fn, x in PROGRAMS
    }
    for name in ("multipole trispectrum", "multipole bispectrum, rotating", "deconvolve"):
        assert counts[name] > 0, counts
    bare = jax.make_jaxpr(lambda a: a @ a)(jnp.ones((4, 4), jnp.float32))
    assert not _exact(next(_dot_precisions(bare.jaxpr)))


@pytest.mark.parametrize("dims", [3, 2])
def test_float32_contractions_match_float64(dims):
    """Float32 multipole sums agree with float64 to float32 rounding, not TF32's (~1e-3)."""
    shape = (32,) * dims
    rng = np.random.default_rng(1)
    x1, x2 = rng.standard_normal((2, *shape))
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=2, max_L=0)
    estimator = MultipoleTrispectrum(grid, 3, 4, basis=basis)
    single = estimator(*(jnp.fft.rfftn(jnp.asarray(x, jnp.float32)) for x in (x1, x2)))
    double = estimator(*(jnp.fft.rfftn(jnp.asarray(x, jnp.float64)) for x in (x1, x2)))
    for name in ("cross", "self_1", "self_2"):
        got, want = np.asarray(getattr(single, name)), np.asarray(getattr(double, name))
        np.testing.assert_allclose(got, want, rtol=0, atol=3e-5 * np.abs(want).max(), err_msg=name)
