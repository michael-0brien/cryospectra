"""The bispectrum, against brute force, PolyBin3D and itself."""

import contextlib
import io
import math

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    HarmonicBasis,
    MultipoleBispectrum,
    estimate_polyspectrum,
)
from reference_bispectrum import brute


@pytest.mark.parametrize("shape", [(12, 12, 12), (20, 20)])
def test_shells_and_multipoles_match_brute_force(shape):
    rng = np.random.default_rng(1)
    grid = cryospectra.FrequencyGrid(shape)
    fields = [rng.standard_normal(shape) for _ in range(3)]
    rffts = [jnp.fft.rfftn(f) for f in fields]
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    a, b = int(s1[0]), int(s2[0])
    n_points = math.prod(shape)
    sums = BinnedBispectrum(grid, a, b, b)(*rffts)
    reference, count = brute(fields, grid, a, b, b)
    assert float(sums.cross) * n_points == pytest.approx(reference, rel=1e-10)
    assert float(sums.n_triangles) == count
    multipole_sums = MultipoleBispectrum(grid, a, b, basis=HarmonicBasis(max_l=2))(*rffts)
    for k, multipole in enumerate(multipole_sums._labels):
        reference, count = brute(fields, grid, a, b, None, multipole)
        assert float(multipole_sums.cross[k]) * n_points == pytest.approx(
            reference, rel=1e-9, abs=1e-6
        )
    assert float(multipole_sums.n_triangles) == count


@pytest.mark.parametrize("shells", [(2, 2), (2, 3)])
def test_equal_and_distinct_shell_multipoles_match_brute_force(shells):
    # equal shells reach K = 0 (p2 = -p1), which lies in no shell and is left out, as in
    # the binned bispectrum
    shape = (16, 16, 16)
    rng = np.random.default_rng(3)
    grid = cryospectra.FrequencyGrid(shape)
    fields = [
        rng.standard_normal(shape) + 0.5 for _ in range(3)
    ]  # a nonzero mean, so K = 0 would show
    rffts = [jnp.fft.rfftn(f) for f in fields]
    n_points = math.prod(shape)
    a, b = shells
    sums = MultipoleBispectrum(grid, a, b, basis=HarmonicBasis(max_l=2))(*rffts)
    for k, multipole in enumerate(sums._labels):
        reference, count = brute(fields, grid, a, b, None, multipole)
        assert float(sums.cross[k]) * n_points == pytest.approx(reference, rel=1e-9, abs=1e-6)
    assert float(sums.n_triangles) == count


def test_pairs_match_single_calls():
    rng = np.random.default_rng(2)
    shape = (16, 16, 16)
    grid = cryospectra.FrequencyGrid(shape)
    base = rng.standard_normal(shape) ** 2
    stack = jnp.stack([jnp.fft.rfftn(base + 0.3 * rng.standard_normal(shape)) for _ in range(3)])
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    estimator = BinnedBispectrum(grid, s1[:3], s2[:3], s2[:3])
    pairs = (np.array([0, 0, 2]), np.array([1, 2, 0]))
    many = estimator(stack, None, pairs=pairs)
    for k, (i, j) in enumerate(zip(*pairs, strict=True)):
        single = estimator(stack[i], stack[i], stack[j])
        np.testing.assert_allclose(many.cross[k], single.cross, rtol=1e-10)
    assert many.pair_1.tolist() == [0, 0, 2] and many.pair_2.tolist() == [1, 2, 0]


def test_binned_spectra_match_polybin3d():
    pb = pytest.importorskip("PolyBin3D")
    pytest.importorskip("pyfftw")
    n, dx = 24, 1.5
    rng = np.random.default_rng(3)
    field = rng.standard_normal((n, n, n))
    field = field + 0.6 * field**2
    field -= field.mean()
    grid = cryospectra.FrequencyGrid((n, n, n), dx)
    edges = np.concatenate([[float(grid.shell_bins[0]) - 1 / n], np.asarray(grid.shell_bins)])
    k_edges = 2 * np.pi * edges / dx  # PolyBin3D uses angular wavenumbers
    shells = np.arange(1, 7)
    with contextlib.redirect_stdout(io.StringIO()):
        base = pb.PolyBin3D([n * dx] * 3, [n] * 3, pixel_window="none", backend="fftw")
        power = pb.PSpec(base, k_edges[1:8], lmax=0).Pk_ideal(field)
        bspec = pb.BSpec(base, k_edges[1:8], lmax=0)
        bk = bspec.Bk_ideal(field)
    ours_p = np.asarray(estimate_polyspectrum(BinnedPowerspectrum(grid)(jnp.fft.rfftn(field))))[
        shells
    ]
    np.testing.assert_allclose(ours_p, np.ravel(power["p0"]), rtol=1e-8)
    triplets = np.asarray(
        [(shells[b1], shells[b2], shells[b3]) for b1, b2, b3, _ in bspec.all_bins]
    )
    sums = BinnedBispectrum(grid, triplets[:, 0], triplets[:, 1], triplets[:, 2])(
        jnp.fft.rfftn(field)
    )
    np.testing.assert_allclose(
        np.asarray(estimate_polyspectrum(sums)), np.ravel(bk["b0"]), rtol=1e-8
    )
