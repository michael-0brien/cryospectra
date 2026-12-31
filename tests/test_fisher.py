"""Normalizing the power-spectrum multipoles by the grid's Fisher matrix: the coefficients of a
direction dependence built from the basis come back exactly on every shell, and a flat spectrum
leaves no anisotropic multipoles (the lattice term is removed)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import GridDeconvolution, HarmonicBasis, MultipolePowerspectrum, deconvolve
from cryospectra._engines.fisher import _fisher_matrix_of, _grid_key
from cryospectra._engines.internal import unit_directions
from cryospectra._engines.power_multipoles import _fisher_matrices


jax.config.update("jax_enable_x64", True)
BASIS = HarmonicBasis(max_l=4, max_L=4)
SHAPES = [(32, 32), (16, 16, 16)]


def _deconvolved(estimator):
    """The estimator's results, deconvolved for the grid."""
    return lambda *inputs: deconvolve(estimator(*inputs), GridDeconvolution())


def _matrices(estimator, *legs):
    """The response matrices `GridDeconvolution` inverts, from the private engine functions."""
    grid = estimator.grid
    if not legs:
        return _fisher_matrices(*_grid_key(grid), estimator.basis)
    return np.stack([_fisher_matrix_of(_grid_key(grid), estimator.basis, tuple(legs))])[0]


def _setting(shape):
    grid = cryospectra.FrequencyGrid(shape)
    estimator = _deconvolved(MultipolePowerspectrum(grid, BASIS))
    functions = np.asarray(BASIS(unit_directions(grid.frequencies)))  # (*rfft, n)
    odd = np.asarray(BASIS._inversion_odd(len(shape), 1))  # odd under p -> -p: a power has none
    return grid, estimator, functions, odd


def _recovered(sums):
    return np.asarray(sums.cross) / np.asarray(sums.n_modes)[:, None]


@pytest.mark.parametrize("shape", SHAPES)
def test_even_coefficients_are_recovered_exactly(shape):
    grid, estimator, functions, odd = _setting(shape)
    rng = np.random.default_rng(0)
    coefficients = np.where(odd, 0.0, rng.uniform(-0.3, 0.3, len(odd)))
    coefficients[0] = 3.0  # the monopole keeps the power positive
    power = functions @ coefficients
    assert np.all(power > 0)
    field = jnp.asarray(np.sqrt(power) + 0j)
    recovered = _recovered(estimator(field, field))
    finite = np.all(np.isfinite(recovered), axis=1)
    inside = np.asarray(grid.shell_centres()) < 0.5 - 1 / min(shape)  # inside the inscribed sphere
    assert finite[2:][inside[2:]].all()  # there, every shell but the smallest resolves the basis
    np.testing.assert_allclose(
        recovered[finite], np.broadcast_to(coefficients, recovered[finite].shape), atol=1e-10
    )
    plain = _recovered(MultipolePowerspectrum(grid, BASIS)(field, field))
    assert np.max(np.abs(plain[finite] - coefficients)) > 1e-3  # the plain sums leak


@pytest.mark.parametrize("shape", SHAPES)
def test_odd_coefficients_are_recovered_exactly(shape):
    grid, estimator, functions, odd = _setting(shape)
    rng = np.random.default_rng(1)
    odd_part = np.where(odd, rng.uniform(-0.3, 0.3, len(odd)), 0.0)
    g = functions @ odd_part  # an odd function of direction: the cross power's imaginary part
    first, second = jnp.ones(g.shape, complex), jnp.asarray(1.0 - 1j * g)
    recovered = _recovered(estimator(first, second))
    expected = odd_part.copy()
    expected[0] = 1.0  # the real part is flat
    finite = np.all(np.isfinite(recovered), axis=1)
    np.testing.assert_allclose(
        recovered[finite], np.broadcast_to(expected, recovered[finite].shape), atol=1e-10
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_a_flat_spectrum_has_no_anisotropic_multipoles(shape):
    grid, estimator, _, _ = _setting(shape)
    flat = jnp.ones(grid.rfftn_shape, complex)
    corrected = _recovered(estimator(flat, flat))
    plain = _recovered(MultipolePowerspectrum(grid, BASIS)(flat, flat))
    finite = np.all(np.isfinite(corrected), axis=1)
    np.testing.assert_allclose(corrected[finite][:, 1:], 0.0, atol=1e-10)
    assert np.max(np.abs(plain[finite][:, 1:])) > 1e-2  # the lattice term, without the correction


def test_the_fisher_matrix():
    grid = cryospectra.FrequencyGrid((32, 32, 32))
    matrices = _matrices(MultipolePowerspectrum(grid, BASIS))
    assert matrices.shape == (grid.n_shells, len(BASIS._labels(3, 1)), len(BASIS._labels(3, 1)))
    shell = 12
    assert np.allclose(np.diag(matrices[shell]), 1.0, atol=0.1)  # close to the continuum's identity
    assert 0 < np.max(np.abs(matrices[shell] - np.diag(np.diag(matrices[shell])))) < 0.1
    assert np.linalg.cond(matrices[shell]) < 2
    with pytest.raises(TypeError, match="binned sums have none"):
        deconvolve(
            cryospectra.BinnedPowerspectrum(grid)(jnp.ones(grid.rfftn_shape, complex)),
            GridDeconvolution(),
        )


def test_sums_record_it_and_it_works_under_jit():
    grid, estimator, _, _ = _setting((16, 16, 16))
    rng = np.random.default_rng(2)
    r = jnp.fft.rfftn(jnp.asarray(rng.standard_normal((16, 16, 16))))
    eager = estimator(r, r)
    assert eager.deconvolved and not MultipolePowerspectrum(grid, BASIS)(r, r).deconvolved
    compiled = eqx.filter_jit(lambda e, x: e(x, x))(estimator, r)
    scale = np.nanmax(np.abs(np.asarray(eager.cross)))
    np.testing.assert_allclose(
        np.asarray(compiled.cross), np.asarray(eager.cross), atol=1e-12 * scale, equal_nan=True
    )


# --- the bispectrum (third leg free) and the trispectrum's three-shell form (fourth leg free)


def _full(grid):
    """Shells, indices and frequency vectors of the full grid, as the library stores half."""
    shape = grid.real_shape
    half = np.asarray(grid.shell_indices)
    index = np.indices(shape).reshape(len(shape), -1).T
    source = np.where((index[:, -1] <= shape[-1] // 2)[:, None], index, (-index) % np.array(shape))
    shells = half[tuple(source.T)].reshape(shape)
    full = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij"), -1)
    columns = shape[-1] // 2  # the stored columns but the Nyquist one, which rfftfreq calls +0.5
    if not np.allclose(full[..., :columns, :], np.asarray(grid.frequencies)[..., :columns, :]):
        full = full[..., ::-1]
    return shells, full


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm > 0, norm, 1)


def _brute_fisher(grid, basis, legs):
    """Every configuration the estimators count, enumerated: legs on their shells, K != 0 and,
    with three legs, the free fourth leg nonzero and on a shell."""
    shells, full = _full(grid)
    shape = np.array(grid.real_shape)
    points = [np.argwhere(shells == k) for k in legs]
    grids = np.meshgrid(*[np.arange(len(p)) for p in points], indexing="ij")
    chosen = [p[g.ravel()] for p, g in zip(points, grids, strict=True)]
    K = (chosen[0] + chosen[1]) % shape
    valid = np.any(K != 0, -1) & (shells[tuple(K.T)] < grid.n_shells)
    if len(legs) == 3:
        p4 = (K - chosen[2]) % shape
        valid &= np.any(p4 != 0, -1) & (shells[tuple(p4.T)] < grid.n_shells)
    directions = [jnp.asarray(_unit(full[tuple(c[valid].T)])) for c in chosen]
    w = np.asarray(basis(*directions))
    return w.T @ w / valid.sum(), int(valid.sum())


@pytest.mark.parametrize(
    "shape, legs", [((32, 32), (3, 5)), ((32, 32), (4, 4)), ((16, 16, 16), (3, 4))]
)
def test_bispectrum_fisher_matrix_against_brute_force(shape, legs):
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=2, max_L=2)
    plain_estimator = cryospectra.MultipoleBispectrum(grid, *legs, basis=basis)
    estimator = _deconvolved(plain_estimator)
    expected, count = _brute_fisher(grid, basis, legs)
    np.testing.assert_allclose(_matrices(plain_estimator, *legs), expected, atol=1e-12)
    r = jnp.fft.rfftn(jnp.asarray(np.random.default_rng(3).standard_normal(shape)))
    corrected = estimator(r, r, r)
    assert corrected.deconvolved and int(corrected.n_triangles) == count
    plain = cryospectra.MultipoleBispectrum(grid, *legs, basis=basis)(r, r, r)
    target = np.linalg.solve(expected, np.asarray(plain.cross))
    scale = np.abs(target).max()
    np.testing.assert_allclose(np.asarray(corrected.cross), target, rtol=1e-9, atol=1e-12 * scale)


@pytest.mark.parametrize(
    "shape, legs", [((32, 32), (3, 4, 2)), ((32, 32), (3, 3, 4)), ((20, 20, 20), (2, 2, 1))]
)
def test_three_shell_fisher_matrix_against_brute_force(shape, legs):
    grid = cryospectra.FrequencyGrid(shape)
    basis = HarmonicBasis(max_l=1, max_L=1)
    plain_estimator = cryospectra.MultipoleTrispectrum(grid, *legs, basis=basis)
    estimator = _deconvolved(plain_estimator)
    expected, count = _brute_fisher(grid, basis, legs)
    np.testing.assert_allclose(_matrices(plain_estimator, *legs), expected, atol=1e-12)
    rng = np.random.default_rng(4)
    a, b = (jnp.fft.rfftn(jnp.asarray(rng.standard_normal(shape))) for _ in range(2))
    corrected = estimator(a, b)
    plain = cryospectra.MultipoleTrispectrum(grid, *legs, basis=basis)(a, b)
    assert corrected.deconvolved and int(np.asarray(corrected.n_quadrilaterals).sum()) == count
    for name in ("cross", "disconnected_cross"):
        np.testing.assert_allclose(
            np.asarray(getattr(corrected, name)),
            np.linalg.solve(expected, np.asarray(getattr(plain, name))),
            rtol=1e-8,
            atol=1e-12 * np.abs(np.asarray(getattr(plain, name))).max(),
        )


def test_the_diagonal_trispectrum_is_refused():
    grid = cryospectra.FrequencyGrid((24, 24))
    sums = cryospectra.MultipoleTrispectrum(grid, 3, 4, basis=BASIS)(
        *(jnp.ones(grid.rfftn_shape, complex),) * 2
    )
    with pytest.raises(ValueError, match="three-shell form"):
        deconvolve(sums, GridDeconvolution())


def test_the_one_shot_keyword_is_deconvolve_then_read():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    r = jnp.fft.rfftn(jnp.asarray(np.random.default_rng(9).standard_normal((16, 16, 16))))
    one_shot = cryospectra.powerspectrum(r, grid, basis=BASIS, deconvolution=GridDeconvolution())
    by_hand = cryospectra.estimate_polyspectrum(
        deconvolve(MultipolePowerspectrum(grid, BASIS)(r), GridDeconvolution())
    )
    np.testing.assert_allclose(
        np.asarray(one_shot), np.asarray(by_hand), rtol=1e-12, equal_nan=True
    )
    with pytest.raises(TypeError, match="binned sums have none"):
        cryospectra.powerspectrum(r, grid, deconvolution=GridDeconvolution())
