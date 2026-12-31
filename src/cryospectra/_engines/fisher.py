"""The Fisher matrices of the multipole estimators whose last leg is free: the bispectrum (its
third leg) and the trispectrum's three-shell form (its fourth).

For a flat spectrum, a configuration's sums respond to the true multipoles through
`F[j, k] = sum over configurations of w_j w_k`, the basis functions' products. Each function is a
combination of products of one-leg harmonics, `w_j = sum C[j, a, b, ...] u_a(p1) u_b(p2) ...`,
so with every combination of legs counted `F = C (G_1 x G_2 x ...) C^T`, with `G_k` the sum of
`u u^T` over shell k's grid points. The configurations the estimators leave out are subtracted:
those with K = 0 (p2 = -p1, when the first two shells are equal) and, with three legs, those whose
free fourth leg would be zero (p3 = p1 + p2). Divided by the number of configurations, `F` is the
identity in the continuum; on the grid its off-diagonal entries are the leakage between multipoles.
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np

from .._basis import HarmonicBasis
from .._precision import EXACT


CONDITION_LIMIT = 100.0  # configurations whose normalized Fisher matrix is worse are nan


@functools.lru_cache(maxsize=8)
def _full_grid(grid_key: tuple):
    """Every point of the full Fourier grid: its shell, index and frequency vector, in the same
    component order as the library's `grid.frequencies`."""
    from .._grid import FrequencyGrid

    real_shape = grid_key[0]
    grid = FrequencyGrid(
        real_shape,
        shell_width=grid_key[1],
        minimum_frequency=grid_key[2],
        maximum_frequency=grid_key[3],
    )
    with jax.enable_x64(True):
        stored = np.asarray(grid.frequencies, np.float64)
    full = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in real_shape], indexing="ij"), -1)
    columns = real_shape[-1] // 2  # the stored columns except Nyquist, which rfftfreq calls +0.5

    def matches(candidate):
        return np.allclose(candidate[..., :columns, :], stored[..., :columns, :])

    if not matches(full):
        full = full[..., ::-1]  # components in reverse axis order
        if not matches(full):
            raise RuntimeError("Could not match the grid's frequency convention.")
    half = np.asarray(grid.shell_indices)
    d = len(real_shape)
    index = np.indices(real_shape).reshape(d, -1).T
    kept = index[:, -1] <= real_shape[-1] // 2
    source = np.where(kept[:, None], index, (-index) % np.array(real_shape))
    shells = half[tuple(source.T)].reshape(real_shape)
    return grid.n_shells, shells, full


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm > 0, norm, 1.0)


def _evaluate(basis: HarmonicBasis, *directions: np.ndarray) -> np.ndarray:
    with jax.enable_x64(True):
        return np.asarray(basis(*(jnp.asarray(x, jnp.float64) for x in directions)), np.float64)


@functools.lru_cache(maxsize=16)
def _coefficients(basis: HarmonicBasis, n_legs: int, n_dims: int):
    """Each basis function as products of one-leg harmonics: C (n_functions, n_one ** n_legs),
    fitted on random directions, where the fit is exact (the functions lie in the products'
    span)."""
    degree = max(basis.l)
    leg = HarmonicBasis(max_l=degree, max_L=degree)
    rng = np.random.default_rng(0)
    n_one = _evaluate(leg, _unit(rng.standard_normal((1, n_dims)))).shape[-1]
    m = max(4 * n_one**n_legs, 2000)
    directions = [_unit(rng.standard_normal((m, n_dims))) for _ in range(n_legs)]
    values = _evaluate(basis, *directions)
    products = _evaluate(leg, directions[0])
    for x in directions[1:]:
        products = np.einsum("ma,mb->mab", products, _evaluate(leg, x)).reshape(m, -1)
    C = np.linalg.lstsq(products, values, rcond=None)[0].T
    if np.max(np.abs(products @ C.T - values)) > 1e-9 * np.max(np.abs(values)):
        raise RuntimeError("The basis functions are not products of one-leg harmonics here.")
    return leg, C


@functools.lru_cache(maxsize=256)
def fisher_matrix_of(grid_key: tuple, basis: HarmonicBasis, shells_of_legs: tuple) -> np.ndarray:
    """The normalized Fisher matrix of one configuration with legs on `shells_of_legs` (two for
    the bispectrum, three for the trispectrum's three-shell form), the last leg free."""
    n_shells, shells, full = _full_grid(grid_key)
    real_shape = np.array(grid_key[0])
    n_dims, n_legs = len(real_shape), len(shells_of_legs)
    leg, C = _coefficients(basis, n_legs, n_dims)
    points = [np.argwhere(shells == k) for k in shells_of_legs]
    directions = [_unit(full[tuple(p.T)]) for p in points]
    grams = [_evaluate(leg, x).T @ _evaluate(leg, x) for x in directions]
    kron = grams[0]
    for g in grams[1:]:
        kron = np.kron(kron, g)
    fisher = C @ kron @ C.T
    count = float(np.prod([len(p) for p in points]))
    if shells_of_legs[0] == shells_of_legs[1]:  # K = 0: p2 = -p1
        d1 = directions[0]
        if n_legs == 2:
            w = _evaluate(basis, d1, -d1)
        else:
            d3 = directions[2]
            first = np.repeat(d1, len(d3), axis=0)
            w = _evaluate(basis, first, -first, np.tile(d3, (len(d1), 1)))
        fisher -= w.T @ w
        count -= len(w)
    if n_legs == 3:  # the free fourth leg zero: p3 = p1 + p2 on shell k3
        for start in range(0, len(points[0]), 256):
            p1 = points[0][start : start + 256]
            K = (p1[:, None] + points[1][None]) % real_shape
            on = (shells[tuple(np.moveaxis(K, -1, 0))] == shells_of_legs[2]) & np.any(K != 0, -1)
            if on.any():
                i, j = np.nonzero(on)
                k_vectors = full[tuple(K[i, j].T)]
                w = _evaluate(
                    basis, _unit(full[tuple(p1[i].T)]), directions[1][j], _unit(k_vectors)
                )
                fisher -= w.T @ w
                count -= len(w)
    return fisher / count


def grid_key(grid) -> tuple:
    """A hashable key for the grid's shells: its shape, shell width and frequency range."""
    return (
        tuple(grid.real_shape),
        grid.shell_width,
        float(grid.minimum_frequency),
        float(grid.maximum_frequency),
    )


def fisher_inverses(grid, basis: HarmonicBasis, configurations: np.ndarray) -> np.ndarray:
    """The inverse normalized Fisher matrix of each configuration (rows of shells), nan where it
    is worse conditioned than `CONDITION_LIMIT`. Host-side constants: computed eagerly even when
    first reached under `jit`."""
    key = grid_key(grid)
    out = []
    for row in configurations:
        with jax.ensure_compile_time_eval():
            matrix = fisher_matrix_of(key, basis, tuple(int(k) for k in row))
        if np.all(np.isfinite(matrix)) and np.linalg.cond(matrix) <= CONDITION_LIMIT:
            out.append(np.linalg.inv(matrix))
        else:
            out.append(np.full_like(matrix, np.nan))
    return np.stack(out)


def deconvolve_configurations(
    result, names: tuple[str, ...], grid, basis: HarmonicBasis, shells: tuple
):
    """`result` with the fields `names` deconvolved: each configuration's sums multiplied by
    the inverse of its Fisher (response) matrix, and marked `deconvolved=True`. `shells` are the
    legs' shells, broadcasting to the configurations; any leading axes, such as pairs of inputs,
    are kept."""
    shells = np.broadcast_arrays(*(np.asarray(k) for k in shells))
    config_shape = shells[0].shape
    rows = np.stack([k.ravel() for k in shells], -1)
    inverse = fisher_inverses(grid, basis, rows)
    changed = {}
    for name in names:
        x = getattr(result, name)
        lead = x.shape[: x.ndim - len(config_shape) - 1]
        flat = x.reshape(*lead, len(rows), x.shape[-1])
        y = jnp.einsum("cab,...cb->...ca", jnp.asarray(inverse, flat.dtype), flat, precision=EXACT)
        changed[name] = y.reshape(x.shape)
    return dataclasses.replace(result, **changed, deconvolved=True)


def configuration_of(grid, *shells) -> tuple:
    """What `deconvolve` needs to rebuild a result's response, static (hashable) so that it is
    known at compile time: the grid's shells and each configuration's shells."""
    if not shells:
        return (grid_key(grid),)
    arrays = np.broadcast_arrays(*(np.asarray(k) for k in shells))
    rows = zip(*(a.ravel() for a in arrays), strict=True)
    rows = tuple(tuple(int(k) for k in row) for row in rows)
    return (grid_key(grid), rows, arrays[0].shape)
