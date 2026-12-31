"""Power-spectrum multipoles: each shell's power and cross power resolved by direction.

For each shell and each function w of a `HarmonicBasis` of one direction (real spherical
harmonics Y_lm in 3D, sqrt(2) cos and sin of m theta in 2D), the sums are

    cross = sum over p in the shell of F_1(p) F_2*(p) w(p_hat),

with the real part for functions even under inversion and the imaginary part for odd ones
(odd l in 3D, odd m in 2D), and the same with |F_1|^2 and |F_2|^2 for each map with itself,
whose odd parts vanish for a real map.

Cosmology expands the power spectrum in Legendre polynomials of the angle to the line of sight
[1]. Here the expansion is in every harmonic of direction relative to the map's own axes, as
cryo-EM has no line of sight. The real or imaginary part follows from F(-p) = F*(p) for a real
map. Every multipole is normalized by the rotation-0 sums of each map with itself, as for the TSC
multipoles, so that the monopole is the FSC. Direction-resolved FSCs in cryo-EM are usually
computed over cones of directions instead [2].

Half-grid sum. The rfft grid stores one of each pair p, -p. For a function even under
inversion the pair contributes 2 Re(C w), for an odd one 2i Im(C) w, so with the mode weights m_p
(2 inside the half grid, 1 on its own boundary planes):

    Re or Im of (sum over the full grid of C w) = sum over the half grid of m_p (Re or Im of C) w.

Rotating multipoles are meaningful only for shells inside the sphere inscribed in the frequency
cube (at Nyquist a wavevector's direction is ambiguous), and on a lattice isotropic noise adds
its power times the shell's own lattice multipoles (see `MultipolePowerspectrum`).

References:
[1] K. Yamamoto, M. Nakamichi, A. Kamino, B. A. Bassett and H. Nishioka, "A measurement of the
    quadrupole power spectrum in the clustering of the 2dF QSO survey," PASJ 58, 93 (2006).
[2] Y. Z. Tan et al., "Addressing preferred specimen orientation in single-particle cryo-EM
    through tilting," Nat. Methods 14, 793 (2017).
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, Int

from .._basis import HarmonicBasis
from .._grid import FrequencyGrid
from .powerspectrum import _unit_factor
from .shells import make_mode_weights, sum_in_shells, unit_directions
from .sums import concrete_indices, safe_correlation, safe_divide


class MultipolePowerspectrumSums(eqx.Module, strict=True):
    """Power sums resolved by direction, returned by a `MultipolePowerspectrum` estimator: per
    shell, one entry per function of its `HarmonicBasis` (`multipole_names` lists them).

    - `cross`: the real (or, for functions odd under inversion, imaginary) part of
      sum over the shell of F_1(p) F_2*(p) w(p_hat).
    - `self_1`, `self_2`: the same with |F_1|^2 and |F_2|^2 (odd parts are zero).
    - `n_modes`: the number of modes in each shell.
    - `shell_centres`: the centre of each shell, in inverse units of `grid_spacing`.
    - `basis`: the `HarmonicBasis` of the multipoles.
    - `grid_spacing`, `real_shape`: the grid, for the physical unit factor.
    - `deconvolved`: whether `deconvolve` has been applied.
    - `configuration`: the grid's shells and the configurations', recorded for `deconvolve`.
    - `pair_1`, `pair_2`: for results over many pairs of inputs, their identifiers.

    Axes: `(*batch, n_shells, n_multipoles)`, the batch being the pairs with `pairs`. Read
    with `correlate_shells` (FSC multipoles, each divided by the monopole's self sums: the
    monopole is the FSC) and `estimate_polyspectrum`.
    """

    cross: Float[Array, "*batch n_shells n_multipoles"]
    self_1: Float[Array, "*batch n_shells n_multipoles"]
    self_2: Float[Array, "*batch n_shells n_multipoles"]
    n_modes: Float[Array, " n_shells"]
    shell_centres: Float[Array, " n_shells"]
    basis: HarmonicBasis = eqx.field(static=True)
    grid_spacing: float = eqx.field(static=True)
    real_shape: tuple[int, ...] = eqx.field(static=True)
    deconvolved: bool = eqx.field(static=True, default=False)
    configuration: tuple | None = eqx.field(static=True, default=None)
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None

    def __check_init__(self):
        if (self.pair_1 is None) != (self.pair_2 is None):
            raise ValueError("`pair_1` and `pair_2` must both be given or both be `None`.")
        if self.cross.shape[-1:] != (len(self._labels),):
            raise ValueError("The last axis of the sums must have one entry per multipole.")
        if self.cross.shape[-2:-1] != self.n_modes.shape:
            raise ValueError("The sums must have one row per shell, as `n_modes` does.")

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return () if self.pair_1 is None else (0,)

    @property
    def _labels(self) -> tuple:
        return self.basis._labels(len(self.real_shape), 1)

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the last axis."""
        return self.basis._names(len(self.real_shape), 1)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's parity, "even" or "odd" (see `HarmonicBasis`), or "none"."""
        return self.basis._parities(len(self.real_shape), 1)


FISHER_CONDITION_LIMIT = 100.0  # shells whose normalized Fisher matrix is worse are nan


@functools.lru_cache(maxsize=16)
def _fisher_matrices(
    real_shape: tuple[int, ...],
    shell_width: float | None,
    minimum_frequency: float,
    maximum_frequency: float,
    basis: HarmonicBasis,
) -> np.ndarray:
    """Each shell's Fisher matrix for a flat spectrum, divided by the shell's number of modes:
    the average, over the shell's grid points, of the product of every two basis functions.
    In the continuum it is the identity; on the grid, its off-diagonal entries are the leakage
    between multipoles. Computed once per grid and basis, in double precision."""
    grid = FrequencyGrid(
        real_shape,
        shell_width=shell_width,
        minimum_frequency=minimum_frequency,
        maximum_frequency=maximum_frequency,
    )
    n_dims = len(real_shape)
    with jax.enable_x64(True):
        weights = np.asarray(make_mode_weights(grid.rfftn_shape, grid.real_shape), np.float64)
        directions = unit_directions(jnp.asarray(grid.frequencies, jnp.float64))
        functions = np.asarray(basis(directions), np.float64)
    n = functions.shape[-1]
    values, weights = functions.reshape(-1, n), weights.ravel()
    shells = np.asarray(grid.shell_indices).ravel()
    keep = (shells < grid.n_shells) & (weights > 0)
    values, weights, shells = values[keep], weights[keep], shells[keep]
    odd = np.asarray(basis._inversion_odd(n_dims, 1))
    same_parity = odd[:, None] == odd[None, :]  # products of mixed parity cancel over a shell
    out = np.full((grid.n_shells, n, n), np.nan)
    for shell in range(grid.n_shells):
        on = shells == shell
        if on.any():
            v, w = values[on], weights[on]
            out[shell] = np.where(same_parity, (v * w[:, None]).T @ v, 0.0) / w.sum()
    return out


def _fisher_inverse(grid, basis: HarmonicBasis) -> np.ndarray:
    """The inverse of each shell's normalized Fisher matrix; nan for shells too poorly sampled
    for the basis (condition number above `FISHER_CONDITION_LIMIT`). Host-side constants: computed
    eagerly even when first reached under `jit`."""
    with jax.ensure_compile_time_eval():
        matrices = _fisher_matrices(
            tuple(grid.real_shape),
            grid.shell_width,
            float(grid.minimum_frequency),
            float(grid.maximum_frequency),
            basis,
        )
    out = np.full_like(matrices, np.nan)
    for shell, matrix in enumerate(matrices):
        if np.all(np.isfinite(matrix)) and np.linalg.cond(matrix) <= FISHER_CONDITION_LIMIT:
            out[shell] = np.linalg.inv(matrix)
    return out


def compute_powerspectrum_multipole_sums(
    grid: FrequencyGrid,
    basis: HarmonicBasis,
    rfft_spectrum_1: Inexact[Array, "..."],
    rfft_spectrum_2: Inexact[Array, "..."] | None = None,
    *,
    pairs: tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]] | None = None,
    ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    input_batch_size: int | None = None,
) -> MultipolePowerspectrumSums:
    """The sums of `MultipolePowerspectrumSums`: for two inputs with any matching leading batch
    axes (compared element by element), or, with `pairs`, for the listed pairs of two stacks,
    each input's own sums computed once. Inputs and pairs are taken `input_batch_size` at a
    time (`None`: one at a time)."""
    n_dims = len(grid.real_shape)
    real = jnp.real(rfft_spectrum_1).dtype
    weights = make_mode_weights(grid.rfftn_shape, grid.real_shape).astype(real)
    functions = basis(unit_directions(grid.frequencies)).astype(real)  # (*rfft, n)
    odd = jnp.asarray(basis._inversion_odd(n_dims, 1))
    n_shells = grid.n_shells

    def shell_sums(terms):  # (*rfft, n) -> (n_shells, n)
        return sum_in_shells(grid.shell_indices, terms * weights[..., None], n_shells)

    def cross_sums(f1, f2):
        cross = f1 * jnp.conjugate(f2)
        part = jnp.where(odd, jnp.imag(cross)[..., None], jnp.real(cross)[..., None])
        return shell_sums(part * functions)

    def self_sums(f):  # odd functions vanish on |F|^2
        return shell_sums((jnp.abs(f) ** 2)[..., None] * functions * (~odd))

    second = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
    pair_1 = pair_2 = None
    if pairs is None:
        if rfft_spectrum_1.shape != second.shape:
            raise ValueError("The two inputs must have the same shape.")
        if rfft_spectrum_1.shape[-n_dims:] != grid.rfftn_shape:
            raise ValueError("The inputs' last axes must be the grid's rfft shape.")
        batch = rfft_spectrum_1.shape[:-n_dims]
        flat_1 = rfft_spectrum_1.reshape(-1, *grid.rfftn_shape)
        flat_2 = second.reshape(-1, *grid.rfftn_shape)

        def one(f):
            return cross_sums(f[0], f[1]), self_sums(f[0]), self_sums(f[1])

        cross, self_1, self_2 = (
            x.reshape(*batch, *x.shape[1:])
            for x in jax.lax.map(one, (flat_1, flat_2), batch_size=input_batch_size)
        )
    else:
        index_1, index_2 = (concrete_indices(x, "`pairs` indices") for x in pairs)
        if index_1.shape != index_2.shape or index_1.ndim != 1:
            raise ValueError("`pairs` must be two one-dimensional index arrays of equal length.")
        if rfft_spectrum_1.shape[1:] != grid.rfftn_shape or second.shape[1:] != grid.rfftn_shape:
            raise ValueError("With `pairs`, inputs must be stacks of rfft spectra (n, *rfft).")
        own_1 = jax.lax.map(self_sums, rfft_spectrum_1, batch_size=input_batch_size)
        own_2 = (
            own_1
            if rfft_spectrum_2 is None
            else jax.lax.map(self_sums, second, batch_size=input_batch_size)
        )
        cross = jax.lax.map(
            lambda ij: cross_sums(rfft_spectrum_1[ij[0]], second[ij[1]]),
            (jnp.asarray(index_1), jnp.asarray(index_2)),
            batch_size=input_batch_size,
        )
        self_1, self_2 = own_1[index_1], own_2[index_2]
        if ids is None:
            ids_1 = np.arange(rfft_spectrum_1.shape[0])
            ids_2 = ids_1 if rfft_spectrum_2 is None else np.arange(second.shape[0])
        else:
            ids_1, ids_2 = (np.asarray(x, dtype=int) for x in ids)
        pair_1, pair_2 = jnp.asarray(ids_1[index_1]), jnp.asarray(ids_2[index_2])
    counts = jnp.round(sum_in_shells(grid.shell_indices, weights[..., None], n_shells)[:, 0])
    return MultipolePowerspectrumSums(
        cross=cross,
        self_1=self_1,
        self_2=self_2,
        n_modes=counts,
        shell_centres=jnp.asarray(grid.shell_centres()),
        basis=basis,
        grid_spacing=grid.grid_spacing,
        real_shape=grid.real_shape,
        pair_1=pair_1,
        pair_2=pair_2,
    )


def fsc_multipoles(sums: MultipolePowerspectrumSums) -> Float[Array, "*batch n_shells n"]:
    """Each multipole of the cross power, divided by the monopole's self sums: the monopole is
    the FSC, as for the TSC multipoles."""
    return safe_correlation(sums.cross, sums.self_1[..., :1], sums.self_2[..., :1])


def powerspectrum_multipoles(sums: MultipolePowerspectrumSums) -> Float[Array, "*batch n_shells n"]:
    """Each multipole of the cross power per mode, in the binned power spectrum's units."""
    return safe_divide(sums.cross, sums.n_modes[:, None]) * _unit_factor(
        sums.grid_spacing, sums.real_shape, 2
    )
