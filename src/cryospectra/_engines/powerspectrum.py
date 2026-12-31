"""The power spectrum: binned two-point sums of one or two inputs."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, Int

from .._grid import FrequencyGrid
from .internal import (
    concrete_indices,
    make_mode_weights,
    safe_correlation,
    safe_divide,
    sum_in_shells,
)


class BinnedPowerspectrumSums(eqx.Module, strict=True):
    """The binned two-point sums of two inputs, per shell, from which the FSC and the
    binned power spectra are formed.

    - `cross`: `Re sum F_1 F_2*` over each shell's modes; `self_1`, `self_2`: `sum |F_i|^2`.
      Sums run over the full Fourier grid (each `rfftn` mode weighted by its Hermitian
      multiplicity), excluding the zero mode.
    - `n_modes`: the number of modes in each shell, the literature's normalization.
    - `shell_centres`: the centre of each shell, in inverse units of `grid_spacing`.
    - `grid_spacing`, `real_shape`: for the physical unit factor `dx^d / N`.
    - `pair_1`, `pair_2`: for results over many pairs of inputs, their identifiers.
    """

    cross: Float[Array, "*pairs n_shells"]
    self_1: Float[Array, "*pairs n_shells"]
    self_2: Float[Array, "*pairs n_shells"]
    n_modes: Float[Array, " n_shells"]
    shell_centres: Float[Array | np.ndarray, " n_shells"]
    grid_spacing: float = eqx.field(static=True)
    real_shape: tuple[int, ...] = eqx.field(static=True)
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None

    def __check_init__(self):
        if not (self.cross.shape == self.self_1.shape == self.self_2.shape):
            raise ValueError("The cross and self sums must share one shape.")
        if self.cross.shape[-1:] != self.n_modes.shape:
            raise ValueError("The sums must have one entry per shell, as `n_modes` does.")

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return () if self.pair_1 is None else (0,)


@eqx.filter_jit
def _shell_sums(values, shell_indices, weights, n_shells):
    """Weighted sums of a real per-mode quantity in each shell, for a stack of them."""
    weights = weights.astype(values.dtype)  # constants follow the data's precision

    def one(v):
        return sum_in_shells(shell_indices, (v * weights)[..., None], n_shells)[:, 0]

    return jax.vmap(one)(values)


def compute_powerspectrum_sums(
    grid: FrequencyGrid,
    rfft_spectrum_1: Inexact[Array, "..."],
    rfft_spectrum_2: Inexact[Array, "..."] | None = None,
    *,
    pairs: tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]] | None = None,
    ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    input_batch_size: int | None = None,
) -> BinnedPowerspectrumSums:
    """The engine behind the `BinnedPowerspectrum` estimator. With `pairs`, inputs and pairs
    of inputs are taken `input_batch_size` at a time (`None`: one at a time), so memory grows
    with the batch, not with the number of pairs."""
    n_dims = len(grid.real_shape)
    weights = make_mode_weights(grid.rfftn_shape, grid.real_shape)
    n_shells = grid.n_shells
    counts = jnp.round(
        _shell_sums(
            jnp.ones((1, *grid.rfftn_shape), jnp.real(rfft_spectrum_1).dtype),
            grid.shell_indices,
            weights,
            n_shells,
        )[0]
    )
    centres = grid.shell_centres()
    if pairs is None:
        second = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
        if rfft_spectrum_1.ndim != n_dims or second.ndim != n_dims:
            raise ValueError("Without `pairs`, pass one input each; use `pairs` for stacks.")
        stack = jnp.stack(
            [
                (rfft_spectrum_1 * jnp.conjugate(second)).real,
                jnp.abs(rfft_spectrum_1) ** 2,
                jnp.abs(second) ** 2,
            ]
        )
        cross, self_1, self_2 = _shell_sums(stack, grid.shell_indices, weights, n_shells)
        return BinnedPowerspectrumSums(
            cross=cross,
            self_1=self_1,
            self_2=self_2,
            n_modes=counts,
            shell_centres=centres,
            grid_spacing=grid.grid_spacing,
            real_shape=grid.real_shape,
        )
    index_1, index_2 = (concrete_indices(x, "`pairs` indices") for x in pairs)
    stack_2 = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
    if rfft_spectrum_1.ndim != n_dims + 1 or stack_2.ndim != n_dims + 1:
        raise ValueError("With `pairs`, inputs must be stacks with one leading axis.")

    def power(f):  # one input's power, per shell
        return _shell_sums((jnp.abs(f) ** 2)[None], grid.shell_indices, weights, n_shells)[0]

    def cross_power(ij):  # one pair's cross power, per shell
        product = (rfft_spectrum_1[ij[0]] * jnp.conjugate(stack_2[ij[1]])).real
        return _shell_sums(product[None], grid.shell_indices, weights, n_shells)[0]

    power_1 = jax.lax.map(power, rfft_spectrum_1, batch_size=input_batch_size)
    power_2 = (
        power_1
        if rfft_spectrum_2 is None
        else jax.lax.map(power, stack_2, batch_size=input_batch_size)
    )
    cross = jax.lax.map(
        cross_power, (jnp.asarray(index_1), jnp.asarray(index_2)), batch_size=input_batch_size
    )
    if ids is None:
        ids_1 = np.arange(rfft_spectrum_1.shape[0])
        ids_2 = ids_1 if rfft_spectrum_2 is None else np.arange(stack_2.shape[0])
    else:
        ids_1, ids_2 = (np.asarray(x, dtype=int) for x in ids)
    return BinnedPowerspectrumSums(
        cross=cross,
        self_1=power_1[index_1],
        self_2=power_2[index_2],
        n_modes=counts,
        shell_centres=centres,
        grid_spacing=grid.grid_spacing,
        real_shape=grid.real_shape,
        pair_1=jnp.asarray(ids_1[index_1]),
        pair_2=jnp.asarray(ids_2[index_2]),
    )


def fsc(sums: BinnedPowerspectrumSums) -> Float[Array, "*pairs n_shells"]:
    """The Fourier shell (or, in 2D, ring) correlation, `Re S_12 / sqrt(S_11 S_22)`."""
    return safe_correlation(sums.cross, sums.self_1, sums.self_2)


def unit_factor(grid_spacing: float, real_shape: tuple[int, ...], order: int) -> float:
    """`dx^((n - 1) d) / N` for an n-point spectrum, with the continuous convention
    `F(k) ~ dx^d F_DFT(k)` for an unnormalized `rfftn`."""
    n_points, n_dims = float(math.prod(real_shape)), len(real_shape)
    return grid_spacing ** ((order - 1) * n_dims) / n_points


def binned_powerspectrum(sums: BinnedPowerspectrumSums) -> Float[Array, "*pairs n_shells"]:
    """The binned (cross) power spectrum: the shell's sum divided by its number of modes,
    in physical units (volume, or area in 2D, when `grid_spacing` is a length). For one
    input, the cross term is its power spectrum."""
    return safe_divide(sums.cross, sums.n_modes) * unit_factor(
        sums.grid_spacing, sums.real_shape, 2
    )
