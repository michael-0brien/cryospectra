"""Helpers shared by the engines; not public API.

- Resolution shells: the default shells follow the binning of the FSC in `cryojax.ndimage`
  (cryojax is not required): bins one step 1/M wide, with M the largest dimension of the
  `rfftn` grid, so a shell index `s` refers to the same modes as the `s`-th bin of that FSC.
- Hermitian weights, binned sums, and safe ratios of sums.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from .kernels import binned_sum


FISHER_CONDITION_LIMIT = 100.0  # results whose normalized Fisher matrix is worse are nan


def make_shell_bins(
    rfftn_shape: tuple[int, ...],
    minimum_frequency: float = 0.0,
    maximum_frequency: float = math.sqrt(2) / 2,
    shell_width: float | None = None,
) -> Float[np.ndarray, " n_bins"]:
    """Radial frequency bins, in grid units.

    By default these are the FSC's bins, one grid step `1 / M` wide. A fixed
    `shell_width` keeps the shells the same when an input is padded; one-step shells
    get thinner as the box grows, and thin shells ring far in real space.

    **Arguments:**

    - `rfftn_shape`: the shape of the `rfftn` grid.
    - `minimum_frequency`: the lowest frequency, in grid units.
    - `maximum_frequency`: the highest frequency, in grid units.
    - `shell_width`: the width of each shell, in grid units; `None` uses one grid step.

    **Returns:**

    The upper edge of each bin, as a NumPy array in JAX's default precision (concrete, never
    traced, as shapes depend on it). Bin `s` holds the modes with `bins[s - 1] < |k| <= bins[s]`:
    a shell one width wide, centred on `minimum_frequency + (s + 1) * width`.
    """
    step = 1.0 / max(rfftn_shape) if shell_width is None else shell_width
    n_bins = 1 + int((maximum_frequency - minimum_frequency) / step)
    edges = minimum_frequency + step * (np.arange(n_bins) + 1.5)
    return edges.astype(jax.dtypes.canonicalize_dtype(np.float64))


# Grid builders are compiled so that, called eagerly, each runs as one fused program; under a
# user's `jit` the inner `jit` is inlined.
@jax.jit
def make_shell_indices(
    radial_frequencies: Float[Array | np.ndarray, "*rfftn_shape"],
    shell_bins: Float[Array | np.ndarray, " n_bins"],
) -> Int[Array, "*rfftn_shape"]:
    """The shell index of every mode of an `rfftn` grid.

    Modes beyond the last bin, and the zero mode (the mean, which belongs to no
    shell, as in the FSC), get index `n_bins`, which every sum and filter ignores.
    """
    # digitize(right=True) is searchsorted(side='left'); with a few dozen edges, the unrolled
    # binary search is a handful of fused comparisons, with no sequential loop
    index = jnp.searchsorted(
        jnp.asarray(shell_bins), radial_frequencies, side="left", method="scan_unrolled"
    )
    return index.at[(0,) * index.ndim].set(shell_bins.size)


@functools.partial(jax.jit, static_argnums=(0, 1))
def make_mode_weights(
    rfftn_shape: tuple[int, ...], real_shape: tuple[int, ...] | None
) -> Float[Array, "*rfftn_shape"]:
    """The Hermitian multiplicity of each `rfftn` mode, zero for the zero mode.

    Weighting by these turns a sum over the `rfftn` half-grid into a sum over the
    full grid, for any quantity that is even under `k -> -k`.
    """
    last = rfftn_shape[-1]
    real_last = 2 * (last - 1) if real_shape is None else real_shape[-1]
    column = jnp.full(last, 2.0).at[0].set(1.0)
    if real_last % 2 == 0:
        column = column.at[-1].set(1.0)  # the Nyquist plane holds its own conjugates
    return jnp.broadcast_to(column, rfftn_shape).at[(0,) * len(rfftn_shape)].set(0.0)


def sum_in_shells(
    shell_indices: Int[Array, "*rfftn_shape"],
    terms: Float[Array, "*rfftn_shape n_terms"],
    n_bins: int,
) -> Float[Array, "n_bins n_terms"]:
    """Sum several per-mode quantities in every shell, in one binned sum. Indices equal to
    `n_bins` (out of range, or the zero mode) are dropped."""
    return binned_sum(shell_indices.ravel(), terms.reshape(-1, terms.shape[-1]), n_bins)


def unit_directions(
    frequencies: Float[Array | np.ndarray, "*rfftn_shape ndim"],
) -> Float[Array, "*rfftn_shape ndim"]:
    """The unit vector of every mode, ordered as `frequencies`'s last axis. The
    zero mode, which has no direction, maps to zero."""
    norm = jnp.linalg.norm(frequencies, axis=-1, keepdims=True)
    return jnp.where(norm > 0, frequencies / jnp.where(norm > 0, norm, 1.0), 0.0)


def concrete_labels(groups) -> np.ndarray:
    """Group labels as a flat NumPy array, read on the host: the labels set the number of groups,
    a shape, so like shells they must be concrete (NumPy, a tuple, or an array from outside the
    transformed function), under `jax.jit` and `equinox.filter_jit` alike."""
    return np.ravel(np.asarray(groups))


def safe_divide(numerator, denominator, valid=None):
    """`numerator / denominator` where `valid` and the denominator is nonzero, `nan` elsewhere,
    with gradients that stay finite. The denominator is replaced before dividing (the
    "double where"), so an entry that is masked out contributes no `0 * inf` to a gradient."""
    ok = denominator != 0 if valid is None else valid & (denominator != 0)
    return jnp.where(ok, numerator / jnp.where(ok, denominator, 1), jnp.nan)


def safe_correlation(cross, self_1, self_2, valid=None):
    """`cross / sqrt(self_1 self_2)` where the product is positive (and `valid`), `nan`
    elsewhere, with finite gradients (the square root, too, only sees positive values)."""
    product = self_1 * self_2
    ok = product > 0 if valid is None else valid & (product > 0)
    return jnp.where(ok, cross / jnp.sqrt(jnp.where(ok, product, 1)), jnp.nan)


def concrete_indices(values, what: str) -> np.ndarray:
    """`values` as a concrete integer array. Shells and pairs decide the structure of the
    computation (which transforms run, the shapes of the results), so they cannot be traced."""
    try:
        return np.asarray(values, dtype=int)
    except (
        jax.errors.TracerArrayConversionError,
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerIntegerConversionError,
    ):
        raise TypeError(
            f"{what} decide the structure of the computation, so they must be concrete, not "
            "traced. Pass Python ints or tuples (static under `equinox.filter_jit`), or NumPy "
            "arrays from outside the transformed function: closed over, or with "
            "`jax.jit(..., static_argnames=...)` and hashable values such as tuples."
        ) from None
