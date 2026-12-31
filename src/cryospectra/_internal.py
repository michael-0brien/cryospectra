"""Helpers shared across cryospectra; not public API.

- Frequency grids for `rfftn` arrays. Conventions are shared with `cryojax.ndimage`, so results
  can be compared directly: arrays are ordered (z, y, x); `rfftn` halves the last axis;
  frequencies are in cycles per grid point unless a grid spacing is given; and the components of
  a frequency vector are ordered (x, y, z), that is, reversed relative to the array axes.
- `EXACT`, the precision of every matrix product.
- The types of arguments shared by several functions and estimators.
"""

import functools
from collections.abc import Callable
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int


# On a GPU, JAX's default precision lets float32 (and complex64) matrix products run in TF32, with
# a 10-bit mantissa: relative errors near 1e-3 instead of 1e-7. Every matrix product in the
# library (`jnp.matmul`, `jnp.einsum`, `jnp.tensordot`; never a bare `@` on JAX arrays) passes
# `precision=EXACT`. `tests/test_precision.py` checks the traced programs, so a new product
# without it fails on any backend.
EXACT = jax.lax.Precision.HIGHEST


Shells = int | Int[np.ndarray, "..."]
Pairs = tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]
Ids = tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]]
Weight = Callable[[Float[Array, " n"]], Float[Array, " n"]]
Normalization = Literal["configurations", "power"]  # what a polyspectrum is relative to

FrozenShells = int | tuple
"""Shell indices stored on an estimator, as an int or nested tuple: hashable, so that they can
be static fields. `np.asarray` restores the array."""


# Compiled so that an eager call runs as one fused program; inside a user's `jit` it is
# inlined, and the grid is generated in the program rather than captured as a constant.
@functools.partial(jax.jit, static_argnums=(0, 1))
def make_frequencies(
    shape: tuple[int, ...], grid_spacing: float = 1.0
) -> Float[Array, "*rfftn_shape ndim"]:
    """The frequency vector of every mode of the `rfftn` of an input of `shape`.

    **Arguments:**

    - `shape`: the real-space shape, for example `(z, y, x)`.
    - `grid_spacing`: the spacing of the grid; frequencies are in cycles per unit of
      `grid_spacing` (cycles per grid point for 1).

    **Returns:** an array of shape `(*rfftn_shape, ndim)` whose last axis holds the components
    ordered (x, y, z).
    """
    axes = [jnp.fft.fftfreq(n, d=grid_spacing) for n in shape[:-1]]
    axes.append(jnp.fft.rfftfreq(shape[-1], d=grid_spacing))
    grids = jnp.meshgrid(*axes, indexing="ij")
    return jnp.stack(grids[::-1], axis=-1)


@functools.partial(jax.jit, static_argnums=(0, 1))
def make_radial_frequencies(
    shape: tuple[int, ...], grid_spacing: float = 1.0
) -> Float[Array, "*rfftn_shape"]:
    """The length of the frequency vector of every mode of the `rfftn` of an input of
    `shape`, in the units of `make_frequencies`."""
    return jnp.linalg.norm(make_frequencies(shape, grid_spacing), axis=-1)
