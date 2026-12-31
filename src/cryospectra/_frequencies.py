"""
Frequency grids for `rfftn` arrays.

Conventions (shared with `cryojax.ndimage`, so results can be compared directly):
arrays are ordered (z, y, x); `rfftn` halves the last axis; frequencies are in
cycles per grid point unless a grid spacing is given; and the components of a frequency
vector are ordered (x, y, z), that is, reversed relative to the array axes.
"""

import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float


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

    **Returns:**

    An array of shape `(*rfftn_shape, ndim)` whose last axis holds the components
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
