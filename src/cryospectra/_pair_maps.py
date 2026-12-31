"""
Filtered maps and pair maps.

As in PolyBin3D's binned estimators, every shell becomes a real-space filtered map,
and statistics are built from point-by-point products of filtered maps. Here a "map" is
any real-space array on the input's grid: an image in 2D, a volume in 3D.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float, Inexact, Int


def shell_filtered_map(
    rfft_spectrum: Inexact[Array, "*rfftn_shape"],
    shell_indices: Int[Array, "*rfftn_shape"],
    shell: int | Int[Array, ""],
    real_shape: tuple[int, ...],
    mode_factor: Float[Array, "*rfftn_shape"] | None = None,
) -> Float[Array, "*real_shape"]:
    """Keep only the modes on one shell, optionally times a factor that is even in
    `k`, and return to real space: a band-passed map, PolyBin3D's `g_b(x)`.

    **Arguments:**

    - `rfft_spectrum`: an image or volume in Fourier space, the output of
      `jax.numpy.fft.rfftn`. Any array that is Hermitian in the same way works, such as a
      cross-spectrum `F1 F2*`.
    - `shell_indices`: the shell index of every mode, from `make_shell_indices`.
    - `shell`: the shell to keep.
    - `real_shape`: the real-space shape of the input.
    - `mode_factor`: an optional weight per mode, even under `k -> -k`.

    **Returns:**

    The band-passed map in real space.
    """
    filtered = jnp.where(shell_indices == shell, rfft_spectrum, 0.0)
    if mode_factor is not None:
        filtered = filtered * mode_factor
    return jnp.fft.irfftn(filtered, s=real_shape)


def pair_map(
    rfft_spectrum: Inexact[Array, "*rfftn_shape"],
    shell_indices: Int[Array, "*rfftn_shape"],
    shell_pair: tuple[int, int],
    real_shape: tuple[int, ...],
    mode_factor: Float[Array, "*rfftn_shape"] | None = None,
) -> Float[Array, "*real_shape"]:
    """The pair map `q(x) = f_k1(x) f_k2(x)`: the product of the input band-passed to
    each of two shells.

    By the convolution theorem, the Fourier coefficient of `q` at `K` is the sum of the
    pair products `F(p1) F(p2)` with `p1 + p2 = K`, divided by the number of grid points.
    `mode_factor`, if given, weights the first shell.

    **Returns:**

    The pair map in real space.
    """
    shell_1, shell_2 = shell_pair
    return shell_filtered_map(
        rfft_spectrum, shell_indices, shell_1, real_shape, mode_factor
    ) * shell_filtered_map(rfft_spectrum, shell_indices, shell_2, real_shape)
