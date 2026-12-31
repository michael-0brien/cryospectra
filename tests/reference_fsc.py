"""
The ordinary Fourier shell (3D) or ring (2D) correlation, binned with the same shells as
the TSC.

Adapted from `cryojax.ndimage.compute_fourier_shell_correlation` and its helper
`_compute_fourier_correlation` (cryojax, commit 5aed5f2), copyright the cryojax
developers, licensed under the GNU Affero General Public License v3.0. The shells, Hermitian
weights and binned sums are cryospectra's own (see `cryospectra/_engines/internal.py`), so the FSC
and the TSC of the same inputs use identical shells; with the default width they reproduce
cryojax's bins.
"""

import math

import jax.numpy as jnp
from jaxtyping import Array, Float, Inexact

from cryospectra._engines.internal import (
    make_mode_weights,
    make_shell_bins,
    make_shell_indices,
    sum_in_shells,
)


def compute_fsc(
    rfft_spectrum_1: Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"],
    rfft_spectrum_2: Inexact[Array, "y_dim x_dim"] | Inexact[Array, "z_dim y_dim x_dim"],
    radial_frequencies: Float[Array, "y_dim x_dim"] | Float[Array, "z_dim y_dim x_dim"],
    grid_spacing: float | Float[Array, ""] = 1.0,
    threshold: float | Float[Array, ""] = 0.5,
    *,
    real_shape: tuple[int, ...] | None = None,
    shell_width: float | None = None,
    minimum_frequency: float = 0.0,
    maximum_frequency: float = math.sqrt(2) / 2,
) -> tuple[Float[Array, " n_bins"], Float[Array, " n_bins"], Float[Array, ""]]:
    """Compute the Fourier shell correlation of two volumes, or the Fourier ring
    correlation of two images: the same function works in 2 and 3 dimensions.

    For each shell,

        FSC(k) = Re sum F1 F2* / sqrt(sum |F1|^2 sum |F2|^2),

    with sums over the shell's modes, each weighted by its Hermitian multiplicity.

    **Arguments:**

    - `rfft_spectrum_1`, `rfft_spectrum_2`: volumes or images in Fourier space, as returned
      by `jax.numpy.fft.rfftn` (zero frequency in the corner).
    - `radial_frequencies`: radial frequencies in grid units, as
      `FrequencyGrid.radial_frequencies`.
    - `grid_spacing`: converts `frequency_bins` and `frequency_threshold` to inverse units of
      the grid spacing (such as inverse angstroms); it does not affect the binning.
    - `threshold`: the correlation at which to read off a resolution: 0.5 by default, for two
      known inputs; 0.143 by convention for independent half-maps.
    - `real_shape`: the real-space shape, for the Hermitian weights. If `None`, the last
      (real-transformed) axis is assumed even.
    - `shell_width`: the width of the shells, in grid units. By default one grid step,
      `1 / M` with `M` the largest dimension of the `rfftn` grid, which matches cryojax.
    - `minimum_frequency`, `maximum_frequency`: the range of the shells, in grid units.

    **Returns:**

    - `fsc_curve`: the correlation in each shell.
    - `frequency_bins`: the upper edge of each shell, in inverse units of `grid_spacing`.
    - `frequency_threshold`: the upper edge of the first shell where the curve falls below
      `threshold`, in inverse units of `grid_spacing`.
    """
    bins = make_shell_bins(rfft_spectrum_1.shape, minimum_frequency, maximum_frequency, shell_width)
    index = make_shell_indices(radial_frequencies, bins)
    weights = make_mode_weights(rfft_spectrum_1.shape, real_shape)
    terms = jnp.stack(
        [
            (rfft_spectrum_1 * jnp.conjugate(rfft_spectrum_2)).real,
            jnp.abs(rfft_spectrum_1) ** 2,
            jnp.abs(rfft_spectrum_2) ** 2,
        ],
        axis=-1,
    )
    cross, power_1, power_2 = sum_in_shells(index, terms * weights[..., None], bins.size).T
    fsc_curve = cross / jnp.sqrt(power_1 * power_2)
    frequency_bins = jnp.asarray(bins / grid_spacing)
    return fsc_curve, frequency_bins, _threshold_frequency(fsc_curve, frequency_bins, threshold)


def _threshold_frequency(curve, frequency_bins, threshold):
    """The bin after the first drop of `curve` below `threshold` (as in cryojax)."""
    above = jnp.where(curve < threshold, 0, 1)  # 1 where at or above the threshold
    drops = jnp.diff(above)  # -1 where the curve falls below the threshold
    positions = jnp.arange(drops.size, dtype=int)
    dummy = drops.size + 100  # out of range: no drop found
    first_drop = jnp.amin(jnp.where(drops == -1, positions, dummy)) + 1
    return frequency_bins[first_drop]
