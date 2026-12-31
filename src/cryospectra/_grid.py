"""The sampling grid shared by every estimator: shape, spacing and Fourier shells."""

import functools
import math

import equinox as eqx
import jax
import numpy as np
from jaxtyping import Array, Float, Int

from ._engines.shells import make_shell_bins, make_shell_indices
from ._frequencies import make_frequencies, make_radial_frequencies


@functools.lru_cache(maxsize=64)
def _shell_bins(real_shape, shell_width, minimum_frequency, maximum_frequency, x64):
    """The upper edge of each shell: small, so computed eagerly and kept in NumPy."""
    del x64  # only part of the cache key: the bins' dtype follows JAX's x64 setting
    rfftn_shape = (*real_shape[:-1], real_shape[-1] // 2 + 1)
    with jax.ensure_compile_time_eval():
        return np.asarray(
            make_shell_bins(rfftn_shape, minimum_frequency, maximum_frequency, shell_width)
        )


class FrequencyGrid(eqx.Module, strict=True):
    """The Fourier-space grid of the inputs, and the shells that bin it.

    The inputs are rfft spectra, `jax.numpy.fft.rfftn` of images or volumes. A shell is the
    set of frequencies whose length falls in one bin; every statistic in cryospectra is
    binned in these shells. Frequencies are in grid units (cycles per grid point);
    `grid_spacing` sets the physical units of results, such as `shell_centres` and the
    polyspectra.

    A grid holds only static parameters, so it can be passed through `jax.jit`,
    `equinox.filter_jit` and `jax.vmap` freely; its arrays (`frequencies`,
    `radial_frequencies`, `shell_indices`) are computed when used.

    **Arguments:**

    - `real_shape`: the real-space shape of the inputs, `(y, x)` for images or
      `(z, y, x)` for volumes.
    - `grid_spacing`: the spacing of the grid, for example in angstroms.
    - `shell_width`: the width of each shell, in grid units; `None` uses one grid step,
      `1 / n` for the largest dimension `n` of the rfft grid, as in the usual Fourier shell
      correlation.
    - `minimum_frequency`, `maximum_frequency`: the range of the shells, in grid units.
    """

    real_shape: tuple[int, ...] = eqx.field(static=True)
    grid_spacing: float = eqx.field(static=True)
    shell_width: float | None = eqx.field(static=True)
    minimum_frequency: float = eqx.field(static=True)
    maximum_frequency: float = eqx.field(static=True)

    def __init__(
        self,
        real_shape: tuple[int, ...],
        grid_spacing: float = 1.0,
        *,
        shell_width: float | None = None,
        minimum_frequency: float = 0.0,
        maximum_frequency: float = math.sqrt(2) / 2,
    ):
        if len(real_shape) not in (2, 3):
            raise ValueError("`real_shape` must be 2D (an image) or 3D (a volume).")
        self.real_shape = tuple(int(n) for n in real_shape)
        self.grid_spacing = float(grid_spacing)
        self.shell_width = shell_width
        self.minimum_frequency = minimum_frequency
        self.maximum_frequency = maximum_frequency

    # The arrays are computed with JAX on demand rather than stored, so inside `jit` they are
    # generated in the program instead of being captured as large constants.
    @property
    def radial_frequencies(self) -> Float[Array, "*rfftn_shape"]:
        """The length of every frequency of the rfft grid, in grid units."""
        return make_radial_frequencies(self.real_shape)

    @property
    def frequencies(self) -> Float[Array, "*rfftn_shape ndim"]:
        """Every frequency of the rfft grid, in grid units, with components ordered (x, y) or
        (x, y, z): the reverse of the array axes."""
        return make_frequencies(self.real_shape)

    @property
    def shell_bins(self) -> Float[np.ndarray, " n_shells"]:
        """The upper edge of each shell, in grid units."""
        return _shell_bins(
            self.real_shape,
            self.shell_width,
            self.minimum_frequency,
            self.maximum_frequency,
            bool(jax.config.read("jax_enable_x64")),
        )

    @property
    def shell_indices(self) -> Int[Array, "*rfftn_shape"]:
        """The shell of every frequency of the rfft grid: `n_shells` for the zero frequency and
        for frequencies outside every shell."""
        return make_shell_indices(self.radial_frequencies, self.shell_bins)

    @property
    def rfftn_shape(self) -> tuple[int, ...]:
        """The shape of the inputs' `rfftn`."""
        return (*self.real_shape[:-1], self.real_shape[-1] // 2 + 1)

    @property
    def n_shells(self) -> int:
        """The number of shells."""
        return int(self.shell_bins.size)

    def shell_centres(self) -> Float[Array, " n_shells"]:
        """The centre of each shell, in inverse units of `grid_spacing`."""
        width = self.shell_bins[1] - self.shell_bins[0]
        return (self.shell_bins - 0.5 * width) / self.grid_spacing

    def _shell_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper edge of each shell, in grid units (cycles per grid point)."""
        upper = np.asarray(self.shell_bins)
        width = float(upper[1] - upper[0]) if upper.size > 1 else float(upper[0])
        return upper - width, upper

    def valid_shell_pairs(
        self, first_shell: int = 0, *, include_equal: bool = False
    ) -> tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]:
        """Every pair of shells `(k1, k2)`, `k1 < k2`, whose upper edges add up to at most the
        Nyquist frequency (0.5 cycles per grid point): the pairs of shells a box allows, so
        that the sum of a frequency from each shell is never aliased.

        **Arguments:**

        - `first_shell`: the lowest shell to use.
        - `include_equal`: also pair each shell with itself (`k1 <= k2` rather than
          `k1 < k2`).

        **Returns:** two arrays, `shell_1` and `shell_2`.
        """
        from ._engines.trispectrum import make_valid_shell_pairs

        return make_valid_shell_pairs(
            self.rfftn_shape,
            first_shell,
            shell_width=self.shell_width,
            minimum_frequency=self.minimum_frequency,
            maximum_frequency=self.maximum_frequency,
            include_equal=include_equal,
        )

    def valid_shell_quadruplets(
        self, first_shell: int = 0
    ) -> tuple[
        Int[np.ndarray, " n"], Int[np.ndarray, " n"], Int[np.ndarray, " n"], Int[np.ndarray, " n"]
    ]:
        """Every distinct trispectrum configuration of shells, as in PolySpec.

        A trispectrum configuration is a quadrilateral of frequencies `p1 + p2 = p3 + p4 = K`
        with `p1` to `p4` on shells `k1` to `k4`: map 1's pair `(k1, k2)` and map 2's pair
        `(k3, k4)`, joined by the diagonal `K`. Each configuration appears once: `k1 <= k2`,
        `k3 <= k4` and `(k1, k2) <= (k3, k4)` in order. Both pairs are among
        `valid_shell_pairs`, and the two can reach a common |K|. Pass the four arrays as
        `shell_1` to `shell_4`.

        **Arguments:**

        - `first_shell`: the lowest shell to use.

        **Returns:** four arrays, `shell_1` to `shell_4`.
        """
        lower, upper = self._shell_edges()
        k1, k2 = self.valid_shell_pairs(first_shell, include_equal=True)
        reach_low = np.maximum(lower[k2] - upper[k1], 0.0)
        reach_high = upper[k1] + upper[k2]
        quads = [
            (k1[i], k2[i], k1[j], k2[j])
            for i in range(k1.size)
            for j in range(i, k1.size)
            if max(reach_low[i], reach_low[j]) <= min(reach_high[i], reach_high[j])
        ]
        out = np.array(quads, dtype=int).reshape(-1, 4).T
        return out[0], out[1], out[2], out[3]

    def valid_shell_triplets(
        self, first_shell: int = 0, *, all_orderings: bool = False
    ) -> tuple[Int[np.ndarray, " n"], Int[np.ndarray, " n"], Int[np.ndarray, " n"]]:
        """Every bispectrum configuration of shells, as in PolyBin3D: triangles of frequencies
        `p1 + p2 = K` with `p1`, `p2` and `K` on shells `k1`, `k2` and `k3`, and `(k1, k2)`
        among `valid_shell_pairs`.

        **Arguments:**

        - `first_shell`: the lowest shell to use.
        - `all_orderings`: by default each triangle appears once, `k1 <= k2 <= k3`, which
          is all a single map's bispectrum needs. A cross-bispectrum puts different maps on
          different legs, so which shell is `k3` matters: `True` lists every `k3` for each
          pair `k1 <= k2`.

        **Returns:** three arrays, `shell_1` to `shell_3`.
        """
        lower, upper = self._shell_edges()
        k1, k2 = self.valid_shell_pairs(first_shell, include_equal=True)
        triplets = []
        for a, b in zip(k1, k2, strict=True):
            start = b if not all_orderings else first_shell
            for c in range(start, upper.size):
                if lower[c] <= upper[a] + upper[b] and upper[c] >= lower[b] - upper[a]:
                    triplets.append((a, b, c))
        out = np.array(triplets, dtype=int).reshape(-1, 3).T
        return out[0], out[1], out[2]
