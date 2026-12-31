"""
The binned four-point sums: the trispectrum and the trispectral shell correlation (TSC).

For a configuration of shells, map 1's pair (k1, k2) and map 2's pair (k3, k4), the sums
compare the two maps' pair products `F(p1) F(p2)` and `F(p3) F(p4)` that land on the same
wavevector, `p1 + p2 = p3 + p4 = K`, over every `K` in each |K| bin. On the diagonal
(k3, k4) = (k1, k2), the TSC is the ordinary FSC between the maps' pair maps. Terms whose
legs pair up (`p3 = p1`, `p4 = p2`, or swapped) are products of FSC terms: the
disconnected part, which the connected TSC removes exactly. A parity-odd sum, weighted by
the triple product of the legs' directions, is computed on request.

The computation follows the binned estimators of PolyBin3D (Philcox & Flöss): filtered
maps, real-space products, FFT-binned sums, and normalizations from the same machinery
applied to unit fields. The configurations of the trispectrum, its disconnected part and its
split into parity-even and parity-odd parts follow PolySpec (Philcox).
Conventions follow `cryojax.ndimage.compute_fourier_shell_correlation`: `rfftn` inputs,
frequencies in grid units, and shell `s` is the `s`-th FSC bin unless `shell_width` is set.
"""

import collections
import functools
import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, Int

from .._internal import EXACT, make_radial_frequencies
from .internal import (
    concrete_indices,
    concrete_labels,
    make_mode_weights,
    make_shell_bins,
    make_shell_indices,
    sum_in_shells,
    unit_directions,
)
from .sums import AbstractTrispectrumSums, check_sum_shapes


def _is_none(x) -> bool:
    return x is None


class BinnedTrispectrumSums(AbstractTrispectrumSums, strict=True):
    """The binned four-point sums of two inputs, returned by a `BinnedTrispectrum` estimator.

    With `S_ij` the sum, over quadrilaterals, of `F_i(p1) F_i(p2) F_j*(p3) F_j*(p4)` (the
    products of input i's and input j's pair maps), and `D_ij` its disconnected part, from
    quadrilaterals whose legs simply pair up:

    - `cross`, `self_1`, `self_2`: `Re S_12`, `S_11` and `S_22`.
    - `disconnected_cross`, `disconnected_1`, `disconnected_2`: `D_12`, `D_11` and `D_22`.
    - `n_quadrilaterals`, `n_disconnected`: the number of quadrilaterals, and of disconnected
      ones, per |K| bin; zero where a bin cannot be reached.
    - `wavevector_bins`: the upper edge of each |K| bin, in inverse units of `grid_spacing`.
    - `shell_1`, `shell_2`: the centre frequency of map 1's two shells, in inverse units of
      `grid_spacing`; `shell_3`, `shell_4`: map 2's, for general configurations, otherwise
      `None`.
    - `pair_1`, `pair_2`: for results over many pairs of inputs, the two inputs'
      identifiers; `None` for one pair.
    - `grid_spacing`, `real_shape`: the grid, for the physical units of `estimate_polyspectrum`.
    - `odd_cross`: with `parity="both"`, the parity-odd cross sum: the sum over
      quadrilaterals of `F_1(p1) F_1(p2) F_2*(p3) F_2*(p4)` weighted by the triple product
      `p1 . (p2 x p3)` of unit directions (in 2D, `p1 x p2`), its imaginary part in 3D and
      its real part in 2D. It changes sign when either input is replaced by its mirror
      image, and has no disconnected part. `None` otherwise.

    The sums have axes `(*pair_axes, *shell_pair_axes, wavevector_axis)`; the properties of
    these names give their positions.

    Read the sums with `correlate_shells` (the TSC) and `estimate_polyspectrum` (the binned
    trispectrum). Sums can first be added over groups of shell pairs or |K| bins
    (`sum_shell_pairs`, `sum_wavevector_bins`); ratios are only taken afterwards.
    """

    cross: Float[Array, "*axes"]
    self_1: Float[Array, "*axes"]
    self_2: Float[Array, "*axes"]
    disconnected_cross: Float[Array, "*axes"]
    disconnected_1: Float[Array, "*axes"]
    disconnected_2: Float[Array, "*axes"]
    n_quadrilaterals: Float[Array, "*axes"]
    n_disconnected: Float[Array, "*axes"]
    wavevector_bins: Float[Array, " n_bins"]
    shell_1: Float[Array, "*shell_axes"]
    shell_2: Float[Array, "*shell_axes"]
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None
    shell_3: Float[Array, "*shell_axes"] | None = None
    shell_4: Float[Array, "*shell_axes"] | None = None
    grid_spacing: float | None = eqx.field(default=None, static=True)
    real_shape: tuple[int, ...] | None = eqx.field(default=None, static=True)
    odd_cross: Float[Array, "*axes"] | None = None

    def __check_init__(self):
        check_sum_shapes(self)
        if self.n_quadrilaterals.shape != self.cross.shape:
            raise ValueError("`n_quadrilaterals` must have the shape of the sums.")
        if self.odd_cross is not None and self.odd_cross.shape != self.cross.shape:
            raise ValueError("`odd_cross` must have the shape of the sums.")
        if self.shell_1.shape != self.shell_2.shape:
            raise ValueError("`shell_1` and `shell_2` must share one shape.")
        if (self.pair_1 is None) != (self.pair_2 is None):
            raise ValueError("`pair_1` and `pair_2` must both be given or both be `None`.")
        expected = (*self._pair_shape, *self.shell_1.shape)
        if self.cross.shape[: len(expected)] != expected or self.cross.ndim - len(expected) not in (
            0,
            1,
        ):
            raise ValueError(
                f"The sums have shape {self.cross.shape}, but the pairs of inputs and shells "
                f"give {expected}, followed by at most one |K| axis."
            )

    @property
    def _pair_shape(self) -> tuple[int, ...]:
        return () if self.pair_1 is None else (self.pair_1.shape[0],)

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return tuple(range(len(self._pair_shape)))

    @property
    def shell_pair_axes(self) -> tuple[int, ...]:
        """The axes over pairs of shells; `()` once they are summed away."""
        start = len(self._pair_shape)
        return tuple(range(start, start + self.shell_1.ndim))

    @property
    def wavevector_axis(self) -> int | None:
        """The |K| axis, always last; `None` once it is summed away."""
        has_axis = self.cross.ndim == len(self._pair_shape) + self.shell_1.ndim + 1
        return self.cross.ndim - 1 if has_axis else None

    # Positions in `_sums()` of the cross-type sums (cross, disconnected cross and the
    # counts), which exist only where both pairs reach. Each map's self sums cover all
    # that its own pair reaches, so a pooled TSC correlates the two pair maps as wholes.
    _CROSS_TYPE = (0, 3, 6, 7, 8)

    def _masked(self, sums, reachable):
        return [
            None if x is None else (jnp.where(reachable, x, 0.0) if k in self._CROSS_TYPE else x)
            for k, x in enumerate(sums)
        ]

    def _reachable(self):
        """Where configurations exist: bins with quadrilaterals."""
        return self.n_quadrilaterals > 0

    def _sums(self) -> tuple[Array | None, ...]:
        return (
            self.cross,
            self.self_1,
            self.self_2,
            self.disconnected_cross,
            self.disconnected_1,
            self.disconnected_2,
            self.n_quadrilaterals,
            self.n_disconnected,
            self.odd_cross,
        )

    def _rebuild(
        self,
        sums,
        *,
        wavevector_bins=None,
        shell_1=None,
        shell_2=None,
        shell_3=None,
        shell_4=None,
    ) -> "BinnedTrispectrumSums":
        return BinnedTrispectrumSums(
            *sums[:6],
            n_quadrilaterals=sums[6],
            n_disconnected=sums[7],
            wavevector_bins=self.wavevector_bins if wavevector_bins is None else wavevector_bins,
            shell_1=self.shell_1 if shell_1 is None else shell_1,
            shell_2=self.shell_2 if shell_2 is None else shell_2,
            pair_1=self.pair_1,
            pair_2=self.pair_2,
            shell_3=self.shell_3 if shell_3 is None else shell_3,
            shell_4=self.shell_4 if shell_4 is None else shell_4,
            grid_spacing=self.grid_spacing,
            real_shape=self.real_shape,
            odd_cross=sums[8] if len(sums) > 8 else None,
        )

    def sum_wavevector_bins(
        self, groups: Int[Array | np.ndarray, " n_bins"] | None = None
    ) -> "BinnedTrispectrumSums":
        """Add the sums over groups of |K| bins.

        Sums are added before any ratio is taken, so each bin counts in proportion to
        its signal; over every bin this gives the (0, 0, 0) multipole of the isotropic basis.

        **Arguments:**

        - `groups`: one integer label per |K| bin, `0` to `G - 1`; bins with a negative
          label are left out. `None` adds every bin.

        **Returns:** a `BinnedTrispectrumSums` whose |K| axis has one entry per group, with
        `wavevector_bins` the largest upper edge in each group; or, for `groups=None`,
        no |K| axis.
        """
        # with |K| bins, the counts and bins are always set (checked on construction)
        assert self.n_quadrilaterals is not None and self.wavevector_bins is not None
        axis = self.wavevector_axis
        if axis is None:
            raise ValueError("The |K| bins have already been summed.")
        reachable = self.n_quadrilaterals > 0
        sums = [x for x in self._masked(self._sums(), reachable) if x is not None]
        if groups is None:
            return self._rebuild([jnp.sum(x, axis=-1) for x in sums])
        onehot = _onehot(groups)
        edges = jnp.max(jnp.where(onehot.T, self.wavevector_bins[None], -jnp.inf), axis=1)
        return self._rebuild(
            [jnp.matmul(x, onehot, precision=EXACT) for x in sums], wavevector_bins=edges
        )

    def sum_shell_pairs(
        self, groups: Int[Array | np.ndarray, "*shell_axes"] | None = None
    ) -> "BinnedTrispectrumSums":
        """Add the sums over groups of pairs of shells.

        Sums are added before any ratio is taken, so each pair of shells counts in
        proportion to its signal.

        **Arguments:**

        - `groups`: one integer label per pair of shells (the shape of `shell_1`), `0` to
          `G - 1`; pairs with a negative label are left out. `None` adds every pair.

        **Returns:** a `BinnedTrispectrumSums` whose shell axes are replaced by one axis with an
        entry per group, `shell_1` and `shell_2` holding each group's mean shell frequencies; or,
        for `groups=None`, no shell axes.
        """
        n_volume, n_shell = len(self._pair_shape), self.shell_1.ndim
        tail = self.cross.shape[n_volume + n_shell :]
        reachable = self._reachable()
        flat = [
            None if x is None else x.reshape(*self._pair_shape, -1, *tail)
            for x in self._masked(self._sums(), reachable)
        ]
        if groups is None:
            sums = [None if x is None else jnp.sum(x, axis=n_volume) for x in flat]
            means = {
                name: jnp.mean(value)
                for name, value in (("shell_3", self.shell_3), ("shell_4", self.shell_4))
                if value is not None
            }
            return self._rebuild(
                sums, shell_1=jnp.mean(self.shell_1), shell_2=jnp.mean(self.shell_2), **means
            )
        onehot = _onehot(groups)
        sums = [
            None
            if x is None
            else jnp.moveaxis(
                jnp.tensordot(x, onehot, axes=([n_volume], [0]), precision=EXACT), -1, n_volume
            )
            for x in flat
        ]
        counts = jnp.maximum(onehot.sum(0), 1)
        mean_1 = jnp.matmul(jnp.ravel(self.shell_1), onehot, precision=EXACT) / counts
        mean_2 = jnp.matmul(jnp.ravel(self.shell_2), onehot, precision=EXACT) / counts
        means = {
            name: jnp.matmul(jnp.ravel(value), onehot, precision=EXACT) / counts
            for name, value in (("shell_3", self.shell_3), ("shell_4", self.shell_4))
            if value is not None
        }
        return self._rebuild(sums, shell_1=mean_1, shell_2=mean_2, **means)

    def diagonal(self) -> "BinnedTrispectrumSums":
        """The configurations on the diagonal: map 2's shells equal to map 1's, the TSC's
        default.

        From sums over many configurations, such as every one in
        `FrequencyGrid.valid_shell_quadruplets`, keeps those with `(k3, k4) = (k1, k2)` (or
        swapped), along one configuration axis, with any pair axis kept. Sums computed on
        the diagonal are returned as they are. Uses concrete shells, so call it outside
        `jax.jit`.

        **Returns:** a `BinnedTrispectrumSums` with only the diagonal configurations.
        """
        if self.shell_3 is None or self.shell_4 is None:
            return self
        from .multipoles import on_diagonal

        index = jnp.asarray(on_diagonal(self.shell_1, self.shell_2, self.shell_3, self.shell_4))
        n_pairs, n_shells = len(self._pair_shape), self.shell_1.ndim

        def pick(x):
            flat = x.reshape(*x.shape[:n_pairs], -1, *x.shape[n_pairs + n_shells :])
            return jnp.take(flat, index, axis=n_pairs)

        sums = [pick(x) for x in self._sums() if x is not None]
        return BinnedTrispectrumSums(
            *sums[:6],
            n_quadrilaterals=sums[6],
            n_disconnected=sums[7],
            wavevector_bins=self.wavevector_bins,
            shell_1=jnp.ravel(self.shell_1)[index],
            shell_2=jnp.ravel(self.shell_2)[index],
            pair_1=self.pair_1,
            pair_2=self.pair_2,
            grid_spacing=self.grid_spacing,
            real_shape=self.real_shape,
            odd_cross=sums[8] if len(sums) > 8 else None,
        )


# Grid builders are compiled: called eagerly, each runs as one fused program; inside a
# user's `jit` the inner `jit` is inlined, so the arrays are still generated in the program.
@functools.partial(jax.jit, static_argnums=0)
def half_frequency_gather(real_shape):
    """For each wavevector K of the rfftn grid, the flat rfftn index of K / 2 and whether
    K / 2 is a grid point (every component of K even). K / 2 stays in the stored half."""
    rfftn_shape = (*real_shape[:-1], real_shape[-1] // 2 + 1)
    # with JAX, from index ranges: generated in the program, never a captured constant
    signed = [jnp.rint(jnp.fft.fftfreq(n) * n).astype(jnp.int32) for n in real_shape[:-1]]
    signed.append(jnp.arange(rfftn_shape[-1], dtype=jnp.int32))
    grids = jnp.meshgrid(*signed, indexing="ij")
    even = jnp.all(jnp.stack([g % 2 == 0 for g in grids]), axis=0)
    halves = [jnp.where(even, g // 2, 0) for g in grids]
    index = [h % n for h, n in zip(halves[:-1], real_shape[:-1], strict=True)] + [halves[-1]]
    flat = index[0]
    for i, n in zip(index[1:], rfftn_shape[1:], strict=True):
        flat = flat * n + i
    return flat, even


def equal_shell_overlap(field, shell, shell_index, half_index, half_even, n_dims):
    """field(K / 2)^2 where K / 2 lies on `shell`, else 0, with any leading axes of
    `field`; and the indicator itself. These are the terms that both disconnected
    pairings of an equal-shell quadrilateral share (p1 = p2 = p3 = p4 = K / 2)."""
    lead = field.shape[: field.ndim - n_dims]
    values = field.reshape(*lead, -1)[..., half_index]
    on = half_even & (shell_index.reshape(-1)[half_index] == shell)
    return jnp.where(on, values**2, 0.0), on.astype(jnp.real(values).dtype)


@eqx.filter_jit
def _compute_odd_cross(
    rfft_spectrum_1,
    rfft_spectrum_2,
    directions,
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    shell_batch_size=None,
):
    """The parity-odd cross sum for every configuration, per |K| bin: (n_configs, n_bins).

    3D: the sum over quadrilaterals of F1(p1) F1(p2) F2*(p3) F2*(p4) p1 . (p2 x p3) (unit
    directions, right-handed x, y, z) is i times a real number, returned. It is
    sum_K V(K) . W*(K), with V the pair map of p1 x p2 from input 1's shells (a, b) and W
    the pair map of p3 F2(p3) F2(p4) from input 2's (c, d). Multiplying by a direction
    breaks the Hermitian symmetry an inverse rfft needs, so the maps carry i p (Hermitian)
    and the factors of i are undone at the end. 2D: the weight p1 x p2, whose sum is real.
    """
    real = jnp.real(rfft_spectrum_1).dtype  # constants follow the data's precision
    weights, directions = weights.astype(real), directions.astype(real)
    n_dims = len(real_shape)
    axes = tuple(range(-n_dims, 0))
    lifted = [1j * directions[..., a] for a in range(n_dims)]
    fields = jnp.stack(
        [
            rfft_spectrum_2,
            *(w * rfft_spectrum_1 for w in lifted),
            *(w * rfft_spectrum_2 for w in lifted),
        ]
    )

    def filter_shell(shell):
        return jnp.fft.irfftn(
            jnp.where((shell_index == shell)[None], fields, 0.0), s=real_shape, axes=axes
        )

    @jax.checkpoint  # each configuration builds its shells' maps: memory stays flat
    def one(pos):
        a, b, c, d = pos[0], pos[1], pos[2], pos[3]
        map_a, map_b = filter_shell(shells[a]), filter_shell(shells[b])
        map_c, map_d = filter_shell(shells[c]), filter_shell(shells[d])
        g1a, g1b = map_a[1 : 1 + n_dims], map_b[1 : 1 + n_dims]
        if n_dims == 3:
            v = jnp.stack(
                [
                    g1a[1] * g1b[2] - g1a[2] * g1b[1],
                    g1a[2] * g1b[0] - g1a[0] * g1b[2],
                    g1a[0] * g1b[1] - g1a[1] * g1b[0],
                ]
            )
            w = map_c[1 + n_dims : 1 + 2 * n_dims] * map_d[0][None]
        else:
            v = (g1a[0] * g1b[1] - g1a[1] * g1b[0])[None]
            w = (map_c[0] * map_d[0])[None]
        per_mode = jnp.sum(
            (jnp.fft.rfftn(v, axes=axes) * jnp.conjugate(jnp.fft.rfftn(w, axes=axes))).real, axis=0
        )
        # i p on every directed leg: V carries i^2, W carries i in 3D: S = -i R, Im S = -R;
        # in 2D, W carries none: S = -R, real.
        return -sum_in_shells(shell_index, (per_mode * weights)[..., None], n_bins)[..., 0]

    return jax.lax.map(one, positions, batch_size=shell_batch_size)


@eqx.filter_jit
def _compute_disconnected_cross_pairs(
    arrays_1,
    arrays_2,
    index_1,
    index_2,
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    shell_batch_size,
    input_batch_size,
    half_index,
    half_even,
):
    """The disconnected cross term for many pairs of inputs:
    (n_pairs, n_configs, n_bins).

    Per pair, the spectrum F_1 F_2* is band-passed once per distinct shell; each
    configuration then needs one forward FFT. Pairs are batched (`input_batch_size`), so the
    FFTs run across a chunk of pairs at once; configurations run in sequence, which keeps
    memory to one chunk's band-passed maps.
    """
    weights = weights.astype(jnp.real(arrays_1).dtype)  # constants follow the data
    n_points = float(math.prod(real_shape))
    n_dims = len(real_shape)
    axes = tuple(range(-n_dims, 0))
    arrays_2 = arrays_1 if arrays_2 is None else arrays_2
    four = positions.shape[1] == 4

    def one_pair(ij):
        spectrum = arrays_1[ij[0]] * jnp.conjugate(arrays_2[ij[1]])

        def band(shell):
            on_shell = shell_index == shell
            return jnp.fft.irfftn(jnp.where(on_shell, spectrum, 0.0), s=real_shape, axes=axes)

        @jax.checkpoint  # each configuration builds its two bands: memory stays flat
        def one_config(pos):
            a, b = shells[pos[0]], shells[pos[1]]
            sum_once = jnp.fft.rfftn(band(a) * band(b), axes=axes).real / n_points
            # equal shells pair up two ways; p1 = p2 terms are counted once
            disconnected_parts = jax.lax.cond(
                a == b,
                lambda: (
                    2 * sum_once
                    - equal_shell_overlap(spectrum, a, shell_index, half_index, half_even, n_dims)[
                        0
                    ].real
                    / n_points**2
                ),
                lambda: sum_once,
            )
            if four:
                c, d = shells[pos[2]], shells[pos[3]]
                matched = ((c == a) & (d == b)) | ((c == b) & (d == a))
                disconnected_parts = disconnected_parts * matched.astype(disconnected_parts.dtype)
            return sum_in_shells(shell_index, (disconnected_parts * weights)[..., None], n_bins)[
                ..., 0
            ]

        return jax.lax.map(one_config, positions, batch_size=shell_batch_size)

    return jax.lax.map(one_pair, (index_1, index_2), batch_size=input_batch_size)


@eqx.filter_jit
def _compute_odd_cross_pairs(
    arrays_1,
    arrays_2,
    index_1,
    index_2,
    directions,
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    shell_batch_size,
    input_batch_size,
):
    """The parity-odd cross sum for many pairs of inputs: (n_pairs, n_configs, n_bins).

    As `_compute_odd_cross`, split into work per input and per pair: per configuration,
    V = FFT[g_a x g_b] for every input of the first stack and W = FFT[g_c f_d] for every
    input of the second, each one batched FFT; per listed pair, only the sum over each |K|
    bin of V_i . W_j*, with no transform. `arrays_2` is `None` when both indices point into
    `arrays_1`.
    """
    real = jnp.real(arrays_1).dtype  # constants follow the data's precision
    weights, directions = weights.astype(real), directions.astype(real)
    n_dims = len(real_shape)
    axes = tuple(range(-n_dims, 0))
    arrays_2 = arrays_1 if arrays_2 is None else arrays_2
    lifted = jnp.moveaxis(1j * directions, -1, 0).astype(arrays_1.dtype)  # (d, *rfft)

    def band(arrays, shell):  # (n, *rfft) -> (n, *real)
        return jnp.fft.irfftn(jnp.where(shell_index == shell, arrays, 0.0), s=real_shape, axes=axes)

    def directed(arrays, shell):  # (n, d, *real): band maps of i p_a F, a = x, y(, z)
        weighted = jnp.where(shell_index == shell, arrays[:, None] * lifted[None], 0.0)
        return jnp.fft.irfftn(weighted, s=real_shape, axes=axes)

    @jax.checkpoint  # gradients recompute each configuration: memory stays flat
    def one_config(pos):
        a, b, c, d = shells[pos[0]], shells[pos[1]], shells[pos[2]], shells[pos[3]]
        ga, gb = directed(arrays_1, a), directed(arrays_1, b)
        if n_dims == 3:
            v = jnp.stack(
                [
                    ga[:, 1] * gb[:, 2] - ga[:, 2] * gb[:, 1],
                    ga[:, 2] * gb[:, 0] - ga[:, 0] * gb[:, 2],
                    ga[:, 0] * gb[:, 1] - ga[:, 1] * gb[:, 0],
                ],
                axis=1,
            )
            w = directed(arrays_2, c) * band(arrays_2, d)[:, None]
        else:
            v = (ga[:, 0] * gb[:, 1] - ga[:, 1] * gb[:, 0])[:, None]
            w = (band(arrays_2, c) * band(arrays_2, d))[:, None]
        big_v, big_w = jnp.fft.rfftn(v, axes=axes), jnp.fft.rfftn(w, axes=axes)

        def one_pair(ij):
            per_mode = jnp.sum((big_v[ij[0]] * jnp.conjugate(big_w[ij[1]])).real, axis=0)
            # factors of i undone as in `_compute_odd_cross`
            return -sum_in_shells(shell_index, (per_mode * weights)[..., None], n_bins)[..., 0]

        return jax.lax.map(one_pair, (index_1, index_2), batch_size=input_batch_size)

    return jnp.swapaxes(jax.lax.map(one_config, positions, batch_size=shell_batch_size), 0, 1)


def _onehot(groups: Int[Array | np.ndarray, "..."]) -> Float[Array, "n n_groups"]:
    """One column per group label 0 .. G - 1; rows with negative labels are all zero. The labels
    set the output's shape, so they must be concrete (see `concrete_labels`)."""
    labels = concrete_labels(groups)
    n_groups = int(labels.max()) + 1
    if n_groups < 1:
        raise ValueError("`groups` must contain at least one non-negative label.")
    return jnp.asarray(labels[:, None] == np.arange(n_groups)[None], float)


class _Setup(NamedTuple):
    """Everything that depends only on shapes and options, built once outside `jit`."""

    bins: Float[np.ndarray, " n_bins"]
    shell_index: Int[Array, "*rfftn_shape"]
    weights: Float[Array, "*rfftn_shape"]
    leg_factors: tuple
    leg_scale: float
    half_index: Int[Array, "*rfftn_shape"]
    half_even: Array


def _make_setup(
    rfftn_shape,
    radial_frequencies,
    real_shape,
    shell_width,
    frequencies,
    leg_angle_order,
    minimum_frequency,
    maximum_frequency,
) -> _Setup:
    if leg_angle_order not in (0, 2):
        raise ValueError("`leg_angle_order` must be 0 or 2.")
    if leg_angle_order == 2 and frequencies is None:
        raise ValueError("`leg_angle_order = 2` needs `frequencies`.")
    bins = make_shell_bins(rfftn_shape, minimum_frequency, maximum_frequency, shell_width)
    half_index, half_even = (jnp.asarray(x) for x in half_frequency_gather(real_shape))
    # Weights on the first leg. For the leg-angle multipole, an orthonormal basis E_m
    # of traceless symmetric matrices, read as w_m(p) = p^T E_m p, gives
    # sum_m w_m(p1) w_m(p3) = (p1 . p3)^2 - 1 / ndim (the addition theorem).
    leg_factors, leg_scale = (), 1.0
    if leg_angle_order == 2:
        leg_factors = _traceless_basis_weights(unit_directions(frequencies))
        leg_scale = 1.5 if len(real_shape) == 3 else 2.0
    return _Setup(
        bins=bins,
        shell_index=make_shell_indices(radial_frequencies, bins),
        weights=make_mode_weights(rfftn_shape, real_shape),
        leg_factors=leg_factors,
        leg_scale=leg_scale,
        half_index=half_index,
        half_even=half_even,
    )


@eqx.filter_jit
def _compute_sums(
    fields,
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    leg_scale,
    n_legs,
    shell_batch_size,
    half_index,
    half_even,
):
    """The binned sums for every pair of shells, as one compiled program.

    `fields` stacks, along its first axis: input 1, input 2, the spectra F1 F2*,
    |F1|^2 and |F2|^2, a unit field, then `n_legs` leg-weighted copies of each input.
    `shells` lists the distinct shells, and `positions` gives each pair as two
    indices into `shells`.

    Returns sums of shape `(n_pairs, n_bins, n_terms)`.
    """
    weights = weights.astype(jnp.real(fields).dtype)  # constants follow the data
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))

    # Band-passed maps are built when a configuration needs them, never for every shell at
    # once: memory holds one configuration's maps, however many shells there are.
    n_dims = len(real_shape)

    def filtered(chosen, shell):  # the chosen fields on one shell, in one batched inverse FFT
        on_shell = (shell_index == shell)[None]
        return jnp.fft.irfftn(jnp.where(on_shell, fields[chosen], 0.0), s=real_shape, axes=axes)

    def overlap(shell):  # the equal-shell terms of F1 F2*, |F1|^2, |F2|^2 on one shell
        return equal_shell_overlap(fields[2:5], shell, shell_index, half_index, half_even, n_dims)[
            0
        ]

    # Per pair, every real-space product the sums need is field `first[n]` on shell a times
    # field `second[n]` on shell b, all transformed in one batched forward FFT:
    #   0, 1: pair maps of inputs 1 and 2
    #   2-4: disconnected terms from F1 F2*, |F1|^2, |F2|^2
    #   5+: with leg weights, the leg-weighted pair maps of inputs 1 and 2
    # The configuration counts depend on no data and are computed apart (`_configuration_counts`).
    first = [0, 1, 2, 3, 4]
    second = [0, 1, 2, 3, 4]
    if n_legs:
        first += [5 + m for m in range(n_legs)] + [5 + n_legs + m for m in range(n_legs)]
        second += [0] * n_legs + [1] * n_legs
    first, second = jnp.asarray(first), jnp.asarray(second)

    if positions.shape[1] == 4:
        if n_legs:
            raise NotImplementedError("General configurations do not support leg weights.")

        @jax.checkpoint  # gradients recompute each configuration: memory stays flat
        def one_general(pos):
            a, b, c, d = pos[0], pos[1], pos[2], pos[3]
            own_1 = jnp.asarray([0, 2, 3])  # pair map, F1 F2*, |F1|^2: on (a, b)
            own_2 = jnp.asarray([1, 4])  # pair map, |F2|^2: on (c, d)
            t1 = jnp.fft.rfftn(filtered(own_1, shells[a]) * filtered(own_1, shells[b]), axes=axes)
            t2 = jnp.fft.rfftn(filtered(own_2, shells[c]) * filtered(own_2, shells[d]), axes=axes)
            matched = (((c == a) & (d == b)) | ((c == b) & (d == a))).astype(t1.real.dtype)
            # Equal shells pair up two ways, (p3, p4) = (p1, p2) or (p2, p1), with equal
            # sums; terms with p1 = p2 satisfy both and are counted once.
            double_ab, double_cd = (a == b).astype(t1.real.dtype), (c == d).astype(t1.real.dtype)
            over_ab = overlap(shells[a])[:2]
            over_cd = overlap(shells[c])[2]
            scale = n_points**2

            def disconnected(sum_once, over, double):
                return sum_once * (1 + double) - double * over.real / scale

            def pair_products(qa, qb):
                return leg_scale * jnp.sum((qa * jnp.conjugate(qb)).real, axis=0)

            per_mode = jnp.stack(
                [
                    pair_products(t1[0:1], t2[0:1]),
                    pair_products(t1[0:1], t1[0:1]),
                    pair_products(t2[0:1], t2[0:1]),
                    disconnected(t1[1].real / n_points, over_ab[0], double_ab) * matched,
                    disconnected(t1[2].real / n_points, over_ab[1], double_ab),
                    disconnected(t2[1].real / n_points, over_cd, double_cd),
                ],
                axis=-1,
            )
            return sum_in_shells(shell_index, per_mode * weights[..., None], n_bins)

        return jax.lax.map(one_general, positions, batch_size=shell_batch_size)

    @jax.checkpoint  # gradients recompute each pair of shells: memory stays flat
    def one_pair(pair_positions):
        shell_a, shell_b = shells[pair_positions[0]], shells[pair_positions[1]]
        products = filtered(first, shell_a) * filtered(second, shell_b)
        transforms = jnp.fft.rfftn(products, axes=axes)
        if n_legs:
            q1 = transforms[5 : 5 + n_legs]
            q2 = transforms[5 + n_legs :]
        else:
            q1, q2 = transforms[0:1], transforms[1:2]

        def pair_products(qa, qb):
            return leg_scale * jnp.sum((qa * jnp.conjugate(qb)).real, axis=0)

        # Disconnected terms D(K) = sum_p C(p) C(K - p) carry 1 / n_points, to match the
        # pair-map transforms. Equal shells pair up two ways with equal sums; terms with
        # p1 = p2 satisfy both and are counted once.
        disconnected_parts = transforms[2:5].real / n_points
        double = (pair_positions[0] == pair_positions[1]).astype(disconnected_parts.dtype)
        over = overlap(shell_a)
        disconnected_parts = disconnected_parts * (1 + double) - double * over.real / n_points**2
        per_mode = jnp.stack(
            [
                pair_products(q1, q2),
                pair_products(q1, q1),
                pair_products(q2, q2),
                *disconnected_parts,
            ],
            axis=-1,
        )
        return sum_in_shells(shell_index, per_mode * weights[..., None], n_bins)

    return jax.lax.map(one_pair, positions, batch_size=shell_batch_size)


@eqx.filter_jit
def _compute_counts(
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    half_index,
    half_even,
    shell_batch_size,
):
    """The number of quadrilaterals and of disconnected ones, per configuration and |K| bin:
    (n_configs, n_bins, 2). Pair maps of a unit field count the paths to each K; a K with
    n paths on each side has n^2 quadrilaterals, n of them disconnected (twice, less the
    p1 = p2 ones, for equal shells)."""
    n_points = float(math.prod(real_shape))
    n_dims = len(real_shape)
    axes = tuple(range(-n_dims, 0))
    unit = jnp.ones(shell_index.shape, weights.dtype)

    def band(shell):
        return jnp.fft.irfftn(jnp.where(shell_index == shell, unit, 0.0), s=real_shape, axes=axes)

    def doubled(shell):  # where K / 2 lies on the shell: the equal-shell terms
        return equal_shell_overlap(unit, shell, shell_index, half_index, half_even, n_dims)[1]

    general = positions.shape[1] == 4

    def one(pos):  # each configuration builds its shells' bands: memory stays flat
        a, b = pos[0], pos[1]
        paths_ab = n_points * jnp.fft.rfftn(band(shells[a]) * band(shells[b]), axes=axes).real
        double = (a == b).astype(paths_ab.dtype)
        disconnected_parts = paths_ab * (1 + double) - double * doubled(shells[a])
        if general:
            c, d = pos[2], pos[3]
            paths_cd = n_points * jnp.fft.rfftn(band(shells[c]) * band(shells[d]), axes=axes).real
            matched = ((c == a) & (d == b)) | ((c == b) & (d == a))
            counts = [paths_ab * paths_cd, disconnected_parts * matched.astype(paths_ab.dtype)]
        else:
            counts = [paths_ab**2, disconnected_parts]
        return sum_in_shells(shell_index, jnp.stack(counts, axis=-1) * weights[..., None], n_bins)

    return jax.lax.map(one, positions, batch_size=shell_batch_size)


_CACHE_SIZE = 64
_counts_cache: "collections.OrderedDict" = collections.OrderedDict()


def _remember(cache, key, compute):
    """A bounded cache of values that depend only on the grid and the configurations. They
    are computed eagerly (`ensure_compile_time_eval`), so that a call inside a user's
    `jit` stores concrete arrays, never tracers."""
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    with jax.ensure_compile_time_eval():
        value = compute()
    cache[key] = value
    if len(cache) > _CACHE_SIZE:
        cache.popitem(last=False)
    return value


def _configuration_counts(setup, key, shells, positions, real_shape, shell_batch_size):
    """The cached counts of a configuration set: small, and the same for every input. They are
    computed from a setup of their own, concrete (the call's may be traced, inside `jit`)."""
    full_key = key + (
        tuple(int(k) for k in shells),
        tuple(tuple(int(i) for i in p) for p in positions),
    )

    def compute():
        rfftn_shape, _, shell_width, minimum_frequency, maximum_frequency = key
        own = _make_setup(
            rfftn_shape,
            make_radial_frequencies(real_shape),
            real_shape,
            shell_width,
            None,
            0,
            minimum_frequency,
            maximum_frequency,
        )
        return np.asarray(
            _compute_counts(
                own.shell_index,
                own.weights,
                jnp.asarray(shells),
                jnp.asarray(positions),
                real_shape=real_shape,
                n_bins=own.bins.size,
                half_index=own.half_index,
                half_even=own.half_even,
                shell_batch_size=shell_batch_size,
            )
        )

    del setup  # the counts depend only on the key
    return _remember(_counts_cache, full_key, compute)


def _shell_centres(shells, setup: _Setup, grid_spacing):
    bins = np.asarray(setup.bins)  # concrete: small, and the shells are concrete too
    width = bins[1] - bins[0]
    return jnp.asarray((bins[np.asarray(shells)] - 0.5 * width) / grid_spacing)


def _to_result(
    sums,
    setup: _Setup,
    grid_spacing,
    shell_1,
    shell_2,
    pair_1=None,
    pair_2=None,
    shell_3=None,
    shell_4=None,
    real_shape=None,
) -> "BinnedTrispectrumSums":
    """Unpack binned sums, with any leading batch axes, into a `BinnedTrispectrumSums`."""
    return BinnedTrispectrumSums(
        *(sums[..., i] for i in range(6)),
        n_quadrilaterals=jnp.round(sums[..., 6]),
        n_disconnected=jnp.round(sums[..., 7]),
        wavevector_bins=setup.bins / grid_spacing,
        shell_1=_shell_centres(shell_1, setup, grid_spacing),
        shell_2=_shell_centres(shell_2, setup, grid_spacing),
        pair_1=None if pair_1 is None else jnp.asarray(pair_1),
        pair_2=None if pair_2 is None else jnp.asarray(pair_2),
        shell_3=None if shell_3 is None else _shell_centres(shell_3, setup, grid_spacing),
        shell_4=None if shell_4 is None else _shell_centres(shell_4, setup, grid_spacing),
        grid_spacing=float(grid_spacing),
        real_shape=None if real_shape is None else tuple(real_shape),
    )


@eqx.filter_jit
def _compute_pair_sums(
    arrays_1,
    arrays_2,
    index_1,
    index_2,
    shell_index,
    weights,
    positions,
    shells,
    *,
    real_shape,
    n_bins,
    shell_batch_size,
    input_batch_size,
    half_index,
    half_even,
    disconnected_cross,
    counts,
):
    """The binned sums for many pairs of inputs and many pairs of shells.

    The TSC separates into work per input and work per pair of inputs. Per input
    and per pair of shells: the pair map Q = FFT(g_a g_b) of its shell-filtered maps,
    its self sum |Q|^2 and its disconnected self term. Per listed pair of inputs: the
    cross sum Re(Q_1 Q_2*), with no transform, and the disconnected cross term from the
    spectrum F_1 F_2*, which needs three. Only the listed pairs are computed.

    `arrays_2` is `None` when both indices point into `arrays_1`.

    Returns sums of shape `(n_pairs, n_shell_pairs, n_bins, 8)`.
    """
    weights = weights.astype(jnp.real(arrays_1).dtype)  # constants follow the data
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    same = arrays_2 is None
    arrays_2 = arrays_1 if same else arrays_2

    def bin_sums(values):  # values (..., *rfftn) -> (..., n_bins)
        moved = jnp.moveaxis(values, 0, -1) if values.ndim > len(real_shape) else values[..., None]
        out = sum_in_shells(
            shell_index,
            moved * (weights[..., None] if moved.ndim > weights.ndim else weights),
            n_bins,
        )
        return jnp.moveaxis(out, -1, 0) if values.ndim > len(real_shape) else out[..., 0]

    def filtered(field, shell):
        on_shell = shell_index == shell
        return jnp.fft.irfftn(jnp.where(on_shell, field, 0.0), s=real_shape, axes=axes)

    n_dims = len(real_shape)

    def disconnected(field, a, b, sum_once):
        # Equal shells pair up two ways with equal sums; p1 = p2 terms are counted once.
        double = (a == b).astype(sum_once.dtype)
        over, _ = equal_shell_overlap(field, a, shell_index, half_index, half_even, n_dims)
        return sum_once * (1 + double) - double * over.real / n_points**2

    def per_input(arrays, a, b):
        pair_maps = jnp.fft.rfftn(filtered(arrays, a) * filtered(arrays, b), axes=axes)
        power = jnp.abs(arrays) ** 2
        disconnected_parts = disconnected(
            power,
            a,
            b,
            jnp.fft.rfftn(filtered(power, a) * filtered(power, b), axes=axes).real / n_points,
        )
        return (
            pair_maps,
            bin_sums((pair_maps * jnp.conjugate(pair_maps)).real),
            bin_sums(disconnected_parts),
        )

    four = positions.shape[1] == 4  # general configurations: input 2 on shells (c, d)

    @jax.checkpoint  # gradients recompute each pair of shells: memory stays flat
    def one_shell_pair(xs):
        position, disconnected_cross_here, counts = xs  # counts: cached, (n_bins, 2)
        a, b = shells[position[0]], shells[position[1]]
        c, d = (shells[position[2]], shells[position[3]]) if four else (a, b)
        q1, self_1, disconnected_1 = per_input(arrays_1, a, b)
        q2, self_2, disconnected_2 = (
            (q1, self_1, disconnected_1) if (same and not four) else per_input(arrays_2, c, d)
        )

        def one_volume_pair(ij):
            # the cross sum needs no transform: the per-input pair maps are reused
            return bin_sums((q1[ij[0]] * jnp.conjugate(q2[ij[1]])).real)

        cross = jax.lax.map(one_volume_pair, (index_1, index_2), batch_size=input_batch_size)
        return jnp.stack(
            [
                cross,
                self_1[index_1],
                self_2[index_2],
                disconnected_cross_here,
                disconnected_1[index_1],
                disconnected_2[index_2],
                jnp.broadcast_to(counts[:, 0], cross.shape),
                jnp.broadcast_to(counts[:, 1], cross.shape),
            ],
            axis=-1,
        )

    # (shell pairs, pairs of inputs, n_bins, 8)
    sums = jax.lax.map(
        one_shell_pair,
        (positions, jnp.swapaxes(disconnected_cross, 0, 1), counts.astype(weights.dtype)),
        batch_size=shell_batch_size,
    )
    return jnp.swapaxes(sums, 0, 1)


def _overlap_product(field_a, field_b, shell, shell_index, half_index, half_even, n_dims):
    """field_a(K / 2) field_b(K / 2) where K / 2 lies on `shell`, else 0: the terms that
    both disconnected pairings of an equal-shell quadrilateral share."""
    a = field_a.reshape(-1)[half_index]
    b = field_b.reshape(-1)[half_index]
    on = half_even & (shell_index.reshape(-1)[half_index] == shell)
    return jnp.where(on, a * b, 0.0)


def _four_fields(f1, f2, f3, f4):
    """The fields of the four-field form, with C_ij = F_i F_j* and P_i = |F_i|^2: the legs
    (0-3), the cross sum's two pairings (4-7: C13, C24, C14, C23), and each pair map's self
    sum (8-11: P1, P2, C12, C21; 12-15: P3, P4, C34, C43)."""
    c = lambda i, j: i * jnp.conjugate(j)  # noqa: E731
    return jnp.stack(
        [f1, f2, f3, f4, c(f1, f3), c(f2, f4), c(f1, f4), c(f2, f3)]
        + [c(f1, f1), c(f2, f2), c(f1, f2), c(f2, f1)]
        + [c(f3, f3), c(f4, f4), c(f3, f4), c(f4, f3)]
    )


def _compute_sums_four(
    fields,
    shell_index,
    weights,
    shells,
    positions,
    *,
    real_shape,
    n_bins,
    shell_batch_size,
    half_index,
    half_even,
):
    """The binned sums with one field per leg, for configurations (a, b, c, d): the cross sum
    <Q_12, Q_34>, the self sums |Q_12|^2 and |Q_34|^2, and their disconnected parts.

    A disconnected quadrilateral pairs legs 3 and 4 with legs 1 and 2: (p3, p4) = (p1, p2)
    when (c, d) = (a, b), giving C13(p1) C24(p2), or (p3, p4) = (p2, p1) when (c, d) = (b, a),
    giving C14(p1) C23(p2); with all four shells equal, the terms p1 = p2 satisfy both and
    are counted once. Returns sums of shape `(n_configurations, n_bins, 6)`.
    """
    weights = weights.astype(jnp.real(fields).dtype)
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    n_dims = len(real_shape)

    def filter_shell(shell):
        on_shell = (shell_index == shell)[None]
        return jnp.fft.irfftn(jnp.where(on_shell, fields, 0.0), s=real_shape, axes=axes)

    def overlaps(shell):
        def product(i, j):
            return _overlap_product(
                fields[i], fields[j], shell, shell_index, half_index, half_even, n_dims
            )

        return jnp.stack([product(4, 5), product(8, 9), product(12, 13)])

    left_1, left_2 = jnp.asarray([0, 8, 10]), jnp.asarray([1, 9, 11])
    right_1, right_2 = jnp.asarray([2, 12, 14]), jnp.asarray([3, 13, 15])
    cross_1, cross_2 = jnp.asarray([4, 6]), jnp.asarray([5, 7])

    @jax.checkpoint  # each configuration builds its shells' maps: memory stays flat
    def one(pos):
        a, b, c, d = pos[0], pos[1], pos[2], pos[3]
        maps_of = {"a": filter_shell(shells[a]), "b": filter_shell(shells[b])}
        maps_of |= {"c": filter_shell(shells[c]), "d": filter_shell(shells[d])}
        shared_a, shared_c = overlaps(shells[a]), overlaps(shells[c])
        left = jnp.fft.rfftn(maps_of["a"][left_1] * maps_of["b"][left_2], axes=axes)
        right = jnp.fft.rfftn(maps_of["c"][right_1] * maps_of["d"][right_2], axes=axes)
        crossed = jnp.fft.rfftn(maps_of["a"][cross_1] * maps_of["b"][cross_2], axes=axes)
        real = left.real.dtype
        pairing_a = ((c == a) & (d == b)).astype(real)
        pairing_b = ((c == b) & (d == a)).astype(real)
        all_equal = ((a == b) & (b == c) & (c == d)).astype(real)
        equal_ab, equal_cd = (a == b).astype(real), (c == d).astype(real)
        scale = n_points**2

        def products(qa, qb):
            return (qa * jnp.conjugate(qb)).real

        per_mode = jnp.stack(
            [
                products(left[0], right[0]),
                products(left[0], left[0]),
                products(right[0], right[0]),
                (pairing_a * crossed[0].real + pairing_b * crossed[1].real) / n_points
                - all_equal * shared_a[0].real / scale,
                (left[1].real + equal_ab * left[2].real) / n_points
                - equal_ab * shared_a[1].real / scale,
                (right[1].real + equal_cd * right[2].real) / n_points
                - equal_cd * shared_c[2].real / scale,
            ],
            axis=-1,
        )
        return sum_in_shells(shell_index, per_mode * weights[..., None], n_bins)

    return jax.lax.map(one, positions, batch_size=shell_batch_size)


def compute_trispectrum_sums(
    rfft_spectrum_1: Inexact[Array, "z_dim y_dim x_dim"] | Inexact[Array, "y_dim x_dim"],
    rfft_spectrum_2: Inexact[Array, "z_dim y_dim x_dim"] | Inexact[Array, "y_dim x_dim"] | None,
    radial_frequencies: Float[Array | np.ndarray, "*rfftn_shape"],
    shell_1: int | Int[np.ndarray, "..."],
    shell_2: int | Int[np.ndarray, "..."],
    grid_spacing: float | Float[Array, ""] = 1.0,
    *,
    real_shape: tuple[int, ...],
    pairs: tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]] | None = None,
    shell_3: int | Int[np.ndarray, "..."] | None = None,
    shell_4: int | Int[np.ndarray, "..."] | None = None,
    ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    shell_width: float | None = None,
    frequencies: Float[Array | np.ndarray, "*rfftn_shape ndim"] | None = None,
    leg_angle_order: int = 0,
    shell_batch_size: int | None = None,
    input_batch_size: int | None = None,
    minimum_frequency: float = 0.0,
    maximum_frequency: float = math.sqrt(2) / 2,
    parity_odd: bool = False,
    rfft_spectrum_3=None,
    rfft_spectrum_4=None,
) -> BinnedTrispectrumSums:
    """The engine behind the `BinnedTrispectrum` estimator: four-point sums per |K| bin.

    Shells are bin indices, as integers or arrays that broadcast; they must be concrete, since
    they set which transforms run. Map 2's legs lie on map 1's shells unless `shell_3` and
    `shell_4` are given. Each configuration's band-passed maps are built when it is visited,
    `shell_batch_size` configurations at a time.

    **Arguments:**

    - `rfft_spectrum_1`, `rfft_spectrum_2`: the inputs' `rfftn` spectra; with `pairs`, two
      stacks along a leading axis (`None` for the second reuses the first).
      `rfft_spectrum_3`, `rfft_spectrum_4`: with four inputs, one per leg.
    - `radial_frequencies`, `frequencies`: each mode's radial and Cartesian frequency, in grid
      units (`FrequencyGrid`); `frequencies` is needed for `parity_odd` and
      `leg_angle_order=2`.
    - `shell_1`, ..., `shell_4`: the configuration (k1, k2, k3, k4). Each pair must stay below
      Nyquist (`FrequencyGrid.valid_shell_pairs`), so that pair maps do not wrap around the box.
    - `grid_spacing`: the shell centres and `wavevector_bins` are returned in its inverse units.
    - `real_shape`: the real-space shape of one input.
    - `pairs`, `ids`: index arrays into the two stacks, and the stacks' identifiers.
    - `shell_width`, `minimum_frequency`, `maximum_frequency`: the shells and |K| bins, in grid
      units, as on `FrequencyGrid`.
    - `leg_angle_order`: `0`, or `2` to weight each quadrilateral by `P_2(cos theta_13)` in 3D
      (`cos 2 theta_13` in 2D), with `theta_13` the angle between `p1` and `p3`; disconnected
      quadrilaterals have `theta_13 = 0`, so the disconnected sums are unchanged.
    - `parity_odd`: also compute `odd_cross`.
    - `shell_batch_size`, `input_batch_size`: how many configurations, and pairs of inputs, to
      vectorize over at a time; `None` runs them one after another.

    **Returns:** a `BinnedTrispectrumSums` with one entry per |K| bin, after the pair axis (with
    `pairs`) and the broadcast shape of the shells.
    """
    real_shape = tuple(real_shape)
    try:
        shell_1, shell_2 = np.asarray(shell_1), np.asarray(shell_2)
    except Exception as error:
        raise TypeError("`shell_1` and `shell_2` must be concrete integers or arrays.") from error
    if (shell_3 is None) != (shell_4 is None):
        raise ValueError("Give both `shell_3` and `shell_4`, or neither.")
    general = shell_3 is not None
    shell_3 = shell_1 if shell_3 is None else np.asarray(shell_3)
    shell_4 = shell_2 if shell_4 is None else np.asarray(shell_4)
    batch_shape = np.broadcast_shapes(shell_1.shape, shell_2.shape, shell_3.shape, shell_4.shape)
    flat = [
        np.broadcast_to(x, batch_shape).ravel().tolist()
        for x in (shell_1, shell_2, shell_3, shell_4)
    ]
    shell_pairs = list(zip(flat[0], flat[1], strict=True))
    second_pairs = list(zip(flat[2], flat[3], strict=True))
    rfftn_shape = tuple(rfft_spectrum_1.shape[-len(real_shape) :])  # without any stack axis
    key = (rfftn_shape, tuple(real_shape), shell_width, minimum_frequency, maximum_frequency)

    def build_setup():
        return _make_setup(
            rfftn_shape,
            radial_frequencies,
            real_shape,
            shell_width,
            frequencies,
            leg_angle_order,
            minimum_frequency,
            maximum_frequency,
        )

    # Not cached: its arrays are grid-sized, so under `jit` they are generated in the program
    # (never captured as constants), and outside it they are cheap to rebuild.
    setup = build_setup()
    for pair in shell_pairs + (second_pairs if general else []):
        check_shell_pair(*pair, setup.bins)

    shells = sorted({k for pair in shell_pairs + second_pairs for k in pair})
    position = {k: n for n, k in enumerate(shells)}
    if general:
        positions = [
            (position[a], position[b], position[c], position[d])
            for (a, b), (c, d) in zip(shell_pairs, second_pairs, strict=True)
        ]
    else:
        positions = [(position[k1], position[k2]) for k1, k2 in shell_pairs]
    extra: dict = {"real_shape": real_shape}
    if general:
        extra = extra | dict(
            shell_3=np.broadcast_to(shell_3, batch_shape),
            shell_4=np.broadcast_to(shell_4, batch_shape),
        )
    if parity_odd and frequencies is None:
        raise ValueError("`parity_odd=True` needs `frequencies`.")
    four = [
        (position[a], position[b], position[c], position[d])
        for (a, b), (c, d) in zip(shell_pairs, second_pairs, strict=True)
    ]

    def odd(f1, f2):
        assert frequencies is not None
        values = _compute_odd_cross(
            f1,
            f2,
            unit_directions(frequencies),
            setup.shell_index,
            setup.weights,
            jnp.asarray(shells),
            jnp.asarray(four),
            real_shape=real_shape,
            n_bins=setup.bins.size,
            shell_batch_size=shell_batch_size,
        )
        return values.reshape(*batch_shape, values.shape[-1])

    if rfft_spectrum_3 is not None:
        if pairs is not None or parity_odd or leg_angle_order:
            raise ValueError(
                'Four inputs (one per leg) are computed one call at a time, with `parity="even"`.'
            )
        assert rfft_spectrum_2 is not None and rfft_spectrum_4 is not None
        inputs = (rfft_spectrum_1, rfft_spectrum_2, rfft_spectrum_3, rfft_spectrum_4)
        complex_dtype = jnp.result_type(*inputs, jnp.complex64)
        sums = _compute_sums_four(
            _four_fields(*(jnp.asarray(f, complex_dtype) for f in inputs)),
            setup.shell_index,
            setup.weights,
            jnp.asarray(shells),
            jnp.asarray(four),
            real_shape=real_shape,
            n_bins=setup.bins.size,
            shell_batch_size=shell_batch_size,
            half_index=setup.half_index,
            half_even=setup.half_even,
        )
        counts = _configuration_counts(setup, key, shells, positions, real_shape, shell_batch_size)
        sums = jnp.concatenate([sums, jnp.asarray(counts, sums.dtype)], axis=-1)
        return _to_result(
            sums.reshape(*batch_shape, *sums.shape[1:]),
            setup,
            grid_spacing,
            np.broadcast_to(shell_1, batch_shape),
            np.broadcast_to(shell_2, batch_shape),
            **extra,
        )

    if pairs is not None:
        result = _compute_for_pairs(
            rfft_spectrum_1,
            rfft_spectrum_2,
            pairs,
            ids,
            setup,
            shells,
            positions,
            shell_1,
            shell_2,
            batch_shape,
            extra,
            real_shape=real_shape,
            grid_spacing=grid_spacing,
            leg_angle_order=leg_angle_order,
            shell_batch_size=shell_batch_size,
            input_batch_size=input_batch_size,
            counts=_configuration_counts(
                setup, key, shells, positions, real_shape, shell_batch_size
            ),
        )
        if not parity_odd:
            return result
        assert frequencies is not None
        complex_dtype = jnp.result_type(rfft_spectrum_1, jnp.complex64)
        odd_cross = _compute_odd_cross_pairs(
            jnp.asarray(rfft_spectrum_1, complex_dtype),
            None if rfft_spectrum_2 is None else jnp.asarray(rfft_spectrum_2, complex_dtype),
            jnp.asarray(concrete_indices(pairs[0], "`pairs` indices")),
            jnp.asarray(concrete_indices(pairs[1], "`pairs` indices")),
            unit_directions(frequencies),
            setup.shell_index,
            setup.weights,
            jnp.asarray(shells),
            jnp.asarray(four),
            real_shape=real_shape,
            n_bins=setup.bins.size,
            shell_batch_size=shell_batch_size,
            input_batch_size=input_batch_size,
        )
        odd_cross = odd_cross.reshape(len(pairs[0]), *batch_shape, odd_cross.shape[-1])
        return eqx.tree_at(lambda r: r.odd_cross, result, odd_cross, is_leaf=_is_none)
    if rfft_spectrum_2 is None:
        raise ValueError("`rfft_spectrum_2` may be `None` only with `pairs`.")
    complex_dtype = jnp.result_type(rfft_spectrum_1, rfft_spectrum_2, jnp.complex64)
    fields = jnp.stack(
        [
            rfft_spectrum_1,
            rfft_spectrum_2,
            rfft_spectrum_1 * jnp.conjugate(rfft_spectrum_2),
            jnp.abs(rfft_spectrum_1) ** 2,
            jnp.abs(rfft_spectrum_2) ** 2,
            *(rfft_spectrum_1 * w for w in setup.leg_factors),
            *(rfft_spectrum_2 * w for w in setup.leg_factors),
        ]
    ).astype(complex_dtype)
    sums = _compute_sums(
        fields,
        setup.shell_index,
        setup.weights,
        jnp.asarray(shells),
        jnp.asarray(positions),
        real_shape=real_shape,
        n_bins=setup.bins.size,
        leg_scale=setup.leg_scale,
        n_legs=len(setup.leg_factors),
        shell_batch_size=shell_batch_size,
        half_index=setup.half_index,
        half_even=setup.half_even,
    )
    counts = _configuration_counts(setup, key, shells, positions, real_shape, shell_batch_size)
    sums = jnp.concatenate([sums, jnp.asarray(counts, sums.dtype)], axis=-1)
    shell_1_full, shell_2_full = (
        np.broadcast_to(shell_1, batch_shape),
        np.broadcast_to(shell_2, batch_shape),
    )
    result = _to_result(
        sums.reshape(*batch_shape, *sums.shape[1:]),
        setup,
        grid_spacing,
        shell_1_full,
        shell_2_full,
        **extra,
    )
    if parity_odd:
        odd_cross = odd(rfft_spectrum_1, rfft_spectrum_2)
        result = eqx.tree_at(lambda r: r.odd_cross, result, odd_cross, is_leaf=_is_none)
    return result


def _compute_for_pairs(
    arrays_1,
    arrays_2,
    pairs,
    ids,
    setup,
    shells,
    positions,
    shell_1,
    shell_2,
    batch_shape,
    extra,
    *,
    real_shape,
    grid_spacing,
    leg_angle_order,
    shell_batch_size,
    input_batch_size,
    counts,
) -> "BinnedTrispectrumSums":
    """The sums for the listed pairs of inputs of two stacks (`arrays_2=None` reuses the
    first)."""
    if leg_angle_order != 0:
        raise NotImplementedError("`pairs` does not support `leg_angle_order`.")
    index_1, index_2 = (concrete_indices(x, "`pairs` indices") for x in pairs)
    if index_1.shape != index_2.shape or index_1.ndim != 1:
        raise ValueError("`pairs` must be two one-dimensional index arrays of equal length.")
    n_dims = len(real_shape)
    if arrays_1.ndim != n_dims + 1 or (arrays_2 is not None and arrays_2.ndim != n_dims + 1):
        raise ValueError(
            "With `pairs`, inputs must be stacks of rfft spectra with one leading axis."
        )
    if ids is None:
        ids_1 = np.arange(arrays_1.shape[0])
        ids_2 = ids_1 if arrays_2 is None else np.arange(arrays_2.shape[0])
    else:
        ids_1, ids_2 = (np.asarray(x, dtype=int) for x in ids)
    complex_dtype = jnp.result_type(arrays_1, jnp.complex64)
    first = jnp.asarray(arrays_1, complex_dtype)
    second = None if arrays_2 is None else jnp.asarray(arrays_2, complex_dtype)
    common = (jnp.asarray(index_1), jnp.asarray(index_2), setup.shell_index, setup.weights)
    disconnected_cross = _compute_disconnected_cross_pairs(
        first,
        second,
        *common,
        jnp.asarray(shells),
        jnp.asarray(positions),
        real_shape=real_shape,
        n_bins=setup.bins.size,
        shell_batch_size=shell_batch_size,
        input_batch_size=input_batch_size,
        half_index=setup.half_index,
        half_even=setup.half_even,
    )
    sums = _compute_pair_sums(
        first,
        second,
        *common,
        jnp.asarray(positions),
        jnp.asarray(shells),
        real_shape=real_shape,
        n_bins=setup.bins.size,
        shell_batch_size=shell_batch_size,
        input_batch_size=input_batch_size,
        half_index=setup.half_index,
        half_even=setup.half_even,
        disconnected_cross=disconnected_cross,
        counts=jnp.asarray(counts),
    )
    sums = sums.reshape(len(index_1), *batch_shape, *sums.shape[2:])
    shell_1_full, shell_2_full = (
        np.broadcast_to(shell_1, batch_shape),
        np.broadcast_to(shell_2, batch_shape),
    )
    return _to_result(
        sums,
        setup,
        grid_spacing,
        shell_1_full,
        shell_2_full,
        ids_1[index_1],
        ids_2[index_2],
        **extra,
    )


def make_valid_shell_pairs(
    rfftn_shape: tuple[int, ...],
    first_shell: int = 0,
    *,
    shell_width: float | None = None,
    minimum_frequency: float = 0.0,
    maximum_frequency: float = math.sqrt(2) / 2,
    include_equal: bool = False,
) -> tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]:
    """Every pair of shells `k1 < k2` (or `k1 <= k2` with `include_equal`) whose pair maps
    stay below Nyquist, as two arrays to pass as `shell_1` and `shell_2`."""
    upper = np.asarray(
        make_shell_bins(rfftn_shape, minimum_frequency, maximum_frequency, shell_width)
    )
    pairs = [
        (k1, k2)
        for k1 in range(first_shell, upper.size)
        for k2 in range(k1 if include_equal else k1 + 1, upper.size)
        if upper[k1] + upper[k2] <= 0.5 + 1e-9
    ]
    shell_1, shell_2 = np.array(pairs, dtype=int).reshape(-1, 2).T
    return shell_1, shell_2


def _traceless_basis_weights(directions):
    """`w_m(p) = p^T E_m p` for an orthonormal basis `E_m` of traceless symmetric
    matrices: five in 3D, two in 2D."""
    x, y = directions[..., 0], directions[..., 1]
    if directions.shape[-1] == 2:
        return ((x * x - y * y) / math.sqrt(2), 2 * x * y / math.sqrt(2))
    z = directions[..., 2]
    return (
        (x * x - y * y) / math.sqrt(2),
        (x * x + y * y - 2 * z * z) / math.sqrt(6),
        2 * x * y / math.sqrt(2),
        2 * x * z / math.sqrt(2),
        2 * y * z / math.sqrt(2),
    )


def check_shell_pair(shell_1, shell_2, bins):
    # Only checked for concrete shells, so the function stays traceable over them.
    try:
        shell_1, shell_2 = int(shell_1), int(shell_2)
    except Exception:
        return
    upper = np.asarray(bins)
    if upper[shell_1] + upper[shell_2] > 0.5 + 1e-9:
        raise ValueError(
            f"Shells {shell_1} and {shell_2} reach past the Nyquist frequency of this box, "
            "so their pair maps would wrap around it. `grid.valid_shell_pairs()` lists the "
            "pairs this box allows."
        )
