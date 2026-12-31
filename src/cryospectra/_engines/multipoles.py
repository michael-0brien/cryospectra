"""
Four-point sums resolved in multipoles: the TSC and trispectrum expanded in a `HarmonicBasis`.

For a configuration (k1, k2, k3, k4) and a multipole (l1, l2, l3), the coefficient for
inputs i and j is

    zeta_ij = sum over quadrilaterals of F_i(p1) F_i(p2) F_j*(p3) F_j*(p4)
              * P_{l1 l2 l3}(p1^, p2^, p3^),

with p1, p2, p3, p4 on shells k1, k2, k3, k4 and p1 + p2 = p3 + p4 = K, summed over every
K except K = 0 (reachable only when k1 = k2 and k3 = k4, and in no |K| bin), and P the
isotropic basis of `_isotropic_basis`. By default (k3, k4) = (k1, k2). Self coefficients
use each input's own pair of shells. Rotating multipoles are read off the same contractions
with their own coupling tables. It is computed like the isotropic N-point estimators of
ENCORE [1] and the filtered-map estimators of PolyBin3D [2], adapted to two fields and the
closure p1 + p2 = p3 + p4:

- Each leg becomes a filtered map, g_{s,lm}(x) = IFFT[F 1_s Y_lm](x). Input 1's maps
  enter as they are and input 2's conjugated, so that summing the product
  g_1(x) g_2(x) conj(g_3(x)) conj(g_4(x)) over the box keeps exactly the
  quadrilaterals with p1 + p2 - p3 - p4 = 0. The fourth leg is unweighted. By Parseval,
  the K = 0 term of that sum is (sum_x g_1 g_2)(sum_x g_3 g_4) / N, which is removed.
- For odd l, Y_lm is odd, F Y_lm is anti-Hermitian, and its filtered map is purely
  imaginary. We transform i F Y_lm instead, which gives a real map h with g = -i h, and
  restore the phase per multipole at the end.
- Since every K is summed, the disconnected quadrilaterals factorize into products of
  plain shell sums, with no FFT: pairing A, (p3, p4) = (p1, p2), when
  (k3, k4) = (k1, k2); pairing B, (p3, p4) = (p2, p1), when (k3, k4) = (k2, k1); with
  every shell equal, both, with the p1 = p2 terms counted once; and with k1 = k2, each
  pairing's K = 0 terms (p2 = -p1) left out.

Even multipoles are real and odd multipoles imaginary; both are returned as real numbers
(the real or imaginary part), as ENCORE records -i zeta for odd multiplets. Sums are
divided by n_points^2, matching the |K|-binned sums.

References:

[1] O. H. E. Philcox, Z. Slepian, J. Hou, C. Warner, R. N. Cahn and D. J. Eisenstein,
    "ENCORE: an O(N_g^2) estimator for galaxy N-point correlation functions," MNRAS
    (2021), arXiv:2105.08722.
[2] O. H. E. Philcox and T. Flöss, "PolyBin3D: a suite of optimal and efficient power
    spectrum and bispectrum estimators for large-scale structure," arXiv:2404.07249.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, Int

from .._basis import HarmonicBasis
from .._basis.rotations import coupling as rotation_coupling
from .._basis.spherical_harmonics import real_spherical_harmonics
from .._execution import TritonKernels, XLAKernels
from .._internal import EXACT
from .._isotropic_basis import coupling, is_parity_odd
from .internal import (
    concrete_labels,
    make_mode_weights,
    make_shell_bins,
    make_shell_indices,
    unit_directions,
)
from .kernels import binned_sum, contract_legs
from .sums import AbstractTrispectrumSums, check_sum_shapes


class MultipoleTrispectrumSums(AbstractTrispectrumSums, strict=True):
    """Four-point sums resolved in multipoles, returned by a `MultipoleTrispectrum` estimator.

    The sums have one entry per function of the estimator's `HarmonicBasis` (`multipole_names`
    lists them).

    Each entry is a sum over quadrilaterals p1 + p2 = p3 + p4 (K != 0) of
    `F_1(p1) F_1(p2) F_2*(p3) F_2*(p4)`, weighted by the basis function of the directions of
    p1, p2 and p3, `basis(p1, p2, p3)`, with |K| summed over rather than binned:

    - `cross`, `self_1`, `self_2`: the cross sum and each map's own.
    - `disconnected_cross`, `disconnected_1`, `disconnected_2`: their disconnected parts.
    - `shell_1`, `shell_2`: the centre frequency of map 1's two shells, in inverse units of
      `grid_spacing`.
    - `shell_3`, `shell_4`: the centres of map 2's shells. Both `None` on the diagonal, where
      map 2's legs lie on map 1's shells; `shell_4` alone `None` when map 2's second leg is on
      any shell (`MultipoleTrispectrum(grid, k1, k2, k3)`).
    - `n_quadrilaterals`: the number of quadrilaterals of each configuration, every |K|
      included, by which `estimate_polyspectrum` divides.
    - `basis`: the `HarmonicBasis` of the multipoles.
    - `deconvolved`: whether `deconvolve` has been applied.
    - `configuration`: the grid's shells and the configurations', recorded for `deconvolve`.
    - `grid_spacing`, `real_shape`: the grid.
    - `pair_1`, `pair_2`: for results over many pairs of inputs, their identifiers.

    With a free fourth leg, map 2's self sums are defined for the monopole (the first
    multipole) only, which normalizes the others; its other self multipoles are `nan`.

    The sums have axes `(*pair_axes, *shell_pair_axes, multipole_axis)`. Read them with
    `correlate_shells` (the monopole) or `estimate_polyspectrum` (every multipole);
    `sum_shell_pairs` adds sums over groups of configurations before ratios are taken.
    """

    cross: Float[Array, "*batch n_multipoles"]
    self_1: Float[Array, "*batch n_multipoles"]
    self_2: Float[Array, "*batch n_multipoles"]
    disconnected_cross: Float[Array, "*batch n_multipoles"]
    disconnected_1: Float[Array, "*batch n_multipoles"]
    disconnected_2: Float[Array, "*batch n_multipoles"]
    basis: HarmonicBasis = eqx.field(static=True)
    shell_1: Float[Array, "*shell_axes"] | None = None
    shell_2: Float[Array, "*shell_axes"] | None = None
    shell_3: Float[Array, "*shell_axes"] | None = None
    shell_4: Float[Array, "*shell_axes"] | None = None
    n_quadrilaterals: Float[Array, "*shell_axes"] | None = None
    grid_spacing: float | None = eqx.field(default=None, static=True)
    real_shape: tuple[int, ...] | None = eqx.field(default=None, static=True)
    deconvolved: bool = eqx.field(static=True, default=False)
    configuration: tuple | None = eqx.field(static=True, default=None)
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None

    def __check_init__(self):
        check_sum_shapes(self)
        if (self.pair_1 is None) != (self.pair_2 is None):
            raise ValueError("`pair_1` and `pair_2` must both be given or both be `None`.")
        if self.real_shape is not None and self.cross.shape[-1:] != (len(self._labels),):
            raise ValueError(
                f"The last axis of the sums has {self.cross.shape[-1:]} entries, "
                f"but the basis has {len(self._labels)} multipoles."
            )

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the last axis."""
        assert self.real_shape is not None
        return self.basis._names(len(self.real_shape), 3)

    @property
    def _labels(self) -> tuple:
        assert self.real_shape is not None
        return self.basis._labels(len(self.real_shape), 3)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's behaviour under a mirror image: "odd" if it changes sign, and so
        measures the hand, "even" otherwise; in the order of the last axis."""
        assert self.real_shape is not None
        return self.basis._parities(len(self.real_shape), 3)

    @property
    def multipole_axis(self) -> int:
        """The multipole axis, always last."""
        return self.cross.ndim - 1

    @property
    def _pair_shape(self) -> tuple[int, ...]:
        return () if self.pair_1 is None else (self.pair_1.shape[0],)

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return tuple(range(len(self._pair_shape)))

    @property
    def shell_pair_axes(self) -> tuple[int, ...]:
        """The axes over configurations of shells; `()` once they are summed away."""
        return tuple(range(len(self._pair_shape), self.cross.ndim - 1))

    def _sums(self) -> tuple:
        return (
            self.cross,
            self.self_1,
            self.self_2,
            self.disconnected_cross,
            self.disconnected_1,
            self.disconnected_2,
        )

    def _rebuild(self, sums, *, shells=None, counts=None) -> "MultipoleTrispectrumSums":
        shell_1, shell_2, shell_3, shell_4 = (
            (self.shell_1, self.shell_2, self.shell_3, self.shell_4) if shells is None else shells
        )
        return MultipoleTrispectrumSums(
            *sums,
            basis=self.basis,
            shell_1=shell_1,
            shell_2=shell_2,
            shell_3=shell_3,
            shell_4=shell_4,
            n_quadrilaterals=self.n_quadrilaterals if counts is None else counts,
            grid_spacing=self.grid_spacing,
            real_shape=self.real_shape,
            pair_1=self.pair_1,
            pair_2=self.pair_2,
        )

    def sum_shell_pairs(
        self, groups: Int[Array | np.ndarray, "*shell_axes"] | None = None
    ) -> "MultipoleTrispectrumSums":
        """Add the sums over groups of configurations of shells.

        Sums are added before any ratio is taken, so each configuration counts in
        proportion to its signal.

        **Arguments:**

        - `groups`: one integer label per configuration (the shape of `shell_1`), `0` to
          `G - 1`; configurations with a negative label are left out. `None` adds every one.

        **Returns:** a `MultipoleTrispectrumSums` whose configuration axes are replaced by
        one axis with an entry per group, holding each group's mean shell frequencies; or,
        for `groups=None`, no configuration axes.
        """
        n_pairs = len(self._pair_shape)
        n_axes = len(self.shell_pair_axes)
        # configurations along one axis, after any pair axis: (*pairs, configurations, multipoles)
        flat = [x.reshape(*self._pair_shape, -1, x.shape[-1]) for x in self._sums()]
        shells = [
            None if v is None else jnp.ravel(v)
            for v in (self.shell_1, self.shell_2, self.shell_3, self.shell_4)
        ]
        if groups is None or n_axes == 0:
            return self._rebuild(
                [x.sum(n_pairs) for x in flat],
                shells=tuple(None if v is None else jnp.mean(v) for v in shells),
                counts=None if self.n_quadrilaterals is None else jnp.sum(self.n_quadrilaterals),
            )
        groups = concrete_labels(groups)
        n_groups = int(groups.max()) + 1
        onehot = jnp.asarray(groups[:, None] == np.arange(n_groups)[None], flat[0].dtype)
        counts = jnp.maximum(onehot.sum(0), 1)
        return self._rebuild(
            [jnp.einsum("...cm,cg->...gm", x, onehot, precision=EXACT) for x in flat],
            shells=tuple(
                None if v is None else jnp.matmul(v, onehot, precision=EXACT) / counts
                for v in shells
            ),
            counts=(
                None
                if self.n_quadrilaterals is None
                else jnp.matmul(jnp.ravel(self.n_quadrilaterals), onehot, precision=EXACT)
            ),
        )

    def diagonal(self) -> "MultipoleTrispectrumSums":
        """The configurations on the diagonal: map 2's shells equal to map 1's, the TSC's
        default.

        From sums over many configurations, such as every one in
        `FrequencyGrid.valid_shell_quadruplets`, keeps those with `(k3, k4) = (k1, k2)` (or
        swapped), along one configuration axis. Sums computed on the diagonal are returned
        as they are. Uses concrete shells, so call it outside `jax.jit`.

        **Returns:** a `MultipoleTrispectrumSums` on the diagonal.
        """
        if self.shell_3 is None and self.shell_4 is None:
            return self
        if self.shell_4 is None:
            raise ValueError("With a free fourth leg, the sums have no diagonal.")
        if self.shell_1 is None or self.shell_2 is None:
            raise ValueError(
                "These sums do not record their shells: compute them with an estimator."
            )
        index = jnp.asarray(on_diagonal(self.shell_1, self.shell_2, self.shell_3, self.shell_4))
        n_pairs = len(self._pair_shape)
        flat = [
            jnp.take(x.reshape(*self._pair_shape, -1, x.shape[-1]), index, axis=n_pairs)
            for x in self._sums()
        ]
        return self._rebuild(
            flat,
            shells=(jnp.ravel(self.shell_1)[index], jnp.ravel(self.shell_2)[index], None, None),
            counts=None
            if self.n_quadrilaterals is None
            else jnp.ravel(self.n_quadrilaterals)[index],
        )


@eqx.filter_jit
def multipole_counts(shell_index, weights, shells, positions, *, real_shape, free_fourth):
    """The number of quadrilaterals of each configuration, every K != 0 included: the
    product of the paths to K of map 1's pair and of map 2's. With a free fourth leg, map
    2's paths to K are the frequencies of its first shell, less K itself (p4 = 0)."""
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    unit = jnp.ones(shell_index.shape, weights.dtype)

    def band(shell):
        return jnp.fft.irfftn(jnp.where(shell_index == shell, unit, 0.0), s=real_shape, axes=axes)

    bands = jax.lax.map(band, shells)
    sizes = jax.lax.map(
        lambda shell: jnp.sum(jnp.where(shell_index == shell, weights, 0.0)), shells
    )

    def paths(a, b):
        return n_points * jnp.fft.rfftn(bands[a] * bands[b], axes=axes).real

    def one(pos):
        first = paths(pos[0], pos[1])
        if free_fourth:
            second = sizes[pos[2]] - (shell_index == shells[pos[2]]).astype(weights.dtype)
        else:
            second = paths(pos[2], pos[3])
        return jnp.round(jnp.sum(weights * first * second))

    return jax.lax.map(one, positions)


def on_diagonal(shell_1, shell_2, shell_3, shell_4):
    """Indices, over the flattened configurations, of those with map 2 on map 1's shells,
    (k3, k4) = (k1, k2) or swapped."""
    s1, s2, s3, s4 = (np.ravel(np.asarray(x)) for x in (shell_1, shell_2, shell_3, shell_4))
    keep = (np.isclose(s3, s1) & np.isclose(s4, s2)) | (np.isclose(s3, s2) & np.isclose(s4, s1))
    if not keep.any():
        raise ValueError("No configuration lies on the diagonal, (k3, k4) = (k1, k2).")
    return np.flatnonzero(keep)


def _multipole_order(multipole: tuple) -> int:
    """The highest order of harmonic a multipole needs: max l in 3D, max |m| in 2D."""
    return max(abs(int(c)) for c in multipole[:3])


def _harmonic_components(frequencies, degrees):
    """The real harmonics of the given degrees, stacked over a single component index
    n = (l, m): shape (sum of 2l + 1, *grid), plus the degree of each component. Only the
    requested degrees: fewer components, less memory and work."""
    directions = unit_directions(frequencies)
    stack = jnp.concatenate([real_spherical_harmonics(l, directions) for l in degrees])
    orders = np.concatenate([[l] * (2 * l + 1) for l in degrees])
    return stack, orders


def _multipole_tables(multipole_list, orders):
    """Coupling coefficients of every multipole embedded in the full component space,
    (n_multipoles, n, n, n), and per multipole the phase factor c(l1) c(l2) conj(c(l3)),
    with c(l) = -i for odd l, reduced to the real factor that multiplies the reported
    part (real part for even multipoles, imaginary part for odd ones)."""
    n = len(orders)
    starts = {l: int(np.argmax(orders == l)) for l in set(orders.tolist())}
    table = np.zeros((len(multipole_list), n, n, n))
    factor = np.zeros(len(multipole_list))
    for i, multipole in enumerate(multipole_list):
        if multipole[0] == "L":  # rotating: the two-step real coupling (tripolar harmonics)
            _, (l1, l2, l3), l12, L, m = multipole
            first = rotation_coupling(l1, l2, l12).reshape(2 * l1 + 1, 2 * l2 + 1, 2 * l12 + 1)
            second = rotation_coupling(l12, l3, L)[:, m + L].reshape(2 * l12 + 1, 2 * l3 + 1)
            G = (4 * np.pi) ** 1.5 * np.einsum("ijk,kl->ijl", first, second)
            odd = (l1 + l2 + l3) % 2 == 1
        else:
            l1, l2, l3 = multipole
            G = coupling(multipole)
            odd = is_parity_odd(multipole)
        table[
            i,
            starts[l1] : starts[l1] + 2 * l1 + 1,
            starts[l2] : starts[l2] + 2 * l2 + 1,
            starts[l3] : starts[l3] + 2 * l3 + 1,
        ] = G
        c = lambda l: -1j if l % 2 else 1.0
        phase = c(l1) * c(l2) * np.conj(c(l3))
        factor[i] = phase.imag if odd else phase.real
    return table, factor


def _three_shell_band_maker(fields_2, power_2, shell_index, nonzero, real_shape, full):
    """A function giving one shell's band-passed unit field, map 2 and map 2's power spectrum,
    (3, *real), built when needed. The free fourth leg is shell -1, whose band is the whole map.
    `full`: the full FFT grid (2D), else the rfft half grid."""
    stack = jnp.stack([jnp.ones_like(power_2), fields_2, power_2]).astype(fields_2.dtype)

    def bands(shell):
        on = jnp.where(shell < 0, nonzero, shell_index == shell)
        values = jnp.where(on[None], stack, 0.0)
        if full:
            return jnp.fft.ifftn(values, axes=(-2, -1))
        return jnp.fft.irfftn(values, s=real_shape, axes=tuple(range(-len(real_shape), 0)))

    return bands


def _three_shell_self(bands_l, bands_free, weights, nonzero, n_points, overlap):
    """Map 2's monopole self sum and its disconnected part for one shell l: the pair map of its
    shell-l band and the whole map, over every K != 0 (each map is normalized by its own
    pair-map power). Three products in one batched FFT. `overlap(w)` gives the p3 = p4 term."""
    n_dims = bands_l.ndim - 1
    axes = tuple(range(-n_dims, 0))
    products = jnp.stack(
        [
            bands_l[1] * bands_free[1],  # map 2's pair map
            bands_l[2] * bands_free[2],  # pairing A, (p3', p4') = (p3, p4)
            bands_l[2] * bands_l[2],  # pairing B, (p4, p3): p4 on shell l
        ]
    )
    transforms = (
        jnp.fft.fftn(products, axes=axes)
        if weights is None
        else jnp.fft.rfftn(products.real, axes=axes)
    )
    real = jnp.real(transforms[0]).dtype
    w = jnp.where(nonzero, 1.0 if weights is None else weights, 0.0).astype(real)
    self_sum = jnp.sum(w * jnp.abs(transforms[0]) ** 2)
    pairings = (transforms[1].real + transforms[2].real) / n_points
    disconnected = jnp.sum(w * pairings) - overlap(w) / n_points**2
    return self_sum, disconnected


@eqx.filter_jit
def _compute_coefficients(
    fields,
    spectra,
    harmonics,
    odd_component,
    shell_index,
    weights,
    shells,
    positions,
    table,
    factor,
    parity_odd,
    half_index,
    half_even,
    *,
    real_shape,
    shell_batch_size,
    has_all=False,
    repeat_legs=False,
    free_fourth=False,
    three_shell_plan=None,
    harmonic_batch_size=None,
    kernels,
    monopole_index=-1,
    layout,
):
    """Every coefficient for every pair of shells, as one compiled program.

    A shell of -1 stands for every nonzero frequency: the unbinned fourth leg of the
    three-shell form. With it, map 2's self sums are computed for the monopole only, over
    every K its own pair map reaches; its other self multipoles are `nan`.

    `fields` stacks the inputs and `spectra` their cross-powers C_ij = F_i F_j*; `layout`
    (from `_disconnected_layout`) says which input fills each leg of each sum, and which
    spectra and products of spectra each disconnected part reads.
    Returns (n_pairs, 6, n_multipoles): cross, self 1, self 2, then their disconnected parts.
    """
    legs, disconnected_index, product_keys, _ = layout
    real = jnp.real(fields).dtype  # constants follow the data's precision
    spectra, weights = spectra.astype(fields.dtype), weights.astype(real)
    harmonics, table, factor = harmonics.astype(real), table.astype(real), factor.astype(real)
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    # Odd components are odd in direction, so F Y is anti-Hermitian; transforming
    # i F Y gives a real map h, with the filtered map g = -i h.
    lift = jnp.where(odd_component, 1j, 1.0).reshape(-1, *([1] * len(real_shape)))
    y00 = 0.5 / math.sqrt(math.pi)  # the constant l = 0 harmonic

    # 1. For each distinct shell: all harmonic-weighted maps of both inputs in one
    #    batched inverse FFT, and the shell sums the disconnected terms need.
    nonzero = jnp.ones(shell_index.shape, bool).at[(0,) * len(real_shape)].set(False)
    products = jnp.stack(
        [spectra[a] * (jnp.conjugate(spectra[b]) if c else spectra[b]) for a, b, c in product_keys]
    )

    def per_shell(shell):
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        # Shell sums over the full grid: sum mult Re(C) w for even w, i sum mult Im(C) w
        # for odd w, for w = Y_a (single) and w = Y_a Y_c (pairs).
        w = jnp.where(on_shell & (shell >= 0), weights, 0.0)
        flat_y = harmonics.reshape(harmonics.shape[0], -1)
        re = (w * spectra.real).reshape(spectra.shape[0], -1)
        im = (w * spectra.imag).reshape(spectra.shape[0], -1)
        single = jnp.where(
            odd_component,
            1j * jnp.matmul(im, flat_y.T, precision=EXACT),
            jnp.matmul(re, flat_y.T, precision=EXACT) + 0j,
        )
        pair_odd = odd_component[:, None] ^ odd_component[None, :]

        def pair_sums(values):  # sum_g v_s Y_a Y_c, without an (a, c, g) intermediate
            return jax.lax.map(
                lambda v: jnp.matmul(flat_y * v[None], flat_y.T, precision=EXACT), values
            )

        re_pair, im_pair = pair_sums(re), pair_sums(im)
        pair = jnp.where(pair_odd, 1j * im_pair, re_pair + 0j)
        # Triple-harmonic sums of products of spectra, for the K = 0 terms (C13 C24*) and
        # the equal-shell terms both pairings share (C13 C24, p1 = p2); every product is
        # Hermitian, so the same real or imaginary part rule applies.
        triple_odd = odd_component[:, None, None] ^ pair_odd[None]
        v = (w * products).reshape(products.shape[0], -1)

        def cube(values):  # sum_g v_s Y_a Y_b Y_c, a chunk of the grid at a time
            return jax.lax.map(
                lambda v: contract_legs(flat_y, flat_y, flat_y * v[None], None, kernels), values
            )

        triples = jnp.where(triple_odd, 1j * cube(v.imag), cube(v.real) + 0j)
        return single, pair, triples

    single, pair, triples = jax.lax.map(per_shell, shells, batch_size=shell_batch_size)

    def shell_maps(shell):  # both inputs' harmonic band maps on one shell, built when needed
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        weighted = jnp.where(on_shell, fields[:, None] * harmonics[None] * lift[None], 0.0)
        return jnp.fft.irfftn(weighted, s=real_shape, axes=axes)  # (2, n, *real)

    free_maps = shell_maps(jnp.asarray(-1)) if free_fourth else None  # every nonzero frequency

    # With `harmonic_batch_size`, each leg's maps are built a group of harmonics at a time and
    # contracted block by block: memory holds three groups' maps, not every harmonic's.
    n_components = harmonics.shape[0]
    group = harmonic_batch_size or n_components
    n_groups = -(-n_components // group)
    padding = ((0, n_groups * group - n_components),) + ((0, 0),) * len(real_shape)
    grouped_harmonics = jnp.pad(harmonics, padding)  # zero harmonics contribute nothing
    grouped_lift = jnp.pad(lift, padding)

    def leg(f, shell, index):  # input f's maps for one group of harmonics, (group, *grid)
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        h = jax.lax.dynamic_slice_in_dim(grouped_harmonics, index * group, group)
        lifted = jax.lax.dynamic_slice_in_dim(grouped_lift, index * group, group)
        return jnp.fft.irfftn(
            jnp.where(on_shell, fields[f][None] * h * lifted, 0.0), s=real_shape, axes=axes
        )

    def component(f, shell, a):  # input f's map for one harmonic
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        return jnp.fft.irfftn(
            jnp.where(on_shell, fields[f] * harmonics[a] * lift[a], 0.0), s=real_shape, axes=axes
        )

    def grouped_contract(fs, leg_shells):
        f1, f2, f3, f4 = fs
        s1, s2, s3, s4 = leg_shells
        fourth = component(f4, s4, 0) / y00
        groups = jnp.arange(n_groups)

        @jax.checkpoint  # each group's maps are rebuilt for gradients, never stored
        def over_a(index_a):
            a = leg(f1, s1, index_a)

            @jax.checkpoint
            def over_b(index_b):
                b = leg(f2, s2, index_b)

                @jax.checkpoint
                def over_c(index_c):
                    return contract_legs(
                        a, b, leg(f3, s3, index_c) * fourth[None], n_points, kernels
                    )

                return jax.lax.map(over_c, groups)

            return jax.lax.map(over_b, groups)

        blocks = jax.lax.map(over_a, groups)  # (groups, groups, groups, group, group, group)
        size = n_groups * group
        table = blocks.transpose(0, 3, 1, 4, 2, 5).reshape(size, size, size)
        return table[:n_components, :n_components, :n_components]

    reflect = jnp.where(odd_component, -1.0, 1.0)  # Y(-p) = (-1)^l Y(p)

    # 2. For each pair of shells: contract the maps into T[a, b, c] for every combination
    #    of harmonic components, then read every multipole off with its coupling table.
    three_self = None
    if has_all:
        from .trispectrum import equal_shell_overlap

        power_2 = jnp.abs(fields[1]) ** 2
        band_maps = _three_shell_band_maker(
            fields[1], power_2, shell_index, nonzero, real_shape, full=False
        )
        free_bands = band_maps(jnp.asarray(-1))

        @jax.checkpoint
        def per_k3(shell):  # map 2's self sums for one shell k3, over every K: once per shell
            on = equal_shell_overlap(
                power_2, shell, shell_index, half_index, half_even, len(real_shape)
            )
            return _three_shell_self(
                band_maps(shell),
                free_bands,
                weights,
                nonzero,
                float(math.prod(real_shape)),
                lambda w: jnp.sum(w * on[0].real),
            )

        three_self = jax.lax.map(per_k3, shells, batch_size=shell_batch_size)

    pre_cross = pre_self = None
    if free_fourth and three_shell_plan is not None:
        # The three-shell form, pair by pair: with the fourth leg the whole map, sum_x h1a h2b
        # h3c f4 = sum_x [h1a h2b f4](x) h3c(x), by Parseval a sum over p3 of FFT[h1a h2b f4]
        # against map 2's harmonic spectra: one FFT per pair of shells and (a, b), every k3 at
        # once through sums over the shell of p3.
        assert free_maps is not None
        pair_list, pair_index, n_bins = three_shell_plan
        f1, f2, f3, f4 = legs[0]
        g1, g2, g3, g4 = legs[1]
        n = harmonics.shape[0]
        multiplicity = (
            make_mode_weights(shell_index.shape, real_shape).at[(0,) * len(real_shape)].set(1.0)
        )
        segment = jnp.clip(shell_index, 0, n_bins).ravel()

        def binned(values):  # (..., *rfft) -> (..., n_bins): sums over each shell of p
            flat = (values * multiplicity).reshape(*values.shape[: values.ndim - len(axes)], -1)
            return (
                jnp.moveaxis(binned_sum(segment, jnp.moveaxis(flat, -1, 0), n_bins), 0, -1)
                / n_points
            )

        third = jnp.fft.irfftn(fields[f3][None] * harmonics * lift, s=real_shape, axes=axes)
        third = jnp.fft.rfftn(third, axes=axes)  # map 2's harmonic spectra, every shell at once
        fourth = free_maps[f4, 0] / y00
        third_fourth = binned((third * jnp.conjugate(jnp.fft.rfftn(fourth, axes=axes))).real)

        @jax.checkpoint  # gradients recompute each pair of shells: memory stays flat
        def pair_stage(pair):
            shell_i, shell_j = shells[pair[0]], shells[pair[1]]
            if harmonic_batch_size is not None:  # map 1's self sum, and products, by harmonic
                t_self = grouped_contract((g1, g2, g3, g4), (shell_i, shell_j, shell_i, shell_j))

                def product_of(a, b):
                    return component(f1, shell_i, a) * component(f2, shell_j, b)
            else:
                maps_i, maps_j = shell_maps(shell_i), shell_maps(shell_j)
                fourth_leg = maps_i[g3] * (maps_j[g4, 0] / y00)[None]  # map 1's self sum
                t_self = contract_legs(maps_i[g1], maps_j[g2], fourth_leg, n_points, kernels)

                def product_of(a, b):
                    return maps_i[f1][a] * maps_j[f2][b]

            def per_component_pair(index):
                a, b = index // n, index % n
                product = product_of(a, b)
                transform = jnp.fft.rfftn(product * fourth, axes=axes)
                return binned((transform[None] * jnp.conjugate(third)).real), product.sum()

            first, pair_sum = jax.lax.map(per_component_pair, jnp.arange(n * n))  # (n n, n, bins)
            t_cross = first - pair_sum[:, None, None] * third_fourth[None] / n_points
            t_cross = t_cross.reshape(n, n, n, n_bins)
            cross = n_points * factor * jnp.einsum("kabc,abcs->sk", table, t_cross, precision=EXACT)
            return cross, n_points * factor * jnp.einsum(
                "kabc,abc->k", table, t_self, precision=EXACT
            )

        pair_cross, pair_self = jax.lax.map(
            pair_stage, jnp.asarray(pair_list), batch_size=shell_batch_size
        )
        index = jnp.asarray(pair_index)
        pre_cross = pair_cross[index, shells[positions[:, 2]]]  # each configuration's k3
        pre_self = pair_self[index]

    @jax.checkpoint  # gradients recompute each configuration: memory stays flat
    def per_pair(position, pre_cross=None, pre_self=None):
        i, j, l, m = position[0], position[1], position[2], position[3]
        leg_shells = (shells[i], shells[j], shells[l], shells[m])
        if harmonic_batch_size is not None:
            maps = None  # built a group of harmonics at a time, in grouped_contract
        elif repeat_legs:  # on the diagonal, legs 3 and 4 lie on legs 1 and 2's shells
            first, second = shell_maps(shells[i]), shell_maps(shells[j])
            maps = (first, second, first, second)  # indexed, never copied
        elif free_fourth and pre_cross is not None:
            maps = None  # the pair stage has done the contractions
        elif free_fourth:  # the fourth leg is the whole map, built once above
            assert free_maps is not None
            maps = (shell_maps(shells[i]), shell_maps(shells[j]), shell_maps(shells[l]), free_maps)
        else:
            maps = tuple(shell_maps(shells[s]) for s in (i, j, l, m))  # its legs' shells

        def contract(fs, s1, s2, s3, s4):
            f1, f2, f3, f4 = fs
            # sum_x h_{f1,s1}[a] h_{f2,s2}[b] h_{f3,s3}[c] f_{f4,s4} over the box, without
            # K = 0: by Parseval, its term is (sum_x legs 1 and 2)(sum_x legs 3 and 4) / N
            if harmonic_batch_size is not None:
                T = grouped_contract(fs, tuple(leg_shells[s] for s in (s1, s2, s3, s4)))
            else:
                assert maps is not None  # not called when the pair stage has done the work
                legs_3_4 = maps[s3][f3] * (maps[s4][f4, 0] / y00)[None]
                T = contract_legs(maps[s1][f1], maps[s2][f2], legs_3_4, n_points, kernels)
            return n_points * factor * jnp.einsum("kabc,abc->k", table, T, precision=EXACT)

        if pre_cross is not None:  # the three-shell form: from the pair stage
            assert pre_self is not None
            raw = jnp.stack([pre_cross, pre_self, jnp.full_like(pre_cross, jnp.nan)])
        else:
            raw = jnp.stack(
                [
                    contract(legs[0], 0, 1, 2, 3),
                    contract(legs[1], 0, 1, 0, 1),
                    contract(legs[2], 2, 3, 2, 3),
                ]
            )

        def disconnected(k, s1, s2, s3, s4):
            # Pairing A, (p3, p4) = (p1, p2): [sum_p1 C13 Y_a Y_c] [sum_p2 C24 Y_b].
            # Pairing B, (p3, p4) = (p2, p1): [sum_p1 C14 Y_a] [sum_p2 C23 Y_b Y_c].
            # With every shell equal, both hold for p1 = p2, counted once. With k1 = k2,
            # each pairing also reaches K = 0 (p2 = -p1), which is left out.
            # an unbinned fourth leg (shell -1) matches any shell
            fourth_free = shells[s4] < 0
            pairing_a = ((s3 == s1) & ((s4 == s2) | fourth_free)).astype(factor.dtype)
            pairing_b = ((s3 == s2) & ((s4 == s1) | fourth_free)).astype(factor.dtype)
            reaches_zero = (s1 == s2).astype(factor.dtype)
            a1, a2, b1, b2, z_a, z_b, both = disconnected_index[k]
            d_a = jnp.einsum("kabc,ac,b->k", table, pair[s1][a1], single[s2][a2], precision=EXACT)
            d_b = jnp.einsum("kabc,a,bc->k", table, single[s1][b1], pair[s2][b2], precision=EXACT)
            zero_a = jnp.einsum("kabc,abc,b->k", table, triples[s1][z_a], reflect, precision=EXACT)
            zero_b = jnp.einsum(
                "kabc,abc,b,c->k", table, triples[s1][z_b], reflect, reflect, precision=EXACT
            )
            overlap = jnp.einsum("kabc,abc->k", table, triples[s1][both], precision=EXACT)
            d = (
                pairing_a * (d_a - reaches_zero * zero_a)
                + pairing_b * (d_b - reaches_zero * zero_b)
                - pairing_a * pairing_b * overlap
            ) / n_points**2
            return jnp.where(parity_odd, d.imag, d.real)

        disconnected_parts = jnp.stack(
            [disconnected(0, i, j, l, m), disconnected(1, i, j, i, j), disconnected(2, l, m, l, m)]
        )
        if has_all:
            # Three-shell form: map 2's pair map is its shell-k3 band times the whole map; its
            # self sums run over every K, once per shell (above), for the monopole only.
            assert three_self is not None
            self_2, disconnected_2 = three_self[0][l], three_self[1][l]
            free = shells[m] < 0
            undefined = jnp.full(raw.shape[-1], jnp.nan, raw.dtype)
            raw = raw.at[2].set(jnp.where(free, undefined.at[monopole_index].set(self_2), raw[2]))
            disconnected_parts = disconnected_parts.at[2].set(
                jnp.where(
                    free, undefined.at[monopole_index].set(disconnected_2), disconnected_parts[2]
                )
            )
        return jnp.concatenate([raw, disconnected_parts])

    if pre_cross is not None:
        return jax.lax.map(
            lambda x: per_pair(*x), (positions, pre_cross, pre_self), batch_size=shell_batch_size
        )
    return jax.lax.map(per_pair, positions, batch_size=shell_batch_size)


@eqx.filter_jit
def _compute_coefficients_2d(
    fourier_images,
    harmonics,
    shell_index,
    shells,
    positions,
    first_index,
    second_index,
    third_index,
    disconnected_first,
    disconnected_second,
    swapped_first,
    swapped_second,
    sign_m1,
    sign_m2,
    scale,
    is_sine,
    *,
    real_shape,
    shell_batch_size,
    has_all=False,
    repeat_legs=False,
    free_fourth=False,
    three_shell_plan=None,
    harmonic_batch_size=None,
    kernels,
    monopole_index=-1,
    rotating=None,
    layout,
):
    """2D: every coefficient for every pair of shells, as one compiled program.

    `fourier_images` stacks the two `rfftn` images; `harmonics` holds exp(i m theta)
    on the full FFT grid for m = -L, ..., L. A quadrilateral's weight is
    exp(i (m1 theta_1 + m2 theta_2 + m3 theta_3)); its real and imaginary parts are the
    cosine and sine multipoles. `layout` is as in 3D. Returns (n_pairs, 6, n_multipoles).
    """
    legs, disconnected_index, product_keys, spectrum_keys = layout
    complex_dtype = jnp.result_type(fourier_images, jnp.complex64)  # constants follow data
    real = jnp.real(fourier_images).dtype
    harmonics, scale = harmonics.astype(complex_dtype), scale.astype(real)
    sign_m1, sign_m2 = sign_m1.astype(real), sign_m2.astype(real)
    n_pixels = float(math.prod(real_shape))
    axes = (-2, -1)
    # Full complex spectra: the weights exp(i m theta) are not Hermitian, so the
    # filtered maps are complex and the half grid of `rfftn` is not enough.
    full = jnp.fft.fftn(jnp.fft.irfftn(fourier_images, s=real_shape, axes=axes), axes=axes)
    spectra = jnp.stack([full[a] * jnp.conjugate(full[b]) for a, b in spectrum_keys])
    products = jnp.stack(
        [spectra[a] * (jnp.conjugate(spectra[b]) if c else spectra[b]) for a, b, c in product_keys]
    )
    zero_order = harmonics.shape[0] // 2
    nonzero = jnp.ones(shell_index.shape, bool).at[0, 0].set(False)

    def per_shell(shell):
        # a shell of -1 stands for every nonzero frequency: a free fourth leg
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        # sum over the shell of C(p) exp(i m theta), for each spectrum and order
        sums = jnp.einsum(
            "sxy,mxy->sm", jnp.where(on_shell, spectra, 0.0), harmonics, precision=EXACT
        )
        # sums of products of spectra: the K = 0 terms (C13 C24*) and, for equal shells,
        # the terms both pairings share (C13 C24, p1 = p2)
        product_sums = jnp.sum(jnp.where(on_shell, products, 0.0), axis=(-2, -1))
        if rotating is None:
            return sums, product_sums, None
        # rotating multipoles: sums at the orders their disconnected parts read
        wide = rotating[0].astype(complex_dtype)
        on = jnp.where(on_shell, 1.0, 0.0)
        extended = (
            jnp.einsum("sxy,mxy->sm", on * spectra, wide, precision=EXACT),
            jnp.einsum("sxy,mxy->sm", on * products, wide, precision=EXACT),
        )
        return sums, product_sums, extended

    sums, product_sums, extended = jax.lax.map(per_shell, shells, batch_size=shell_batch_size)

    def shell_maps(shell):  # both inputs' harmonic band maps on one shell, built when needed
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        return jnp.fft.ifftn(jnp.where(on_shell, full[:, None] * harmonics[None], 0.0), axes=axes)

    free_maps = shell_maps(jnp.asarray(-1)) if free_fourth else None  # every nonzero frequency

    # With `harmonic_batch_size`, each leg's maps are built a group of harmonics at a time and
    # contracted block by block: memory holds three groups' maps, not every harmonic's.
    n_components = harmonics.shape[0]
    group = harmonic_batch_size or n_components
    n_groups = -(-n_components // group)
    padding = ((0, n_groups * group - n_components),) + ((0, 0),) * len(real_shape)
    grouped_harmonics = jnp.pad(harmonics, padding)  # zero harmonics contribute nothing

    def leg(f, shell, index):  # input f's maps for one group of harmonics, (group, *grid)
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        h = jax.lax.dynamic_slice_in_dim(grouped_harmonics, index * group, group)
        return jnp.fft.ifftn(jnp.where(on_shell, full[f][None] * h, 0.0), axes=axes)

    def component(f, shell, a):  # input f's map for one harmonic
        on_shell = jnp.where(shell < 0, nonzero, shell_index == shell)
        return jnp.fft.ifftn(jnp.where(on_shell, full[f] * harmonics[a], 0.0), axes=axes)

    def grouped_contract(fs, leg_shells):
        f1, f2, f3, f4 = fs
        s1, s2, s3, s4 = leg_shells
        fourth = component(f4, s4, zero_order)
        groups = jnp.arange(n_groups)

        @jax.checkpoint  # each group's maps are rebuilt for gradients, never stored
        def over_a(index_a):
            a = leg(f1, s1, index_a)

            @jax.checkpoint
            def over_b(index_b):
                b = leg(f2, s2, index_b)

                @jax.checkpoint
                def over_c(index_c):
                    return contract_legs(
                        a,
                        b,
                        jnp.conjugate(leg(f3, s3, index_c)) * jnp.conjugate(fourth)[None],
                        n_pixels,
                        kernels,
                    )

                return jax.lax.map(over_c, groups)

            return jax.lax.map(over_b, groups)

        blocks = jax.lax.map(over_a, groups)  # (groups, groups, groups, group, group, group)
        size = n_groups * group
        table = blocks.transpose(0, 3, 1, 4, 2, 5).reshape(size, size, size)
        return table[:n_components, :n_components, :n_components]

    table = None
    if rotating is not None:  # the rotating tables' factors follow the data's precision
        table = {
            key: value.astype(real) if key in ("scale", "sign_a", "sign_b") else value
            for key, value in rotating[1].items()
        }

    three_self = None
    if has_all:
        power_2 = jnp.abs(full[1]) ** 2
        band_maps = _three_shell_band_maker(
            full[1], power_2, shell_index, nonzero, real_shape, full=True
        )
        free_bands = band_maps(jnp.asarray(-1))
        rows, cols = jnp.meshgrid(*(jnp.arange(n) for n in real_shape), indexing="ij")
        doubled = ((2 * rows) % real_shape[0], (2 * cols) % real_shape[1])

        @jax.checkpoint
        def per_k3(shell):  # p3 = p4 = p on shell k3, with K = 2p: both pairings count it once
            on = jnp.where(shell_index == shell, power_2**2, 0.0)
            return _three_shell_self(
                band_maps(shell),
                free_bands,
                None,
                nonzero,
                float(math.prod(real_shape)),
                lambda w: jnp.sum(on * w[doubled]),
            )

        three_self = jax.lax.map(per_k3, shells, batch_size=shell_batch_size)

    pre_cross = pre_self = None
    if free_fourth and three_shell_plan is not None:
        # The three-shell form, pair by pair (as in 3D): sum_x g1a g2b conj(g3c) conj(f4) is, by
        # Parseval on the full grid, a sum over p3 of FFT[g1a g2b conj(f4)] against conj of map
        # 2's harmonic spectra: one FFT per pair of shells and (a, b), every k3 at once.
        assert free_maps is not None
        pair_list, pair_index, n_bins = three_shell_plan
        f1, f2, f3, f4 = legs[0]
        g1, g2, g3, g4 = legs[1]
        n = harmonics.shape[0]
        segment = jnp.clip(shell_index, 0, n_bins).ravel()

        def binned(values):  # (..., *shape) -> (..., n_bins): sums over each shell of p
            flat = values.reshape(*values.shape[: values.ndim - len(axes)], -1)
            return (
                jnp.moveaxis(binned_sum(segment, jnp.moveaxis(flat, -1, 0), n_bins), 0, -1)
                / n_pixels
            )

        def readout(t):  # (n, n, n, bins) -> (bins, multipoles), as `contract` reads T
            z = n_pixels * scale[:, None] * t[first_index, second_index, third_index]
            values = jnp.where(is_sine[:, None], z.imag, z.real)
            if table is not None:
                r = (
                    n_pixels
                    * table["scale"][:, None]
                    * t[table["first"], table["second"], table["third"]]
                )
                rotating = jnp.where(table["imaginary"][:, None], r.imag, r.real)
                values = jnp.concatenate([values, rotating])
            return values.T

        third = full[f3][None] * harmonics  # map 2's harmonic spectra, every shell at once
        fourth = free_maps[f4, zero_order]
        third_fourth = jnp.conjugate(
            binned(third * jnp.conjugate(jnp.fft.fftn(jnp.conjugate(fourth), axes=axes)))
        )

        @jax.checkpoint  # gradients recompute each pair of shells: memory stays flat
        def pair_stage(pair):
            shell_i, shell_j = shells[pair[0]], shells[pair[1]]
            if harmonic_batch_size is not None:  # map 1's self sum, and products, by harmonic
                t_self = grouped_contract((g1, g2, g3, g4), (shell_i, shell_j, shell_i, shell_j))

                def product_of(a, b):
                    return component(f1, shell_i, a) * component(f2, shell_j, b)
            else:
                maps_i, maps_j = shell_maps(shell_i), shell_maps(shell_j)
                fourth_leg = jnp.conjugate(maps_i[g3]) * jnp.conjugate(maps_j[g4, zero_order])[None]
                t_self = contract_legs(maps_i[g1], maps_j[g2], fourth_leg, n_pixels, kernels)

                def product_of(a, b):
                    return maps_i[f1][a] * maps_j[f2][b]

            def per_component_pair(index):
                a, b = index // n, index % n
                product = product_of(a, b)
                transform = jnp.fft.fftn(product * jnp.conjugate(fourth), axes=axes)
                return binned(transform[None] * jnp.conjugate(third)), product.sum()

            first, pair_sum = jax.lax.map(per_component_pair, jnp.arange(n * n))
            t_cross = first - pair_sum[:, None, None] * third_fourth[None] / n_pixels
            return readout(t_cross.reshape(n, n, n, n_bins)), readout(t_self[..., None])[0]

        pair_cross, pair_self = jax.lax.map(
            pair_stage, jnp.asarray(pair_list), batch_size=shell_batch_size
        )
        index = jnp.asarray(pair_index)
        pre_cross = pair_cross[index, shells[positions[:, 2]]]  # each configuration's k3
        pre_self = pair_self[index]

    @jax.checkpoint  # gradients recompute each configuration: memory stays flat
    def per_pair(position, pre_cross=None, pre_self=None):
        i, j, l, m = position[0], position[1], position[2], position[3]
        leg_shells = (shells[i], shells[j], shells[l], shells[m])
        if harmonic_batch_size is not None:
            maps = None  # built a group of harmonics at a time, in grouped_contract
        elif repeat_legs:  # on the diagonal, legs 3 and 4 lie on legs 1 and 2's shells
            first, second = shell_maps(shells[i]), shell_maps(shells[j])
            maps = (first, second, first, second)  # indexed, never copied
        elif free_fourth and pre_cross is not None:
            maps = None  # the pair stage has done the contractions
        elif free_fourth:  # the fourth leg is the whole map, built once above
            assert free_maps is not None
            maps = (shell_maps(shells[i]), shell_maps(shells[j]), shell_maps(shells[l]), free_maps)
        else:
            maps = tuple(shell_maps(shells[s]) for s in (i, j, l, m))  # its legs' shells

        def contract(fs, s1, s2, s3, s4):
            f1, f2, f3, f4 = fs
            # T[a, b, c] = sum_x g_{f1,s1,a} g_{f2,s2,b} conj(g_{f3,s3,c}) conj(f_{f4,s4}),
            # without K = 0, whose term is (sum_x legs 1 and 2)(sum_x legs 3 and 4) / N
            if harmonic_batch_size is not None:
                T = grouped_contract(fs, tuple(leg_shells[s] for s in (s1, s2, s3, s4)))
            else:
                assert maps is not None  # not called when the pair stage has done the work
                legs_3_4 = (
                    jnp.conjugate(maps[s3][f3]) * jnp.conjugate(maps[s4][f4, zero_order])[None]
                )
                T = contract_legs(maps[s1][f1], maps[s2][f2], legs_3_4, n_pixels, kernels)
            z = n_pixels * scale * T[first_index, second_index, third_index]
            values = jnp.where(is_sine, z.imag, z.real)
            if table is None:
                return values
            r = n_pixels * table["scale"] * T[table["first"], table["second"], table["third"]]
            return jnp.concatenate([values, jnp.where(table["imaginary"], r.imag, r.real)])

        if pre_cross is not None:  # the three-shell form: from the pair stage
            assert pre_self is not None
            raw = jnp.stack([pre_cross, pre_self, jnp.full_like(pre_cross, jnp.nan)])
        else:
            raw = jnp.stack(
                [
                    contract(legs[0], 0, 1, 2, 3),
                    contract(legs[1], 0, 1, 0, 1),
                    contract(legs[2], 2, 3, 2, 3),
                ]
            )

        def disconnected(k, s1, s2, s3, s4):
            # Pairing A (p3 = p1, p4 = p2): phase m2 (theta_2 - theta_1). Pairing B
            # (p3 = p2, p4 = p1): phase m1 (theta_1 - theta_2). Both hold for p1 = p2 when
            # every shell is equal (phase 0, counted once); with k1 = k2, each also reaches
            # K = 0 (theta_2 = theta_1 + pi), which is left out.
            # a free fourth leg (shell -1) matches any shell
            fourth_free = shells[s4] < 0
            pairing_a = ((s3 == s1) & ((s4 == s2) | fourth_free)).astype(scale.dtype)
            pairing_b = ((s3 == s2) & ((s4 == s1) | fourth_free)).astype(scale.dtype)
            reaches_zero = (s1 == s2).astype(scale.dtype)
            a1, a2, b1, b2, z_a, z_b, both = disconnected_index[k]
            d_a = sums[s1][a1, disconnected_first] * sums[s2][a2, disconnected_second]
            d_b = sums[s1][b1, swapped_first] * sums[s2][b2, swapped_second]
            d = (
                (
                    pairing_a * (d_a - reaches_zero * sign_m2 * product_sums[s1][z_a])
                    + pairing_b * (d_b - reaches_zero * sign_m1 * product_sums[s1][z_b])
                    - pairing_a * pairing_b * product_sums[s1][both]
                )
                * scale
                / n_pixels**2
            )
            values = jnp.where(is_sine, d.imag, d.real)
            if table is None:
                return values
            wide, wide_products = extended[0], extended[1][s1]
            d_a = wide[s1][a1][table["a_first"]] * wide[s2][a2][table["a_second"]]
            d_b = wide[s1][b1][table["b_first"]] * wide[s2][b2][table["b_second"]]
            total = table["total"]
            r = (
                (
                    pairing_a * (d_a - reaches_zero * table["sign_a"] * wide_products[z_a][total])
                    + pairing_b * (d_b - reaches_zero * table["sign_b"] * wide_products[z_b][total])
                    - pairing_a * pairing_b * wide_products[both][total]
                )
                * table["scale"]
                / n_pixels**2
            )
            return jnp.concatenate([values, jnp.where(table["imaginary"], r.imag, r.real)])

        disconnected_parts = jnp.stack(
            [disconnected(0, i, j, l, m), disconnected(1, i, j, i, j), disconnected(2, l, m, l, m)]
        )
        if has_all:
            # as in 3D: map 2's monopole self sums over every K, once per shell; others nan
            assert three_self is not None
            self_2, disconnected_2 = three_self[0][l], three_self[1][l]
            free = shells[m] < 0
            undefined = jnp.full(raw.shape[-1], jnp.nan, raw.dtype)
            raw = raw.at[2].set(jnp.where(free, undefined.at[monopole_index].set(self_2), raw[2]))
            disconnected_parts = disconnected_parts.at[2].set(
                jnp.where(
                    free, undefined.at[monopole_index].set(disconnected_2), disconnected_parts[2]
                )
            )
        return jnp.concatenate([raw, disconnected_parts])

    if pre_cross is not None:
        items = (positions, pre_cross, pre_self)
        return jax.lax.map(lambda x: per_pair(*x), items, batch_size=shell_batch_size)
    return jax.lax.map(per_pair, positions, batch_size=shell_batch_size)


def _two_dimensional_inputs(real_shape, degrees, multipole_list):
    """Harmonics exp(i m theta) on the full FFT grid for the orders m = +-l of the requested
    degrees only, and per-multipole index tables (orders looked up, not offset)."""
    # full-grid arrays with JAX, from index ranges: generated in the program, not captured
    ky, kx = jnp.meshgrid(
        jnp.fft.fftfreq(real_shape[0]), jnp.fft.fftfreq(real_shape[1]), indexing="ij"
    )
    theta = jnp.arctan2(ky, kx)
    order_list = _orders_2d(degrees)
    orders = jnp.asarray(order_list)
    harmonics = jnp.exp(1j * orders[:, None, None] * theta[None])
    harmonics = harmonics.at[:, 0, 0].set(0.0)  # the zero mode has no direction (no shell)
    position = {m: i for i, m in enumerate(order_list)}
    at = lambda m: position[m]  # noqa: E731
    tables = dict(
        first_index=[at(c[0]) for c in multipole_list],
        second_index=[at(c[1]) for c in multipole_list],
        third_index=[at(-c[2]) for c in multipole_list],  # the conjugated leg carries -m3
        disconnected_first=[at(-c[1]) for c in multipole_list],
        disconnected_second=[at(c[1]) for c in multipole_list],
        swapped_first=[at(c[0]) for c in multipole_list],
        swapped_second=[at(-c[0]) for c in multipole_list],
        sign_m1=[(-1.0) ** c[0] for c in multipole_list],
        sign_m2=[(-1.0) ** c[1] for c in multipole_list],
    )
    scale = [1.0 if c[:3] == (0, 0, 0) else math.sqrt(2.0) for c in multipole_list]
    is_sine = [c[3] == "sin" for c in multipole_list]
    return harmonics, jnp.hypot(kx, ky), tables, scale, is_sine


def _orders_2d(degrees) -> list[int]:
    """The orders m = +-l of the given degrees, sorted: 0 in the middle (the engine's
    zero order is at the middle index)."""
    return sorted({sign * l for l in degrees for sign in (1, -1)})


def _rotating_tables_2d(real_shape, degrees, labels):
    """For rotating 2D labels ("M", (m1, m2, m3), kind): indices into the products
    T (the orders of the requested degrees) for the cross and self sums, and into per-shell sums
    at the orders the disconnected parts read (m1 + m3, m2, m1, m2 + m3 and the total M):
    pairing A (p3 = p1) [sum C e^{i(m1+m3)t}][sum C e^{i m2 t}], with K = 0 term
    (-1)^m2 sum |C|^2 e^{iMt}; pairing B (p3 = p2) [sum C e^{i m1 t}][sum C e^{i(m2+m3)t}], with
    K = 0 term (-1)^(m2+m3) sum |C|^2 e^{iMt}; overlap sum C^2 e^{iMt}. For M = 0 these are the
    isotropic formulas. Reported parts, from F(-p) = F*(p) and phase(-p) = phase(p) + M pi: for
    even M, sqrt(2) Re z (cos) and sqrt(2) Im z (sin); for odd M, sqrt(2) Im z (cos) and
    -sqrt(2) Re z (sin), with z the sum weighted by e^{i phase}."""
    position = {m: i for i, m in enumerate(_orders_2d(degrees))}
    at = lambda m: position[m]  # noqa: E731  (the same orders as T)
    # the orders the disconnected parts read, and only those: less memory and work
    needed = sorted(
        {m for _, (m1, m2, m3), _ in labels for m in (m1 + m3, m2, m1, m2 + m3, m1 + m2 + m3)}
    )
    wide_position = {m: i for i, m in enumerate(needed)}
    wide = lambda m: wide_position[m]  # noqa: E731
    ky, kx = jnp.meshgrid(
        jnp.fft.fftfreq(real_shape[0]), jnp.fft.fftfreq(real_shape[1]), indexing="ij"
    )
    theta = jnp.arctan2(ky, kx)
    orders = jnp.asarray(needed)
    harmonics = jnp.exp(1j * orders[:, None, None] * theta[None]).at[:, 0, 0].set(0.0)
    tables = {key: [] for key in (
        "first", "second", "third", "a_first", "a_second", "b_first", "b_second", "total",
        "sign_a", "sign_b", "scale", "imaginary",
    )}  # fmt: skip
    for _, (m1, m2, m3), kind in labels:
        M = m1 + m2 + m3
        tables["first"].append(at(m1))
        tables["second"].append(at(m2))
        tables["third"].append(at(-m3))  # the conjugated leg carries -m3
        tables["a_first"].append(wide(m1 + m3))
        tables["a_second"].append(wide(m2))
        tables["b_first"].append(wide(m1))
        tables["b_second"].append(wide(m2 + m3))
        tables["total"].append(wide(M))
        tables["sign_a"].append((-1.0) ** m2)
        tables["sign_b"].append((-1.0) ** (m2 + m3))
        odd = M % 2 == 1
        tables["imaginary"].append((kind == "sin") != odd)
        tables["scale"].append(-math.sqrt(2.0) if (odd and kind == "sin") else math.sqrt(2.0))
    arrays = {key: jnp.asarray(value) for key, value in tables.items()}
    return harmonics, arrays


def _disconnected_layout(four: bool):
    """Which input fills each leg of the cross sum and of the two self sums, and what each
    disconnected part reads: per sum, the spectra C_ij = F_i F_j* of pairing A (C13, C24)
    and pairing B (C14, C23), and the products for the K = 0 terms (C13 C24*, C14 C23*)
    and the equal-shell terms (C13 C24). Spectra and products are listed once each, so
    two inputs need exactly F1 F2*, |F1|^2 and |F2|^2."""
    if four:
        legs = ((0, 1, 2, 3), (0, 1, 0, 1), (2, 3, 2, 3))
    else:
        legs = ((0, 0, 1, 1), (0, 0, 0, 0), (1, 1, 1, 1))
    spectrum_keys: list[tuple[int, int]] = []
    product_keys: list[tuple[int, int, bool]] = []

    def index(keys, key):
        if key not in keys:
            keys.append(key)
        return keys.index(key)

    rows = []
    for l1, l2, l3, l4 in legs:
        a1, a2 = index(spectrum_keys, (l1, l3)), index(spectrum_keys, (l2, l4))
        b1, b2 = index(spectrum_keys, (l1, l4)), index(spectrum_keys, (l2, l3))
        z_a, z_b = index(product_keys, (a1, a2, True)), index(product_keys, (b1, b2, True))
        rows.append((a1, a2, b1, b2, z_a, z_b, index(product_keys, (a1, a2, False))))
    return legs, tuple(rows), tuple(product_keys), tuple(spectrum_keys)


def _three_shell_plan(configurations, position, shells, free_fourth):
    """For the three-shell form: the distinct pairs of shells (k1, k2), each configuration's
    pair, and the number of shell bins, static so the pair stage is planned at compile time."""
    if not free_fourth:
        return None
    rows = np.asarray([[position[k] for k in c] for c in configurations])
    unique, inverse = np.unique(rows[:, :2], axis=0, return_inverse=True)
    pairs, index = tuple(map(tuple, unique.tolist())), tuple(inverse.ravel().tolist())
    return pairs, index, int(np.max(shells)) + 1


def compute_multipole_sums(
    rfft_spectrum_1: Inexact[Array, "z_dim y_dim x_dim"],
    rfft_spectrum_2: Inexact[Array, "z_dim y_dim x_dim"],
    frequencies: Float[Array | np.ndarray, "*rfftn_shape ndim"],
    shell_1: int | Int[np.ndarray, "..."],
    shell_2: int | Int[np.ndarray, "..."],
    shell_3: int | Int[np.ndarray, "..."] | None = None,
    shell_4: int | Int[np.ndarray, "..."] | None = None,
    *,
    real_shape: tuple[int, ...],
    basis: HarmonicBasis,
    shell_batch_size: int | None = None,
    harmonic_batch_size: int | None = None,
    kernels: XLAKernels | TritonKernels | None = None,
    shell_width: float | None = None,
    minimum_frequency: float = 0.0,
    maximum_frequency: float = math.sqrt(2) / 2,
    rfft_spectrum_3=None,
    rfft_spectrum_4=None,
) -> MultipoleTrispectrumSums:
    """The engine behind the `MultipoleTrispectrum` estimator: four-point sums for each
    function of `basis`, with |K| summed over.

    Shells are bin indices, integers or arrays that broadcast, as for the |K|-binned sums.
    `shell_3` and `shell_4` put map 2's legs on other shells (by default map 1's); a
    `shell_4` of -1 leaves the fourth leg free (the three-shell form). `frequencies` is
    `FrequencyGrid.frequencies`. Each configuration's harmonic-weighted band maps are built
    when it is visited (`shell_batch_size` configurations, and `harmonic_batch_size`
    harmonics, at a time) and contracted into T[a, b, c], from which every multipole is read
    off with its coupling table.

    **Returns:** a `MultipoleTrispectrumSums` holding the six sums, with one entry per
    multipole and the broadcast shape of the shells as leading axes.
    """
    from .trispectrum import check_shell_pair, half_frequency_gather

    kernels = XLAKernels() if kernels is None else kernels

    real_shape = tuple(real_shape)
    if len(real_shape) not in (2, 3):
        raise ValueError("The isotropic basis is implemented for 2D images and 3D volumes.")
    if (shell_3 is None) != (shell_4 is None):
        raise ValueError("Give both `shell_3` and `shell_4`, or neither.")
    shell_3 = shell_1 if shell_3 is None else shell_3
    shell_4 = shell_2 if shell_4 is None else shell_4
    given = [np.asarray(x) for x in (shell_1, shell_2, shell_3, shell_4)]
    batch_shape = np.broadcast_shapes(*(x.shape for x in given))
    configurations = list(
        zip(*(np.broadcast_to(x, batch_shape).ravel().tolist() for x in given), strict=True)
    )
    radial = jnp.linalg.norm(frequencies, axis=-1)
    with jax.ensure_compile_time_eval():  # grid-only: concrete, even inside a trace
        bins = np.asarray(
            make_shell_bins(
                rfft_spectrum_1.shape, minimum_frequency, maximum_frequency, shell_width
            )
        )
    has_all = any(k4 == -1 for *_, k4 in configurations)
    repeat_legs = all(k3 == k1 and k4 == k2 for k1, k2, k3, k4 in configurations)  # the diagonal
    free_fourth = all(k4 == -1 for *_, k4 in configurations)  # the three-shell form
    upper = np.asarray(bins)
    for k1, k2, k3, k4 in configurations:
        check_shell_pair(k1, k2, bins)
        if k4 == -1:
            if upper[k1] + upper[k2] + upper[k3] > 0.5 + 1e-9:
                raise ValueError(
                    f"With an unbinned fourth leg, shells {k1}, {k2} and {k3} reach past the "
                    "Nyquist frequency: p4 = p1 + p2 - p3 would wrap around the box. Keep "
                    "k1 + k2 + k3 below Nyquist."
                )
        else:
            check_shell_pair(k3, k4, bins)
    four = rfft_spectrum_3 is not None
    if four and has_all:
        raise ValueError(
            "Four inputs need every leg on a shell: the three-shell form takes two inputs."
        )
    inputs = [rfft_spectrum_1, rfft_spectrum_2] + (
        [rfft_spectrum_3, rfft_spectrum_4] if four else []
    )
    layout = _disconnected_layout(four)
    shells = sorted({k for configuration in configurations for k in configuration})
    position = {k: n for n, k in enumerate(shells)}

    names = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")
    multipole_list = basis._labels(len(real_shape), 3)
    monopole_index = 0 if has_all else -1  # the monopole always comes first
    if len(real_shape) == 2:
        isotropic = tuple(c for c in multipole_list if c[0] != "M")
        rotating_labels = tuple(c for c in multipole_list if c[0] == "M")
        harmonics, radial_full, tables, scale, is_sine = _two_dimensional_inputs(
            real_shape, basis.l, isotropic
        )
        rotating = (
            None
            if not rotating_labels
            else _rotating_tables_2d(real_shape, basis.l, rotating_labels)
        )
        three_shell_plan = _three_shell_plan(configurations, position, shells, free_fourth)
        sums = _compute_coefficients_2d(
            jnp.stack(inputs),
            jnp.asarray(harmonics),
            make_shell_indices(jnp.asarray(radial_full), bins),
            jnp.asarray(shells),
            jnp.asarray([[position[k] for k in configuration] for configuration in configurations]),
            jnp.asarray(tables["first_index"]),
            jnp.asarray(tables["second_index"]),
            jnp.asarray(tables["third_index"]),
            jnp.asarray(tables["disconnected_first"]),
            jnp.asarray(tables["disconnected_second"]),
            jnp.asarray(tables["swapped_first"]),
            jnp.asarray(tables["swapped_second"]),
            jnp.asarray(tables["sign_m1"]),
            jnp.asarray(tables["sign_m2"]),
            jnp.asarray(scale),
            jnp.asarray(is_sine),
            real_shape=real_shape,
            shell_batch_size=shell_batch_size,
            has_all=has_all,
            repeat_legs=repeat_legs,
            free_fourth=free_fourth,
            three_shell_plan=three_shell_plan,
            harmonic_batch_size=harmonic_batch_size,
            kernels=kernels,
            monopole_index=monopole_index,
            rotating=rotating,
            layout=layout,
        )
        sums = sums.reshape(*batch_shape, 6, len(multipole_list))
        return MultipoleTrispectrumSums(
            **{name: sums[..., k, :] for k, name in enumerate(names)}, basis=basis
        )

    harmonics, orders = _harmonic_components(frequencies, basis.l)
    table, factor = _multipole_tables(multipole_list, orders)  # outside `jit`
    complex_dtype = jnp.result_type(*inputs, jnp.complex64)
    fields = jnp.stack(inputs).astype(complex_dtype)
    spectra = jnp.stack([fields[a] * jnp.conjugate(fields[b]) for a, b in layout[3]])
    three_shell_plan = _three_shell_plan(configurations, position, shells, free_fourth)
    sums = _compute_coefficients(
        fields,
        spectra,
        harmonics,
        jnp.asarray(orders % 2 == 1),
        make_shell_indices(radial, bins),
        make_mode_weights(rfft_spectrum_1.shape, real_shape),
        jnp.asarray(shells),
        jnp.asarray([[position[k] for k in configuration] for configuration in configurations]),
        jnp.asarray(table),
        jnp.asarray(factor),
        jnp.asarray(basis._inversion_odd(len(real_shape), 3)),
        *(jnp.asarray(x) for x in half_frequency_gather(real_shape)),
        real_shape=real_shape,
        shell_batch_size=shell_batch_size,
        has_all=has_all,
        repeat_legs=repeat_legs,
        free_fourth=free_fourth,
        three_shell_plan=three_shell_plan,
        harmonic_batch_size=harmonic_batch_size,
        kernels=kernels,
        monopole_index=monopole_index,
        layout=layout,
    )
    sums = sums.reshape(*batch_shape, 6, len(multipole_list))
    return MultipoleTrispectrumSums(
        **{name: sums[..., k, :] for k, name in enumerate(names)}, basis=basis
    )
