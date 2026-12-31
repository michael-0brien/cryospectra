"""The bispectrum: binned three-point sums of up to three inputs.

For shells (k1, k2) the pair map Q_12 = FFT(g_1,k1 g_2,k2) collects, at each K, the
products F_1(p1) F_2(p2) with p1 + p2 = K, divided by the number of grid points. Its
binned correlation with a third input's F_3(K) is the sum over triangles of
F_1(p1) F_2(p2) F_3(p1 + p2)*. This is the binned estimator of Bucher et al. (a sum of
products of filtered maps), written as a cross-correlation of a quadratic field with a
field, as in Schmittfull et al. With a `HarmonicBasis`, each triangle is instead weighted by
functions of the two legs' directions and every K the pair reaches is summed over.
"""

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from .._basis import HarmonicBasis, _inversion_odd
from .._basis.rotations import coupling, real_harmonics
from .._basis.spherical_harmonics import real_spherical_harmonics
from .._execution import TritonKernels, XLAKernels
from .._grid import FrequencyGrid
from .._precision import EXACT
from .kernels import binned_sum, contract_legs
from .shells import make_mode_weights, unit_directions
from .sums import concrete_indices, safe_divide


class BinnedBispectrumSums(eqx.Module, strict=True):
    """Binned three-point sums, returned by a `BinnedBispectrum` estimator.

    From them the binned bispectrum is formed (a cross-bispectrum when the inputs differ). For
    each configuration of shells (k1, k2, k3):

    - `cross`: the sum over triangles of `F_1(p1) F_2(p2) F_3(p1 + p2)*`, its real part,
      divided by the number of grid points: `Re sum_K Q_12(K) F_3*(K)`, with `Q_12` the pair
      map of inputs 1 and 2.
    - `self_1`, `self_2`: `sum |Q_12(K)|^2` and `sum |F_3(K)|^2`, over the same K (those in
      shell k3 that the pair reaches): with them, `cross / sqrt(self_1 self_2)` is the
      bispectrum normalized by the inputs' power, the bicoherence for one input.
    - `n_triangles`: the number of triangles, the literature's normalization.
    - `shell_1`, `shell_2`, `shell_3`: shell centres, in inverse units of `grid_spacing`.
    - `grid_spacing`, `real_shape`: for the physical unit factor `dx^(2d) / N`.
    - `pair_1`, `pair_2`: for results over many pairs of inputs, their identifiers.

    The sums have axes `(*pair_axes, *shell_axes)`: the pair axis, with many pairs of inputs,
    then the broadcast shape of the shells.
    """

    cross: Float[Array, "..."]
    self_1: Float[Array, "..."]
    self_2: Float[Array, "..."]
    n_triangles: Float[Array, "..."]
    shell_1: Float[Array, "*shell_axes"]
    shell_2: Float[Array, "*shell_axes"]
    shell_3: Float[Array, "*shell_axes"]
    grid_spacing: float = eqx.field(static=True)
    real_shape: tuple[int, ...] = eqx.field(static=True)
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None

    def __check_init__(self):
        if not (self.cross.shape == self.self_1.shape == self.self_2.shape):
            raise ValueError("`cross`, `self_1` and `self_2` must share one shape.")

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return () if self.pair_1 is None else (0,)


class MultipoleBispectrumSums(eqx.Module, strict=True):
    """Three-point sums resolved in multipoles, returned by a `MultipoleBispectrum` estimator.

    For each pair of shells (k1, k2), with the third leg free (every K the pair reaches), one
    entry per function of its `HarmonicBasis` of the two legs' directions (`multipole_names`
    lists them):

    - `cross`: as for `BinnedBispectrumSums`, each triangle weighted by the basis function, over
      every K.
    - `self_1`, `self_2`: the monopole's `sum |Q_12(K)|^2` and `sum |F_3(K)|^2` over every K the
      pair reaches, without a multipole axis: every multipole is normalized by them, which
      does not change when the maps rotate.
    - `n_triangles`: the number of triangles of each pair of shells.
    - `shell_1`, `shell_2`: shell centres; `basis`: the `HarmonicBasis`.
    - `grid_spacing`, `real_shape`, `pair_1`, `pair_2`: as for `BinnedBispectrumSums`.
    - `deconvolved`: whether `deconvolve` has been applied.
    - `configuration`: the grid's shells and the configurations', recorded for `deconvolve`.

    `cross` has axes `(*pair_axes, *shell_axes, n_multipoles)`; the other sums have no
    multipole axis.
    """

    cross: Float[Array, "... n_multipoles"]
    self_1: Float[Array, "..."]
    self_2: Float[Array, "..."]
    n_triangles: Float[Array, "..."]
    shell_1: Float[Array, "*shell_axes"]
    shell_2: Float[Array, "*shell_axes"]
    basis: HarmonicBasis = eqx.field(static=True)
    grid_spacing: float = eqx.field(static=True)
    real_shape: tuple[int, ...] = eqx.field(static=True)
    pair_1: Int[Array, " n_pairs"] | None = None
    pair_2: Int[Array, " n_pairs"] | None = None
    deconvolved: bool = eqx.field(static=True, default=False)
    configuration: tuple | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        if self.cross.shape[-1:] != (len(self._labels),):
            raise ValueError("The last axis of the sums must have one entry per multipole.")
        if not (self.self_1.shape == self.self_2.shape == self.cross.shape[:-1]):
            raise ValueError("`self_1` and `self_2` are the monopole's: one per configuration.")

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the last axis."""
        return self.basis._names(len(self.real_shape), 2)

    @property
    def _labels(self) -> tuple:
        return self.basis._labels(len(self.real_shape), 2)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's behaviour under a mirror image: "odd" if it changes sign, and so
        measures the hand, "even" otherwise; in the order of the last axis."""
        return self.basis._parities(len(self.real_shape), 2)

    @property
    def pair_axes(self) -> tuple[int, ...]:
        """The axis over pairs of inputs, `(0,)`, or `()` for a single pair."""
        return () if self.pair_1 is None else (0,)


def _is_rotating(label) -> bool:
    return isinstance(label, tuple) and bool(label) and label[0] in ("L", "M")


def _leg_weights(grid: FrequencyGrid, multipoles: tuple):
    """For each multipole, per-mode weights on leg 1 and leg 2, as (components, *rfft) with a
    sign per component, such that sum_c sign_c h1_c(p1) h2_c(p2) is the multipole function:
    sqrt(2l + 1) P_l(p1 . p2) in 3D; 1, sqrt(2) cos l(t1 - t2) or sqrt(2) sin l(t1 - t2) in 2D."""
    f = grid.frequencies
    norm = jnp.linalg.norm(f, axis=-1, keepdims=True)
    unit = jnp.where(norm > 0, f / jnp.where(norm > 0, norm, 1.0), 0.0)
    out = []
    # An odd-order weight changes sign under p -> -p, so a weighted rfft spectrum is no
    # longer Hermitian and irfftn would misread it. Multiplying each leg by i restores
    # Hermitian symmetry (a real map); the two legs then carry i^2 = -1, undone by the sign.
    for multipole in multipoles:
        if len(grid.real_shape) == 3:
            l = int(multipole)
            y = real_spherical_harmonics(l, unit)  # (2l + 1, *rfft), orthonormal
            scale = math.sqrt(4 * math.pi / math.sqrt(2 * l + 1)) * (1j if l % 2 else 1.0)
            sign = -1.0 if l % 2 else 1.0
            out.append((scale * y, scale * y, sign * jnp.ones(2 * l + 1)))
        else:
            l, kind = multipole
            theta = jnp.arctan2(unit[..., 1], unit[..., 0])
            if l == 0:
                one = jnp.ones((1, *theta.shape))
                out.append((one, one, jnp.ones(1)))
                continue
            odd = 1j if l % 2 else 1.0
            sign = -1.0 if l % 2 else 1.0
            c, s = odd * 2**0.25 * jnp.cos(l * theta), odd * 2**0.25 * jnp.sin(l * theta)
            if kind == "cos":  # cos l(t1 - t2) = cos cos + sin sin
                out.append((jnp.stack([c, s]), jnp.stack([c, s]), sign * jnp.array([1.0, 1.0])))
            else:  # sin l(t1 - t2) = sin cos - cos sin
                out.append((jnp.stack([s, c]), jnp.stack([c, s]), sign * jnp.array([1.0, -1.0])))
    return out


@eqx.filter_jit
def _shell_configurations(
    f1,
    f2,
    f3s,
    index_3,
    shell_indices,
    weights,
    configs,
    real_shape,
    n_shells,
    shell_batch_size=None,
):
    """|K|-binned sums, streamed over pairs of shells. f1, f2: (*rfft) for the pair; f3s:
    (n3, *rfft) single factors; index_3: which single factor each output uses. configs:
    (n_configs, 3) shells.

    Each distinct pair of shells (k1, k2) is visited once: its pair map Q = FFT[f_k1 f_k2] is
    formed, and every third shell is read off it at once, with sums binned by the shell of K.
    Memory holds a few maps per pair in flight (`shell_batch_size`), however many shells there are;
    each pair's work is checkpointed, so gradients keep the same memory."""
    real = jnp.real(f1).dtype  # constants follow the data's precision
    weights = weights.astype(real)
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    unit = jnp.ones(f1.shape, f1.dtype)
    configs = np.asarray(configs)
    pairs, which = np.unique(configs[:, :2], axis=0, return_inverse=True)
    segment = jnp.minimum(shell_indices, n_shells).ravel()  # shells past the last: one bin, dropped

    def filtered(field, shell):
        return jnp.fft.irfftn(
            jnp.where(shell_indices == shell, field, 0.0), s=real_shape, axes=axes
        )

    def binned(values):  # (..., *rfft) -> (..., n_shells): sums over each shell of K
        flat = values.reshape(*values.shape[: values.ndim - len(axes)], -1)
        return jnp.moveaxis(binned_sum(segment, jnp.moveaxis(flat, -1, 0), n_shells), 0, -1)

    @jax.checkpoint
    def per_pair(pair):
        a, b = pair[0], pair[1]
        q = jnp.fft.rfftn(filtered(f1, a) * filtered(f2, b), axes=axes)
        paths = n_points * jnp.fft.rfftn(filtered(unit, a) * filtered(unit, b), axes=axes).real
        paths = jax.lax.stop_gradient(paths)  # the grid's, not the data's
        reached = weights * (paths > 0.5)  # the K the cross sum runs over
        cross = binned(weights * (q[None] * jnp.conjugate(f3s)).real)  # (n3, n_shells)
        self_1 = binned(reached * jnp.abs(q) ** 2)  # (n_shells,)
        self_2 = binned(reached * jnp.abs(f3s) ** 2)  # (n3, n_shells)
        return cross, self_1, self_2, binned(weights * paths)

    cross, self_1, self_2, counts = jax.lax.map(
        per_pair, jnp.asarray(pairs), batch_size=shell_batch_size
    )
    pair = jnp.asarray(which.reshape(-1))
    third = jnp.asarray(configs[:, 2])
    cross = cross[pair, :, third][:, index_3]  # (n_configs, *index_3)
    self_2 = self_2[pair, :, third][:, index_3]
    self_1 = jnp.broadcast_to(
        self_1[pair, third].reshape(-1, *([1] * (cross.ndim - 1))), cross.shape
    )
    return cross, self_1, self_2, counts[pair, third]


def _rotating_tables(grid: FrequencyGrid, basis: HarmonicBasis, labels: tuple):
    """Tables for the rotating multipoles of two legs, from the basis definitions.

    Every rotating function is a sum of products of per-leg real functions,
    w(p1, p2) = sum_ab C[o, a, b] u_a(p1) u_b(p2): in 3D the real spherical harmonics of each
    degree up to `max_l`, coupled by the real coupling (w = 4 pi sum_ij Q[(i, j), m + L] Y_i Y_j);
    in 2D 1, cos(m theta) and sin(m theta), combined by the angle-sum identities. Returns the
    per-leg functions u (n_u, *rfft), the factor i for those odd under inversion (so that their
    weighted spectra stay Hermitian), C (n_out, n_u, n_u), and whether each output is odd under
    inversion (its sum is then imaginary)."""
    n_dims = len(grid.real_shape)
    unit = unit_directions(grid.frequencies)
    degrees = basis.l  # the requested leg degrees only: fewer per-leg maps
    if n_dims == 3:
        functions = jnp.concatenate([real_harmonics(l, unit) for l in degrees])
        degree = np.concatenate([np.full(2 * l + 1, l) for l in degrees])
        start = {l: int(np.argmax(degree == l)) for l in degrees}
        tensor = np.zeros((len(labels), len(degree), len(degree)))
        for o, (_, (l1, l2), _, L, m) in enumerate(labels):
            Q = coupling(l1, l2, L)[:, m + L].reshape(2 * l1 + 1, 2 * l2 + 1)
            rows, cols = (
                slice(start[l1], start[l1] + 2 * l1 + 1),
                slice(start[l2], start[l2] + 2 * l2 + 1),
            )
            tensor[o, rows, cols] = 4 * np.pi * Q
    else:
        theta = jnp.arctan2(unit[..., 1], unit[..., 0])
        parts, degree_list, cos_at, sin_at = [], [], {}, {}
        for m in degrees:
            cos_at[m] = len(parts)
            parts.append(jnp.ones(theta.shape) if m == 0 else jnp.cos(m * theta))
            degree_list.append(m)
            if m > 0:
                sin_at[m] = len(parts)
                parts.append(jnp.sin(m * theta))
                degree_list.append(m)
        functions = jnp.stack(parts)
        degree = np.asarray(degree_list)
        n_u = len(degree)

        def cos_sin(m):  # cos(m theta) and sin(m theta) as vectors over the functions
            c, s = np.zeros(n_u), np.zeros(n_u)
            c[cos_at[abs(m)]] = 1.0
            if m != 0:
                s[sin_at[abs(m)]] = np.sign(m)
            return c, s

        tensor = np.zeros((len(labels), n_u, n_u))
        for o, (_, (m1, m2), kind) in enumerate(labels):
            (c1, s1), (c2, s2) = cos_sin(m1), cos_sin(m2)
            if kind == "cos":  # cos(A + B) = cos A cos B - sin A sin B
                tensor[o] = np.sqrt(2.0) * (np.outer(c1, c2) - np.outer(s1, s2))
            else:  # sin(A + B) = sin A cos B + cos A sin B
                tensor[o] = np.sqrt(2.0) * (np.outer(s1, c2) + np.outer(c1, s2))
    factor = np.where(degree % 2 == 1, 1j, 1.0)
    # The maps of F i u are real; the true maps are those over i. Folding 1 / (i_a i_b) into the
    # tensor keeps the per-leg maps real: half the memory, and real matrix products.
    tensor = tensor / (factor[:, None] * factor[None, :])[None]
    odd = np.asarray([_inversion_odd(label, n_dims, 2) for label in labels])
    return functions, jnp.asarray(factor), jnp.asarray(tensor), jnp.asarray(odd)


@eqx.filter_jit
def _multipole_configurations(
    f1,
    f2,
    f3s,
    index_3,
    shell_indices,
    weights,
    configs,
    legs,
    real_shape,
    shell_batch_size=None,
    rotating=None,
    harmonic_batch_size=None,
    kernels=None,
):
    """Multipole sums over every K reachable from shells (k1, k2): the isotropic multipoles
    from `legs`, then the rotating ones from `rotating` (see `_rotating_tables`).

    Rotating multipoles: with per-leg maps g_a = F^-1[F_1 1_k1 u_a] and
    h_b = F^-1[F_2 1_k2 u_b], and f_3 = F^-1[F_3 1_reach], Parseval gives the sum over every
    configuration of F_1(p1) u_a(p1) F_2(p2) u_b(p2) F_3*(K) = N^2 sum_x g_a h_b f_3, so all
    (a, b) at once are one matrix product, and each multipole a fixed combination C of them."""
    real = jnp.real(f1).dtype  # constants follow the data's precision
    kernels = XLAKernels() if kernels is None else kernels
    weights = weights.astype(real)
    # complex tables (odd orders carry a factor of i) stay complex, in the data's precision
    complex_dtype = jnp.result_type(f1, jnp.complex64)
    legs = jax.tree_util.tree_map(
        lambda x: x.astype(complex_dtype if jnp.iscomplexobj(x) else real), legs
    )
    if rotating is not None:  # the rotating tables follow the data's precision too
        functions, factor, tensor, odd = rotating
        rotating = (
            functions.astype(real),
            factor.astype(complex_dtype),
            tensor.astype(complex_dtype),
            odd,
        )
    n_points = float(math.prod(real_shape))
    axes = tuple(range(-len(real_shape), 0))
    unit = jnp.ones(f1.shape, f1.dtype)

    def filtered(field, shell):  # (..., *rfft) -> (..., *real)
        return jnp.fft.irfftn(
            jnp.where(shell_indices == shell, field, 0.0), s=real_shape, axes=axes
        )

    @jax.checkpoint  # gradients recompute each pair of shells: memory stays flat
    def one(config):
        a, b = config[0], config[1]
        paths = n_points * jnp.fft.rfftn(filtered(unit, a) * filtered(unit, b), axes=axes).real
        # every K the pair reaches except K = 0 (reachable when k1 = k2, where p2 = -p1),
        # which lies in no shell: as for the binned bispectrum
        zero = jnp.zeros(paths.shape, bool).at[(0,) * len(real_shape)].set(True)
        reach = jnp.where(zero, 0.0, (paths > 0.5) * weights)
        # the monopole's self sums, over every K the cross sums run over
        plain = jnp.fft.rfftn(filtered(f1, a) * filtered(f2, b), axes=axes)
        self_1 = jnp.sum(reach * jnp.abs(plain) ** 2)
        self_2 = jnp.sum(reach * jnp.abs(f3s) ** 2, axis=axes)[index_3]
        out_t = []
        for h1, h2, sign in legs:
            g1 = filtered(f1[None] * h1, a)
            g2 = filtered(f2[None] * h2, b)
            q = jnp.fft.rfftn(jnp.einsum("c,c...->...", sign, g1 * g2, precision=EXACT), axes=axes)
            out_t.append(jnp.sum(reach * (q[None] * jnp.conjugate(f3s)).real, axis=axes)[index_3])
        triple = jnp.stack(out_t, -1)
        if rotating is not None:
            functions, factor, tensor, odd = rotating
            mask = jnp.logical_and(paths > 0.5, jnp.logical_not(zero))
            f3 = jnp.fft.irfftn(jnp.where(mask, f3s, 0.0), s=real_shape, axes=axes)
            # Each leg's maps are built a group of harmonics at a time (`harmonic_batch_size`)
            # and contracted block by block: memory holds two groups' maps, not every one's.
            n_u = functions.shape[0]
            group = harmonic_batch_size or n_u
            n_groups = -(-n_u // group)
            padding = n_groups * group - n_u  # zero harmonics contribute nothing
            grouped_functions = jnp.pad(functions, ((0, padding),) + ((0, 0),) * f1.ndim)
            grouped_factor = jnp.pad(factor, (0, padding))

            def leg(f, shell, index):  # input f's maps for one group of harmonics
                u = jax.lax.dynamic_slice_in_dim(grouped_functions, index * group, group)
                c = jax.lax.dynamic_slice_in_dim(grouped_factor, index * group, group)
                return filtered(f[None] * c[(...,) + (None,) * f.ndim] * u, shell)

            groups = jnp.arange(n_groups)

            @jax.checkpoint  # each group's maps are rebuilt for gradients, never stored
            def over_a(index_a):
                g = leg(f1, a, index_a)

                @jax.checkpoint
                def over_b(index_b):
                    return contract_legs(g, leg(f2, b, index_b), f3, None, kernels)

                return jax.lax.map(over_b, groups)

            blocks = jax.lax.map(over_a, groups)  # (groups, groups, group, group, n3)
            size = n_groups * group
            table = jnp.swapaxes(blocks, 1, 2).reshape(size, size, -1)[:n_u, :n_u]
            sums = n_points * jnp.einsum("oab,abn->no", tensor, table, precision=EXACT)
            values = jnp.where(odd, jnp.imag(sums), jnp.real(sums))[index_3]
            triple = jnp.concatenate([triple, values], axis=-1)
        return triple, jnp.broadcast_to(self_1, self_2.shape), self_2, jnp.sum(reach * paths)

    return jax.lax.map(one, configs, batch_size=shell_batch_size)


def compute_bispectrum_sums(
    grid: FrequencyGrid,
    shells: tuple,
    basis: HarmonicBasis | None,
    rfft_spectrum_1,
    rfft_spectrum_2=None,
    rfft_spectrum_3=None,
    *,
    pairs=None,
    ids=None,
    shell_batch_size: int | None = None,
    input_batch_size: int | None = None,
    harmonic_batch_size: int | None = None,
    kernels: XLAKernels | TritonKernels | None = None,
) -> BinnedBispectrumSums | MultipoleBispectrumSums:
    """The engine behind the `BinnedBispectrum` and `MultipoleBispectrum` estimators.

    `shells` is (k1, k2, k3) for |K|-binned sums (`basis=None`), or (k1, k2) for multipole
    sums. Without `pairs`: the pair from inputs 1 and 2 (2 defaults to 1), the single factor
    from input 3 (defaults to 2). With `pairs` (i, j): stacks; the pair map from input i of
    the first stack (both legs), the single factor from input j of the second."""
    n_dims = len(grid.real_shape)
    weights = make_mode_weights(grid.rfftn_shape, grid.real_shape)
    shell_1, shell_2 = (np.asarray(s, dtype=int) for s in shells[:2])
    multipoles = None if basis is None else basis._labels(n_dims, 2)
    shell_3 = None if multipoles is not None else np.asarray(shells[2], dtype=int)
    shape = np.broadcast_shapes(
        *(
            np.shape(s)
            for s in ((shell_1, shell_2) if shell_3 is None else (shell_1, shell_2, shell_3))
        )
    )
    flat = [
        np.broadcast_to(s, shape).ravel()
        for s in ((shell_1, shell_2) if shell_3 is None else (shell_1, shell_2, shell_3))
    ]
    configs = jnp.asarray(np.stack(flat, -1))
    static_configs = tuple(tuple(int(k) for k in row) for row in np.stack(flat, -1))
    legs = rotating = None
    if multipoles is not None:
        assert basis is not None
        isotropic = tuple(m for m in multipoles if not _is_rotating(m))
        legs = _leg_weights(grid, isotropic)
        rotating_labels = tuple(m for m in multipoles if _is_rotating(m))
        if rotating_labels:
            rotating = _rotating_tables(grid, basis, rotating_labels)

    def run(f1, f2, f3s, index_3):
        if multipoles is None:
            return _shell_configurations(
                f1,
                f2,
                f3s,
                index_3,
                grid.shell_indices,
                weights,
                static_configs,  # static: the streamed loop is planned at compile time
                grid.real_shape,
                grid.n_shells,
                shell_batch_size,
            )
        return _multipole_configurations(
            f1,
            f2,
            f3s,
            index_3,
            grid.shell_indices,
            weights,
            configs,
            legs,
            grid.real_shape,
            shell_batch_size,
            rotating,
            harmonic_batch_size=harmonic_batch_size,
            kernels=kernels,
        )

    if pairs is None:
        if rfft_spectrum_1.ndim != n_dims:
            raise ValueError("Without `pairs`, pass single inputs; use `pairs` for stacks.")
        f2 = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
        f3 = f2 if rfft_spectrum_3 is None else rfft_spectrum_3
        triple, self_1, self_2, counts = run(rfft_spectrum_1, f2, f3[None], jnp.zeros((), int))
        reshape = lambda x: x.reshape(*shape, *x.shape[1:])  # noqa: E731
        pair_ids = {}
    else:
        index_1, index_2 = (concrete_indices(x, "`pairs` indices") for x in pairs)
        if index_1.shape != index_2.shape or index_1.ndim != 1:
            raise ValueError("`pairs` must be two one-dimensional index arrays of equal length.")
        stack_2 = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
        # Each distinct first input's pair maps are made once, against its listed partners. The
        # partner lists are padded to one width (repeating a partner), so that one compiled
        # program serves every input, mapped over `input_batch_size` inputs at a time.
        firsts, slot = np.unique(index_1, return_inverse=True)
        per_input = np.bincount(slot, minlength=len(firsts))
        width = int(per_input.max())
        order = np.argsort(slot, kind="stable")
        starts = np.concatenate([[0], np.cumsum(per_input)[:-1]])
        position = np.empty(len(index_1), int)  # each pair's place in its input's list
        position[order] = np.arange(len(index_1)) - np.repeat(starts, per_input)
        partners = np.repeat(index_2[order][starts][:, None], width, axis=1)  # padding
        partners[slot, position] = index_2

        def one_input(xs):
            i, listed = xs
            return run(rfft_spectrum_1[i], rfft_spectrum_1[i], stack_2[listed], jnp.arange(width))

        triple, self_1, self_2, counts = jax.lax.map(
            one_input,
            (jnp.asarray(firsts), jnp.asarray(partners)),
            batch_size=input_batch_size,
        )
        # (inputs, configurations, partners, ...) -> (pairs, configurations, ...)
        u, p = jnp.asarray(slot), jnp.asarray(position)
        triple, self_1, self_2 = triple[u, :, p], self_1[u, :, p], self_2[u, :, p]
        counts = counts[0]  # the grid's, the same for every input
        n_pairs = len(index_1)
        reshape = lambda x: x.reshape(n_pairs, *shape, *x.shape[2:])  # noqa: E731
        if ids is None:
            ids_1 = np.arange(rfft_spectrum_1.shape[0])
            ids_2 = ids_1 if rfft_spectrum_2 is None else np.arange(stack_2.shape[0])
        else:
            ids_1, ids_2 = (np.asarray(x, dtype=int) for x in ids)
        pair_ids = dict(pair_1=jnp.asarray(ids_1[index_1]), pair_2=jnp.asarray(ids_2[index_2]))
    centres = grid.shell_centres()
    common: dict[str, Any] = dict(
        cross=reshape(triple),
        self_1=reshape(self_1),
        self_2=reshape(self_2),
        n_triangles=jnp.round(counts).reshape(shape),  # integers, computed with FFTs
        shell_1=centres[np.broadcast_to(shell_1, shape)],
        shell_2=centres[np.broadcast_to(shell_2, shape)],
        grid_spacing=grid.grid_spacing,
        real_shape=grid.real_shape,
        **pair_ids,
    )
    if multipoles is not None:
        assert basis is not None
        return MultipoleBispectrumSums(**common, basis=basis)
    assert shell_3 is not None
    return BinnedBispectrumSums(**common, shell_3=centres[np.broadcast_to(shell_3, shape)])


def binned_bispectrum(sums: BinnedBispectrumSums | MultipoleBispectrumSums) -> Float[Array, "..."]:
    """The binned bispectrum: the sum over triangles divided by their number, in physical
    units (`dx^(2d) / N` for an unnormalized `rfftn`)."""
    n_points, n_dims = float(math.prod(sums.real_shape)), len(sums.real_shape)
    counts = (
        sums.n_triangles[..., None]
        if isinstance(sums, MultipoleBispectrumSums)
        else sums.n_triangles
    )
    return safe_divide(sums.cross * n_points, counts) * sums.grid_spacing ** (2 * n_dims) / n_points
