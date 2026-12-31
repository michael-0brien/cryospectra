"""The statistics as plain functions of rfft spectra: one input, two, or stacks of them.

Each function is one estimator call followed by `correlate_shells` or `estimate_polyspectrum`.
Inputs may carry one leading batch axis: one stack for the one-input functions, and two stacks
of the same length (matched element by element) for the two-input ones, which also accept
`pairs`.
"""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Inexact, Int

from ._basis import HarmonicBasis
from ._engines.sums import concrete_indices
from ._estimators.bispectrum import BinnedBispectrum, MultipoleBispectrum
from ._estimators.deconvolution import AbstractDeconvolution, deconvolve
from ._estimators.powerspectrum import BinnedPowerspectrum, MultipolePowerspectrum
from ._estimators.statistics import Normalization, correlate_shells, estimate_polyspectrum
from ._estimators.trispectrum import BinnedTrispectrum, MultipoleTrispectrum
from ._execution import ExecutionOptions, _resolve_execution
from ._grid import FrequencyGrid


Pairs = tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]
Shells = int | Int[np.ndarray, "..."]


def _is_batched(grid: FrequencyGrid, x) -> bool:
    if x.ndim == len(grid.real_shape) + 1:
        return True
    if x.ndim != len(grid.real_shape):
        raise ValueError(
            f"Inputs must be rfft spectra of shape {grid.rfftn_shape}, or stacks of them."
        )
    return False


def _self_pairs(x) -> Pairs:
    n = x.shape[0]
    return np.arange(n), np.arange(n)


def _cross_tsc(rfft_1, rfft_2, grid, shell_1, shell_2, *, connected, pairs, execution):
    """The cross TSC: the cosine between the cross pair maps Q_AB and Q_BA, from the sums
    with inputs (A, B, B, A); `nan` where the two shells are equal, as Q_AB = Q_BA there.
    Four inputs are one call each, so pairs are mapped over, `batch_sizes.pair` at a time."""
    estimator = BinnedTrispectrum(grid, shell_1, shell_2, execution=execution)
    shape = np.broadcast_shapes(np.shape(shell_1), np.shape(shell_2))
    equal = jnp.asarray(np.broadcast_to(np.asarray(shell_1) == np.asarray(shell_2), shape))

    def read(a, b):
        values = correlate_shells(estimator(a, b, b, a), connected=connected)
        return jnp.where(equal[..., None], jnp.nan, values)

    if pairs is None:
        return read(rfft_1, rfft_2)
    second = rfft_1 if rfft_2 is None else rfft_2
    index_1, index_2 = (jnp.asarray(concrete_indices(x, "`pairs` indices")) for x in pairs)
    return jax.lax.map(
        lambda ij: read(rfft_1[ij[0]], second[ij[1]]),
        (index_1, index_2),
        batch_size=execution.batch_sizes.pair,
    )


def _two_inputs(grid, rfft_1, rfft_2, pairs) -> Pairs | None:
    """The pairs to compute, or `None` for one pair of inputs. Two stacks of the same
    length pair up element by element."""
    if pairs is not None:
        if not _is_batched(grid, rfft_1):
            raise ValueError("With `pairs`, pass stacks of inputs.")
        return pairs
    if rfft_2 is None:
        raise ValueError("Pass a second input, or `pairs` to compare inputs within one stack.")
    batched = _is_batched(grid, rfft_1)
    if batched != _is_batched(grid, rfft_2) or (batched and rfft_1.shape[0] != rfft_2.shape[0]):
        raise ValueError("Pass two inputs, or two stacks of the same length.")
    return _self_pairs(rfft_1) if batched else None


def _bispectrum_estimator(grid, shell_1, shell_2, shell_3, basis, execution):
    if basis is None:
        if shell_3 is None:
            raise ValueError(
                "Give `shell_3` for the binned bispectrum, or a `basis` for multipoles."
            )
        return BinnedBispectrum(grid, shell_1, shell_2, shell_3, execution=execution)
    if shell_3 is not None:
        raise ValueError("With a `basis`, omit `shell_3`: the third leg is free.")
    return MultipoleBispectrum(grid, shell_1, shell_2, basis=basis, execution=execution)


def powerspectrum(
    rfft_spectrum: Inexact[Array, "..."],
    grid: FrequencyGrid,
    *,
    basis: HarmonicBasis | None = None,
    normalization: Normalization = "configurations",
    deconvolution: AbstractDeconvolution | None = None,
    execution: ExecutionOptions | None = None,
) -> Float[Array, "*batch n_shells"] | Float[Array, "*batch n_shells n_multipoles"]:
    """The power spectrum of an input: the average of `|F(p)|^2` over the frequencies `p` of
    each shell of `grid`, in physical units.

    Equivalent to `estimate_polyspectrum(BinnedPowerspectrum(grid)(rfft_spectrum))`; use the
    estimator directly to keep the sums.

    **Arguments:**

    - `rfft_spectrum`: the input's rfft spectrum (`jax.numpy.fft.rfftn`), or a stack of them
      along a leading axis.
    - `grid`: the `FrequencyGrid` of the input.
    - `basis`: a `HarmonicBasis` with `max_l == max_L`, to resolve each shell's power by
      direction (`MultipolePowerspectrum`); the result gains a last axis of multipoles.
    - `normalization`: `"configurations"` (the default) for the power spectrum in physical
      units; `"power"` to divide by each shell's total power, which with a `basis` gives the
      multipoles relative to the monopole (without one, every value is 1).
    - `deconvolution`: with a `basis`, a known mixing of the multipoles to undo before
      reading, such as `GridDeconvolution()` (see `deconvolve`).
    - `execution`: an `ExecutionOptions`, which trades memory against speed.

    **Returns:** one value per shell of `grid` (and multipole, with a basis), with a leading
    batch axis for a stack.
    """
    if basis is not None:
        return _read(
            deconvolution,
            MultipolePowerspectrum(grid, basis, execution=execution)(rfft_spectrum),
            normalization=normalization,
        )
    estimator = BinnedPowerspectrum(grid, execution=execution)
    if _is_batched(grid, rfft_spectrum):
        return _read(
            deconvolution,
            estimator(rfft_spectrum, None, pairs=_self_pairs(rfft_spectrum)),
            normalization=normalization,
        )
    return _read(deconvolution, estimator(rfft_spectrum), normalization=normalization)


def bispectrum(
    rfft_spectrum: Inexact[Array, "..."],
    grid: FrequencyGrid,
    shell_1: Shells,
    shell_2: Shells,
    shell_3: Shells | None = None,
    *,
    basis: HarmonicBasis | None = None,
    normalization: Normalization = "configurations",
    deconvolution: AbstractDeconvolution | None = None,
    execution: ExecutionOptions | None = None,
) -> Float[Array, "..."]:
    """The bispectrum of an input: the average of `F(p1) F(p2) F(K)*` over triangles of
    frequencies `p1 + p2 = K` with `p1`, `p2` and `K` on shells `k1`, `k2` and `k3`, in
    physical units.

    With a `basis`, the third shell is left free and the result is resolved instead in
    multipoles of the legs' directions. Equivalent to
    `estimate_polyspectrum(BinnedBispectrum(grid, shell_1, shell_2, shell_3)(rfft_spectrum))`;
    use the estimator directly to keep the sums.

    **Arguments:**

    - `rfft_spectrum`: the input's rfft spectrum (`jax.numpy.fft.rfftn`), or a stack of them
      along a leading axis.
    - `grid`: the `FrequencyGrid` of the input.
    - `shell_1`, `shell_2`: the shells of `p1` and `p2`, as integers or arrays that
      broadcast; `grid.valid_shell_pairs()` lists the pairs a box allows.
    - `shell_3`: the shell of `K`, or `None` with a `basis`. `grid.valid_shell_triplets()`
      lists every triangle (with `all_orderings=True` for cross-bispectra, where the order
      matters).
    - `basis`: a `HarmonicBasis`, to resolve the legs' directions in multipoles instead of
      binning the third shell (`MultipoleBispectrum`); omit `shell_3`.
    - `normalization`: `"configurations"` (the default) for the bispectrum in physical units;
      `"power"` to divide by the input's own power over the same triangles, a dimensionless
      bicoherence.
    - `deconvolution`: with a `basis`, a known mixing of the multipoles to undo before
      reading, such as `GridDeconvolution()` (see `deconvolve`).
    - `execution`: an `ExecutionOptions`, which trades memory against speed.

    **Returns:** one value per configuration (or multipole), with a leading batch axis for a
    stack.
    """
    estimator = _bispectrum_estimator(grid, shell_1, shell_2, shell_3, basis, execution)
    if _is_batched(grid, rfft_spectrum):
        return _read(
            deconvolution,
            estimator(rfft_spectrum, None, pairs=_self_pairs(rfft_spectrum)),
            normalization=normalization,
        )
    return _read(deconvolution, estimator(rfft_spectrum), normalization=normalization)


def trispectrum(
    rfft_spectrum: Inexact[Array, "..."],
    grid: FrequencyGrid,
    shell_1: Shells,
    shell_2: Shells,
    shell_3: Shells | None = None,
    shell_4: Shells | None = None,
    *,
    connected: bool = True,
    parity: Literal["even", "odd"] = "even",
    basis: HarmonicBasis | None = None,
    normalization: Normalization = "configurations",
    deconvolution: AbstractDeconvolution | None = None,
    execution: ExecutionOptions | None = None,
) -> Float[Array, "..."]:
    """The trispectrum of an input per |K| bin: the average of `F(p1) F(p2) F(p3)* F(p4)*` over
    quadrilaterals of frequencies `p1 + p2 = p3 + p4 = K` with `p1` to `p4` on the given
    shells, in physical units.

    `connected=True` (the default) removes the disconnected part, which exists only where
    shells repeat. Equivalent to `estimate_polyspectrum(sums, connected=connected)` with
    `sums = BinnedTrispectrum(grid, shell_1, shell_2)(rfft_spectrum, rfft_spectrum)`; use the
    estimator directly to keep the sums.

    **Arguments:**

    - `rfft_spectrum`: the input's rfft spectrum (`jax.numpy.fft.rfftn`), or a stack of them
      along a leading axis.
    - `grid`: the `FrequencyGrid` of the input.
    - `shell_1`, `shell_2`: the shells of `p1` and `p2`, as integers or arrays that
      broadcast; `grid.valid_shell_pairs()` lists the pairs a box allows (with
      `include_equal=True`, equal shells too).
    - `shell_3`, `shell_4`: the shells of `p3` and `p4`; by default the same as `shell_1` and
      `shell_2`. `grid.valid_shell_quadruplets()` lists every distinct configuration.
    - `connected`: remove the disconnected part: the quadrilaterals whose legs simply pair
      up, which is all that noise or random phases have. What remains, the connected part, is
      the structure the power spectrum does not explain.
    - `parity`: `"odd"` for the parity-odd trispectrum, weighted by the triple product of the
      legs' directions; it has no disconnected part.
    - `basis`: a `HarmonicBasis`, to resolve each configuration's shape and orientation
      in multipoles instead of binning |K| (`MultipoleTrispectrum`). With a basis, `shell_3`
      alone leaves the fourth leg on any shell: the complete description of a map's
      trispectrum.
    - `normalization`: `"configurations"` (the default) for the trispectrum in physical units;
      `"power"` to divide by the input's own four-point power over the same quadrilaterals,
      a dimensionless value (see `estimate_polyspectrum`).
    - `deconvolution`: with a `basis`, a known mixing of the multipoles to undo before
      reading, such as `GridDeconvolution()` (see `deconvolve`).
    - `execution`: an `ExecutionOptions`, which trades memory against speed.

    **Returns:** one value per configuration and |K| bin (`nan` where a bin cannot be
    reached), with a leading batch axis for a stack.
    """
    if basis is not None:
        if parity != "even":
            raise ValueError("In multipoles, the parity-odd parts are among the multipoles.")
        multipoles = MultipoleTrispectrum(
            grid, shell_1, shell_2, shell_3, shell_4, basis=basis, execution=execution
        )
        if _is_batched(grid, rfft_spectrum):
            sums = multipoles(rfft_spectrum, None, pairs=_self_pairs(rfft_spectrum))
        else:
            sums = multipoles(rfft_spectrum, rfft_spectrum)
        return _read(deconvolution, sums, connected=connected, normalization=normalization)
    estimator = BinnedTrispectrum(
        grid,
        shell_1,
        shell_2,
        shell_3,
        shell_4,
        parity="both" if parity == "odd" else "even",
        execution=execution,
    )
    if _is_batched(grid, rfft_spectrum):
        sums = estimator(rfft_spectrum, None, pairs=_self_pairs(rfft_spectrum))
    else:
        sums = estimator(rfft_spectrum, rfft_spectrum)
    return _read(
        deconvolution, sums, connected=connected, parity=parity, normalization=normalization
    )


def fsc(
    rfft_spectrum_1: Inexact[Array, "..."],
    rfft_spectrum_2: Inexact[Array, "..."] | None,
    grid: FrequencyGrid,
    *,
    pairs: Pairs | None = None,
    execution: ExecutionOptions | None = None,
) -> Float[Array, "*batch n_shells"]:
    """The Fourier shell correlation (FSC; in 2D, the Fourier ring correlation) of two inputs:
    the correlation of their Fourier coefficients on each shell of `grid`.

    Equivalent to `correlate_shells(BinnedPowerspectrum(grid)(rfft_spectrum_1, rfft_spectrum_2))`.

    **Arguments:**

    - `rfft_spectrum_1`, `rfft_spectrum_2`: the inputs' rfft spectra; or two stacks of the
      same length, compared element by element; or, with `pairs`, stacks to index (`None`
      for the second compares inputs within the first).
    - `grid`: the `FrequencyGrid` of the inputs.
    - `pairs`: two index arrays into the stacks, the pairs of inputs to compare; each input's
      own sums are computed once.
    - `execution`: an `ExecutionOptions`, which trades memory against speed.

    **Returns:** one value per shell of `grid`, with a leading axis for stacks or pairs.
    """
    pairs = _two_inputs(grid, rfft_spectrum_1, rfft_spectrum_2, pairs)
    return correlate_shells(
        BinnedPowerspectrum(grid, execution=execution)(
            rfft_spectrum_1, rfft_spectrum_2, pairs=pairs
        )
    )


def tsc(
    rfft_spectrum_1: Inexact[Array, "..."],
    rfft_spectrum_2: Inexact[Array, "..."] | None,
    grid: FrequencyGrid,
    shell_1: Shells,
    shell_2: Shells,
    *,
    connected: bool = False,
    pairs: Pairs | None = None,
    pairing: Literal["self", "cross"] = "self",
    execution: ExecutionOptions | None = None,
) -> Float[Array, "..."]:
    """The trispectral shell correlation (TSC) of two inputs, per |K| bin.

    A pair map on shells `(k1, k2)` is the product, in real space, of an input band-passed to
    shell `k1` and band-passed to `k2`. The TSC is the cosine between two pair maps, as the
    FSC is between two inputs' Fourier coefficients, per bin of the pair maps' frequency |K|.

    With `pairing="self"` (the default), it compares each input's own pair map, Q_AA against
    Q_BB, as
    `correlate_shells(BinnedTrispectrum(grid, shell_1, shell_2)(rfft_spectrum_1, rfft_spectrum_2))`.
    With `pairing="cross"`, it compares pair maps with a leg from each input, Q_AB against
    Q_BA. Both are 1 for identical inputs and unchanged when the inputs are swapped; the cross
    pairing is `nan` for `k1 = k2`, where Q_AB = Q_BA.

    For multipole coefficients and the parity-odd TSC, which are not shell correlations, read
    the trispectrum's sums with `estimate_polyspectrum(sums, normalization="power")`.

    **Arguments:**

    - `rfft_spectrum_1`, `rfft_spectrum_2`: the inputs' rfft spectra; or two stacks of the
      same length, compared element by element; or, with `pairs`, stacks to index (`None`
      for the second compares inputs within the first).
    - `grid`: the `FrequencyGrid` of the inputs.
    - `shell_1`, `shell_2`: the pair of shells, as integers or arrays that broadcast;
      `grid.valid_shell_pairs()` lists the pairs a box allows (with `include_equal=True`,
      equal shells too).
    - `connected`: the connected TSC, with each sum minus its disconnected part: the
      quadrilaterals whose legs simply pair up, which is all that noise or random phases
      have. What remains, the connected part, is the structure the power spectrum does not
      explain.
    - `pairs`: two index arrays into the stacks, the pairs of inputs to compare; each input's
      own sums are computed once.
    - `pairing`: `"self"` or `"cross"`, as above.
    - `execution`: an `ExecutionOptions`, which trades memory against speed.

    **Returns:** one value per configuration and |K| bin, with a leading axis for stacks or
    pairs.
    """
    pairs = _two_inputs(grid, rfft_spectrum_1, rfft_spectrum_2, pairs)
    execution = _resolve_execution(execution)
    if pairing not in ("self", "cross"):
        raise ValueError(
            '`pairing` is "self" (each map\'s pair map, Q_AA against Q_BB) or "cross" (pair maps '
            "with a leg from each map, Q_AB against Q_BA): the two pairings of two maps that "
            "are 1 for identical maps and unchanged when the maps are swapped."
        )
    if pairing == "cross":
        return _cross_tsc(
            rfft_spectrum_1,
            rfft_spectrum_2,
            grid,
            shell_1,
            shell_2,
            connected=connected,
            pairs=pairs,
            execution=execution,
        )
    binned = BinnedTrispectrum(grid, shell_1, shell_2, execution=execution)
    if pairs is None:
        return correlate_shells(binned(rfft_spectrum_1, rfft_spectrum_2), connected=connected)
    return correlate_shells(
        binned(rfft_spectrum_1, rfft_spectrum_2, pairs=pairs), connected=connected
    )


def _read(deconvolution, sums, **options):
    """`estimate_polyspectrum`, after undoing `deconvolution` if one is given."""
    if deconvolution is not None:
        sums = deconvolve(sums, deconvolution)
    return estimate_polyspectrum(sums, **options)
