"""The trispectrum estimators, binned and in multipoles."""

import dataclasses
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Inexact, Int

from .._basis import HarmonicBasis
from .._engines.fisher import configuration_of
from .._engines.multipoles import (
    MultipoleTrispectrumSums,
    _compute_multipole_sums,
    _multipole_counts,
)
from .._engines.shells import make_mode_weights
from .._engines.sums import concrete_indices
from .._engines.trispectrum import BinnedTrispectrumSums, _compute_trispectrum_sums
from .._execution import ExecutionOptions, _resolve_execution
from .._grid import FrequencyGrid
from .base import AbstractEstimator


Shells = int | Int[np.ndarray, "..."]
Pairs = tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]


FrozenShells = int | tuple
"""Shell indices stored on an estimator, as an int or nested tuple: hashable, so that they can
be static fields. `np.asarray` restores the array."""


def _freeze(shells) -> FrozenShells:
    value = concrete_indices(shells, "Shells").tolist()

    def to_tuple(x):
        return tuple(to_tuple(v) for v in x) if isinstance(x, list) else x

    return to_tuple(value)


def _broadcast(*shells):
    given = [concrete_indices(s, "Shells") for s in shells if s is not None]
    shape = np.broadcast_shapes(*(np.shape(s) for s in given))
    return [
        None if s is None else np.broadcast_to(concrete_indices(s, "Shells"), shape) for s in shells
    ]


class BinnedTrispectrum(AbstractEstimator, strict=True):
    """Estimate the binned trispectrum and the trispectral shell correlation (TSC):
    four-point sums for each configuration of shells, per bin of |K|.

    A quadrilateral is four wavevectors with `p1 + p2 = p3 + p4 = K`, each `p_i` in shell
    `k_i`. Map 1's shells `(k1, k2)` give its *pair map*, `Q(K)`, the sum of `F(p1) F(p2)` over
    `p1 + p2 = K`; map 2's shells `(k3, k4)` give another. The sums compare the two pair maps,
    bin by bin of |K|. Read them with `estimate_polyspectrum` (the trispectrum) or
    `correlate_shells` (the TSC).

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `shell_1`, `shell_2`: map 1's pair of shells, as integer indices or arrays of them that
      broadcast together. Equal shells are allowed.
    - `shell_3`, `shell_4`: map 2's pair of shells. If omitted, map 1's: the *diagonal*, which
      the TSC uses. `FrequencyGrid.valid_shell_quadruplets` lists every configuration, and
      `BinnedTrispectrumSums.diagonal` picks out the diagonal ones from a result.
    - `parity`: `"even"` for the usual sums; `"both"` also computes the parity-odd cross sum
      (`BinnedTrispectrumSums.odd_cross`), read with `estimate_polyspectrum(..., parity="odd")`,
      at about three times the cost.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.shell` and, with `pairs`, `batch_sizes.pair`.
    """

    grid: FrequencyGrid
    shell_1: FrozenShells = eqx.field(static=True)
    shell_2: FrozenShells = eqx.field(static=True)
    shell_3: FrozenShells | None = eqx.field(static=True)
    shell_4: FrozenShells | None = eqx.field(static=True)
    parity: Literal["even", "both"] = eqx.field(static=True)
    execution: ExecutionOptions = eqx.field(static=True)

    def __init__(
        self,
        grid: FrequencyGrid,
        shell_1: Shells,
        shell_2: Shells,
        shell_3: Shells | None = None,
        shell_4: Shells | None = None,
        *,
        parity: Literal["even", "both"] = "even",
        execution: ExecutionOptions | None = None,
    ):
        if (shell_3 is None) != (shell_4 is None):
            raise ValueError(
                "Give map 2's two shells (`shell_3` and `shell_4`), or neither to use "
                "map 1's (the diagonal)."
            )
        self.grid = grid
        first, second, third, fourth = _broadcast(shell_1, shell_2, shell_3, shell_4)
        assert first is not None and second is not None
        self.shell_1, self.shell_2 = _freeze(first), _freeze(second)
        self.shell_3 = None if third is None else _freeze(third)
        self.shell_4 = None if fourth is None else _freeze(fourth)
        if parity not in ("even", "both"):
            raise ValueError("`parity` is 'even' or 'both' (which adds the parity-odd sum).")
        self.parity = parity
        self.execution = _resolve_execution(execution)

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        rfft_spectrum_3: Inexact[Array, "..."] | None = None,
        rfft_spectrum_4: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    ) -> BinnedTrispectrumSums:
        """Compute the sums for one, two or four inputs, or for listed pairs of inputs.

        Each quadrilateral contributes `F_1(p1) F_2(p2) F_3*(p3) F_4*(p4)`: the inputs fill
        the legs in order. One input fills all four; two give `(A, A, B, B)`, map A's pair
        map against map B's; four give one input per leg, such as `(A, B, B, A)`.

        **Arguments:**

        - `rfft_spectrum_1`, `rfft_spectrum_2`, `rfft_spectrum_3`, `rfft_spectrum_4`: the
          inputs' `rfftn`. With `pairs`, two stacks of them along a leading axis (`None` for
          the second: pairs within one stack).
        - `pairs`: two index arrays `(i, j)` into the two stacks; only the listed pairs are
          compared, and each input's own work is done once.
        - `ids`: identifiers of the two stacks' inputs, recorded in the result as `pair_1` and
          `pair_2` (by default, their positions in the stacks).

        **Returns:** a `BinnedTrispectrumSums`, with a leading pair axis given `pairs`.
        """
        four = rfft_spectrum_3 is not None or rfft_spectrum_4 is not None
        if four and (rfft_spectrum_2 is None or rfft_spectrum_3 is None or rfft_spectrum_4 is None):
            raise ValueError("Pass one input, two, or four (one per leg).")
        if four and (pairs is not None or self.parity == "both"):
            raise ValueError('Four inputs are compared one call at a time, with `parity="even"`.')
        if rfft_spectrum_2 is None and pairs is None:
            rfft_spectrum_2 = rfft_spectrum_1  # one input fills all four legs
        grid = self.grid
        return _compute_trispectrum_sums(
            rfft_spectrum_1,
            rfft_spectrum_2,
            grid.radial_frequencies,
            np.asarray(self.shell_1),
            np.asarray(self.shell_2),
            grid.grid_spacing,
            real_shape=grid.real_shape,
            pairs=pairs,
            ids=ids,
            shell_3=None if self.shell_3 is None else np.asarray(self.shell_3),
            shell_4=None if self.shell_4 is None else np.asarray(self.shell_4),
            shell_width=grid.shell_width,
            minimum_frequency=grid.minimum_frequency,
            maximum_frequency=grid.maximum_frequency,
            frequencies=grid.frequencies if self.parity == "both" else None,
            parity_odd=self.parity == "both",
            shell_batch_size=self.execution.batch_sizes.shell,
            input_batch_size=self.execution.batch_sizes.pair,
            rfft_spectrum_3=rfft_spectrum_3,
            rfft_spectrum_4=rfft_spectrum_4,
        )


class MultipoleTrispectrum(AbstractEstimator, strict=True):
    """Estimate the trispectrum in multipoles: four-point sums for each configuration of
    shells, resolved by the directions of the legs.

    Each quadrilateral (`p1 + p2 = p3 + p4 = K`, `K != 0`) is weighted by every function of
    `basis` of the directions of `p1`, `p2` and `p3`, `basis(p1, p2, p3)`. Unlike
    `BinnedTrispectrum`, the sums add up every |K|. Read them with `estimate_polyspectrum` or
    `correlate_shells` (the TSC, from the monopole).

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `shell_1`, `shell_2`: map 1's pair of shells, as integer indices or arrays of them that
      broadcast together.
    - `shell_3`, `shell_4`: map 2's shells. If both are omitted, map 1's (the diagonal, which
      the TSC uses); if both are given, the configuration `(k1, k2, k3, k4)`, as for
      `BinnedTrispectrum`. With `shell_3` alone, map 2's second leg is free, on any shell:
      the three shells and the multipoles then describe every quadrilateral once, the complete
      description of a map's trispectrum. This needs `k1 + k2 + k3` below Nyquist.
    - `basis`: the `HarmonicBasis`; by default `HarmonicBasis(max_l=2)`, the isotropic
      multipoles up to leg degree 2. `multipole_names` lists the multipoles, in the order of
      the results' last axis.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.shell`, `batch_sizes.harmonic` and `kernels`, and,
      with `pairs`, `batch_sizes.pair`.
    """

    grid: FrequencyGrid
    shell_1: FrozenShells = eqx.field(static=True)
    shell_2: FrozenShells = eqx.field(static=True)
    shell_3: FrozenShells | None = eqx.field(static=True)
    shell_4: FrozenShells | None = eqx.field(static=True)
    basis: HarmonicBasis = eqx.field(static=True)
    execution: ExecutionOptions = eqx.field(static=True)

    def __init__(
        self,
        grid: FrequencyGrid,
        shell_1: Shells,
        shell_2: Shells,
        shell_3: Shells | None = None,
        shell_4: Shells | None = None,
        *,
        basis: HarmonicBasis | None = None,
        execution: ExecutionOptions | None = None,
    ):
        if shell_4 is not None and shell_3 is None:
            raise ValueError("Give `shell_3` with `shell_4`.")
        self.grid = grid
        first, second, third, fourth = _broadcast(shell_1, shell_2, shell_3, shell_4)
        assert first is not None and second is not None
        self.shell_1, self.shell_2 = _freeze(first), _freeze(second)
        self.shell_3 = None if third is None else _freeze(third)
        self.shell_4 = None if fourth is None else _freeze(fourth)
        self.basis = HarmonicBasis() if basis is None else basis
        self.basis._labels(len(grid.real_shape), 3)  # raises for a basis unusable with three legs
        self.execution = _resolve_execution(execution)

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the results' last axis."""
        return self.basis._names(len(self.grid.real_shape), 3)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's parity, in the order of the results' last axis: "odd" if a mirror
        image changes its sign (it then measures the hand), "even" if not, and "none" for a 2D
        rotating multipole, which a mirror image mixes with its partner."""
        return self.basis._parities(len(self.grid.real_shape), 3)

    def _engine(self, rfft_1, rfft_2, rfft_3, rfft_4) -> tuple:
        """The engine's six sums for one set of inputs."""
        grid = self.grid
        free_fourth = self.shell_3 is not None and self.shell_4 is None
        return _compute_multipole_sums(
            rfft_1,
            rfft_2,
            grid.frequencies,
            np.asarray(self.shell_1),
            np.asarray(self.shell_2),
            None if self.shell_3 is None else np.asarray(self.shell_3),
            (
                np.full(np.shape(self.shell_1), -1)  # -1: a free fourth leg
                if free_fourth
                else (None if self.shell_4 is None else np.asarray(self.shell_4))
            ),
            real_shape=grid.real_shape,
            basis=self.basis,
            shell_batch_size=self.execution.batch_sizes.shell,
            harmonic_batch_size=self.execution.batch_sizes.harmonic,
            kernels=self.execution.kernels,
            shell_width=grid.shell_width,
            minimum_frequency=grid.minimum_frequency,
            maximum_frequency=grid.maximum_frequency,
            rfft_spectrum_3=rfft_3,
            rfft_spectrum_4=rfft_4,
        )._sums()

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        rfft_spectrum_3: Inexact[Array, "..."] | None = None,
        rfft_spectrum_4: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    ) -> MultipoleTrispectrumSums:
        """Compute the sums for one, two or four inputs, or for listed pairs of inputs, with
        the same arguments as `BinnedTrispectrum`: one input fills all four legs, two give
        `(A, A, B, B)`, four give one input per leg.

        **Returns:** a `MultipoleTrispectrumSums`, with the multipoles on the last axis (and a
        leading pair axis given `pairs`).
        """
        four = rfft_spectrum_3 is not None or rfft_spectrum_4 is not None
        if four and (rfft_spectrum_2 is None or rfft_spectrum_3 is None or rfft_spectrum_4 is None):
            raise ValueError("Pass one input, two, or four (one per leg).")
        if four and pairs is not None:
            raise ValueError("Four inputs are compared one call at a time.")
        grid = self.grid
        free_fourth = self.shell_3 is not None and self.shell_4 is None
        pair_1 = pair_2 = None
        if pairs is None:
            second = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
            sums_6 = self._engine(rfft_spectrum_1, second, rfft_spectrum_3, rfft_spectrum_4)
        else:
            index_1, index_2 = (concrete_indices(x, "`pairs` indices") for x in pairs)
            if index_1.shape != index_2.shape or index_1.ndim != 1:
                raise ValueError(
                    "`pairs` must be two one-dimensional index arrays of equal length."
                )
            n_dims = len(grid.real_shape)
            stack_2 = rfft_spectrum_1 if rfft_spectrum_2 is None else rfft_spectrum_2
            if rfft_spectrum_1.ndim != n_dims + 1 or stack_2.ndim != n_dims + 1:
                raise ValueError(
                    "With `pairs`, inputs must be stacks of rfft spectra with one leading axis."
                )
            sums_6 = jax.lax.map(
                lambda ij: self._engine(rfft_spectrum_1[ij[0]], stack_2[ij[1]], None, None),
                (jnp.asarray(index_1), jnp.asarray(index_2)),
                batch_size=self.execution.batch_sizes.pair,
            )
            if ids is None:
                ids_1 = np.arange(rfft_spectrum_1.shape[0])
                ids_2 = ids_1 if rfft_spectrum_2 is None else np.arange(stack_2.shape[0])
            else:
                ids_1, ids_2 = (np.asarray(x, dtype=int) for x in ids)
            pair_1, pair_2 = jnp.asarray(ids_1[index_1]), jnp.asarray(ids_2[index_2])
        # Count each configuration's quadrilaterals: its shells as positions in the sorted
        # distinct shells, padded to four legs.
        centres = grid.shell_centres()
        given = [
            np.asarray(s)
            for s in (self.shell_1, self.shell_2, self.shell_3, self.shell_4)
            if s is not None
        ]
        configurations = list(zip(*(np.ravel(s) for s in given), strict=True))
        distinct = sorted({int(k) for c in configurations for k in c})
        position = {k: i for i, k in enumerate(distinct)}
        positions = [[position[int(k)] for k in c] for c in configurations]
        if len(given) == 2:
            positions = [[a, b, a, b] for a, b in positions]
        elif len(given) == 3:
            positions = [[a, b, c, c] for a, b, c in positions]
        counts = _multipole_counts(
            grid.shell_indices,
            make_mode_weights(grid.rfftn_shape, grid.real_shape).astype(jnp.real(sums_6[0]).dtype),
            jnp.asarray(distinct),
            jnp.asarray(positions),
            real_shape=grid.real_shape,
            free_fourth=free_fourth,
        ).reshape(np.shape(self.shell_1))
        sums = MultipoleTrispectrumSums(
            *sums_6,
            basis=self.basis,
            shell_1=centres[np.asarray(self.shell_1)],
            shell_2=centres[np.asarray(self.shell_2)],
            shell_3=None if self.shell_3 is None else centres[np.asarray(self.shell_3)],
            shell_4=None if self.shell_4 is None else centres[np.asarray(self.shell_4)],
            n_quadrilaterals=counts,
            grid_spacing=grid.grid_spacing,
            real_shape=grid.real_shape,
            pair_1=pair_1,
            pair_2=pair_2,
        )
        legs = (self.shell_1, self.shell_2, self.shell_3, self.shell_4)
        configuration = configuration_of(grid, *(k for k in legs if k is not None))
        return dataclasses.replace(sums, configuration=configuration)
