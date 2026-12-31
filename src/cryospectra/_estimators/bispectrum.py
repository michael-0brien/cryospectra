"""The bispectrum estimators, binned and in multipoles."""

import dataclasses

import equinox as eqx
import numpy as np
from jaxtyping import Array, Inexact, Int

from .._basis import HarmonicBasis
from .._engines.bispectrum import (
    BinnedBispectrumSums,
    MultipoleBispectrumSums,
    compute_bispectrum_sums,
)
from .._engines.fisher import configuration_of
from .._engines.sums import concrete_indices
from .._execution import ExecutionOptions, _resolve_execution
from .._grid import FrequencyGrid
from .base import AbstractEstimator


Shells = int | Int[np.ndarray, "..."]
Pairs = tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]]
Ids = tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]]


FrozenShells = int | tuple
"""Shell indices stored on an estimator, as an int or nested tuple: hashable, so that they can
be static fields. `np.asarray` restores the array."""


def _freeze(shells) -> FrozenShells:
    value = concrete_indices(shells, "Shells").tolist()

    def to_tuple(x):
        return tuple(to_tuple(v) for v in x) if isinstance(x, list) else x

    return to_tuple(value)


class BinnedBispectrum(AbstractEstimator, strict=True):
    """Estimate the binned bispectrum: three-point sums for each triangle of shells
    `(k1, k2, k3)`.

    A triangle is three wavevectors with `p1 + p2 = p3`, each `p_i` in shell `k_i`. Read the
    sums with `estimate_polyspectrum`.

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `shell_1`, `shell_2`, `shell_3`: the three shells, as integer indices or arrays of them
      that broadcast together. `FrequencyGrid.valid_shell_triplets` lists every triangle, as in
      PolyBin3D.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.shell` and, with `pairs`, `batch_sizes.pair`.
    """

    grid: FrequencyGrid
    execution: ExecutionOptions = eqx.field(static=True)
    shell_1: FrozenShells = eqx.field(static=True)
    shell_2: FrozenShells = eqx.field(static=True)
    shell_3: FrozenShells = eqx.field(static=True)

    def __init__(
        self,
        grid: FrequencyGrid,
        shell_1: Shells,
        shell_2: Shells,
        shell_3: Shells,
        *,
        execution: ExecutionOptions | None = None,
    ):
        self.grid = grid
        self.execution = _resolve_execution(execution)
        self.shell_1 = _freeze(shell_1)
        self.shell_2 = _freeze(shell_2)
        self.shell_3 = _freeze(shell_3)

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        rfft_spectrum_3: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: Ids | None = None,
    ) -> BinnedBispectrumSums:
        """Compute the sums for one, two or three inputs, or for listed pairs of inputs.

        Input 1 fills `p1`, input 2 `p2` and input 3 `p3`, so that one input gives its
        bispectrum and several a cross-bispectrum.

        **Arguments:**

        - `rfft_spectrum_1`, `rfft_spectrum_2`, `rfft_spectrum_3`: the inputs' `rfftn`;
          `None` reuses the input before. With `pairs`, two stacks: the first fills `p1` and
          `p2`, the second `p3` (`None` for the second: pairs within one stack).
        - `pairs`: two index arrays `(i, j)`: input `i` of the first stack against input `j`
          of the second. Only the listed pairs are computed, and each input's pair maps once.
        - `ids`: identifiers of the two stacks' inputs, recorded in the result as `pair_1` and
          `pair_2` (by default, their positions in the stacks).

        **Returns:** a `BinnedBispectrumSums`, with the shells' broadcast shape (after a
        leading pair axis, given `pairs`).
        """
        if pairs is not None and rfft_spectrum_3 is not None:
            raise ValueError("With `pairs`, pass two stacks: the pair's and the single factor's.")
        result = compute_bispectrum_sums(
            self.grid,
            tuple(np.asarray(x) for x in (self.shell_1, self.shell_2, self.shell_3)),
            None,
            rfft_spectrum_1,
            rfft_spectrum_2,
            rfft_spectrum_3,
            pairs=pairs,
            ids=ids,
            shell_batch_size=self.execution.batch_sizes.shell,
            input_batch_size=self.execution.batch_sizes.pair,
        )
        assert isinstance(result, BinnedBispectrumSums)
        return result


class MultipoleBispectrum(AbstractEstimator, strict=True):
    """Estimate the bispectrum in multipoles: three-point sums for each pair of shells
    `(k1, k2)`, resolved by the directions of the two legs.

    Each triangle `p1 + p2 = p3`, with `p1` in shell k1, `p2` in shell k2 and `p3` anywhere
    the pair reaches, is weighted by every function of `basis`, `basis(p1, p2)`. The isotropic
    functions resolve the triangle's shape (the angle between `p1` and `p2`; in 3D,
    `sqrt(2l + 1) P_l(cos theta)`), and the rotating ones (`max_L` above 0) also its
    orientation. Read the sums with `estimate_polyspectrum`.

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `shell_1`, `shell_2`: the two shells, as integer indices or arrays of them that broadcast
      together.
    - `basis`: the `HarmonicBasis`; by default `HarmonicBasis(max_l=2)`, the isotropic
      multipoles up to degree 2. `multipole_names` lists the multipoles, in the order of
      the results' last axis.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.shell`, `batch_sizes.harmonic` and `kernels`,
      and, with `pairs`, `batch_sizes.pair`.
    """

    grid: FrequencyGrid
    execution: ExecutionOptions = eqx.field(static=True)
    shell_1: FrozenShells = eqx.field(static=True)
    shell_2: FrozenShells = eqx.field(static=True)
    basis: HarmonicBasis = eqx.field(static=True)

    def __init__(
        self,
        grid: FrequencyGrid,
        shell_1: Shells,
        shell_2: Shells,
        *,
        basis: HarmonicBasis | None = None,
        execution: ExecutionOptions | None = None,
    ):
        self.grid = grid
        self.execution = _resolve_execution(execution)
        self.shell_1 = _freeze(shell_1)
        self.shell_2 = _freeze(shell_2)
        self.basis = HarmonicBasis() if basis is None else basis
        self.basis._labels(len(grid.real_shape), 2)  # raises for a basis unusable with two legs

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the results' last axis."""
        return self.basis._names(len(self.grid.real_shape), 2)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's parity, in the order of the results' last axis: "odd" if a mirror
        image changes its sign (it then measures the hand), "even" if not, and "none" for a 2D
        rotating multipole, which a mirror image mixes with its partner."""
        return self.basis._parities(len(self.grid.real_shape), 2)

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        rfft_spectrum_3: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: Ids | None = None,
    ) -> MultipoleBispectrumSums:
        """Compute the sums for one, two or three inputs, or for listed pairs of inputs, with
        the same arguments as `BinnedBispectrum`.

        **Returns:** a `MultipoleBispectrumSums`, with the multipoles on the last axis.
        """
        if pairs is not None and rfft_spectrum_3 is not None:
            raise ValueError("With `pairs`, pass two stacks: the pair's and the single factor's.")
        result = compute_bispectrum_sums(
            self.grid,
            tuple(np.asarray(x) for x in (self.shell_1, self.shell_2)),
            self.basis,
            rfft_spectrum_1,
            rfft_spectrum_2,
            rfft_spectrum_3,
            pairs=pairs,
            ids=ids,
            shell_batch_size=self.execution.batch_sizes.shell,
            input_batch_size=self.execution.batch_sizes.pair,
            harmonic_batch_size=self.execution.batch_sizes.harmonic,
            kernels=self.execution.kernels,
        )
        assert isinstance(result, MultipoleBispectrumSums)
        configuration = configuration_of(self.grid, self.shell_1, self.shell_2)
        return dataclasses.replace(result, configuration=configuration)
