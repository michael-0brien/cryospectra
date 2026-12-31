"""Shell-correlation estimators (FSC and TSC): front ends to the power-spectrum and
trispectrum estimators for comparing maps."""

import equinox as eqx
import numpy as np
from jaxtyping import Array, Inexact

from .._basis import HarmonicBasis
from .._engines.power_multipoles import MultipolePowerspectrumSums
from .._engines.powerspectrum import BinnedPowerspectrumSums
from .._engines.trispectrum import BinnedTrispectrumSums
from .._execution import ExecutionOptions, _resolve_execution
from .._grid import FrequencyGrid
from .base import AbstractEstimator
from .powerspectrum import BinnedPowerspectrum, MultipolePowerspectrum
from .trispectrum import BinnedTrispectrum


def _every_pair(n: int) -> tuple[np.ndarray, np.ndarray]:
    first, second = np.triu_indices(n, 1)
    return first, second


def _stack_size(grid: FrequencyGrid, maps: Array) -> int:
    if maps.ndim != len(grid.real_shape) + 1:
        raise ValueError(
            "Give two maps to compare them, or one stack of maps `(n, *rfftn_shape)` to compare "
            "every pair."
        )
    return maps.shape[0]


Pairs = tuple[np.ndarray, np.ndarray]


def _compare(estimator, grid: FrequencyGrid, maps, other, pairs: Pairs | None, ids):
    """Two maps; with `pairs` (and `ids`), the listed pairs of one stack or of two; otherwise
    every pair of one stack, once."""
    if pairs is not None:
        return estimator(maps, other, pairs=pairs, ids=ids)
    if other is not None:
        if ids is not None:
            raise ValueError("`ids` labels stacks: give `pairs` with them.")
        return estimator(maps, other)
    return estimator(maps, None, pairs=_every_pair(_stack_size(grid, maps)), ids=ids)


class BinnedFSC(AbstractEstimator, strict=True):
    """Estimate the Fourier shell correlation (FSC) of two maps, or of every pair in a stack.

    A front end to `BinnedPowerspectrum` for comparing maps; it returns the same sums. Read
    them with `correlate_shells` (the FSC curve of each pair) or `pairwise_correlation` (one
    pooled correlation per pair, as a table):

        sums = cryospectra.BinnedFSC(grid)(maps)  # maps: (n, *rfftn_shape)
        table = cryospectra.pairwise_correlation(sums)

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the maps.
    - `execution`: an `ExecutionOptions`, passed to the estimator underneath.
    """

    grid: FrequencyGrid
    execution: ExecutionOptions = eqx.field(static=True)

    def __init__(self, grid: FrequencyGrid, *, execution: ExecutionOptions | None = None):
        self.grid = grid
        self.execution = _resolve_execution(execution)

    def __call__(
        self,
        maps: Inexact[Array, "..."],
        other: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: Pairs | None = None,
    ) -> BinnedPowerspectrumSums:
        """Compute the sums for two maps, or for pairs of maps in stacks.

        **Arguments:**

        - `maps`: one map's `rfftn`, or a stack of them `(n, *rfftn_shape)`.
        - `other`: a second map's `rfftn`, or, with `pairs`, a second stack. If omitted (and
          without `pairs`), every pair of `maps` is compared, in the order of
          `numpy.triu_indices`.
        - `pairs`: two index arrays `(i, j)`: only `maps[i]` against `other[j]` (or `maps[j]`,
          without `other`) are compared.
        - `ids`: identifiers of the stacks' maps, recorded in the result as `pair_1` and
          `pair_2`, to label them when joining results with `concatenate_sums`.

        **Returns:** a `BinnedPowerspectrumSums`, with a leading pair axis for stacks.
        """
        estimator = BinnedPowerspectrum(self.grid, execution=self.execution)
        return _compare(estimator, self.grid, maps, other, pairs, ids)


class BinnedTSC(AbstractEstimator, strict=True):
    """Estimate the trispectral shell correlation (TSC) of two maps, or of every pair in a
    stack, over every pair of shells in a range of frequencies.

    A front end to `BinnedTrispectrum` on the diagonal: each map's pair map on shells
    `(k1, k2)` is compared with the other map's, bin by bin of |K|. The pairs of shells are every
    pair of distinct shells whose pair map stays below Nyquist (shell 0 excluded) and whose
    centres lie between `minimum_frequency` and `maximum_frequency`; `shell_pairs` lists them.
    Read the sums with `correlate_shells` (per pair of shells and |K| bin) or
    `pairwise_correlation` (one pooled correlation per pair of maps); both give the connected
    TSC with `connected=True`:

        sums = cryospectra.BinnedTSC(grid, maximum_frequency=1 / 12)(maps)
        table = cryospectra.pairwise_correlation(sums, connected=True)

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the maps.
    - `minimum_frequency`, `maximum_frequency`: the range of shell centres to use, in inverse
      units of `grid_spacing` (`None`: no bound).
    - `execution`: an `ExecutionOptions`, passed to the estimator underneath.
    """

    grid: FrequencyGrid
    estimator: BinnedTrispectrum

    def __init__(
        self,
        grid: FrequencyGrid,
        minimum_frequency: float | None = None,
        maximum_frequency: float | None = None,
        *,
        execution: ExecutionOptions | None = None,
    ):
        shell_1, shell_2 = (np.asarray(s) for s in grid.valid_shell_pairs(1))
        centres = np.asarray(grid.shell_centres())
        low = -np.inf if minimum_frequency is None else minimum_frequency
        high = np.inf if maximum_frequency is None else maximum_frequency
        inside = (centres >= low) & (centres <= high)
        keep = inside[shell_1] & inside[shell_2]
        shell_1, shell_2 = shell_1[keep], shell_2[keep]
        if shell_1.size == 0:
            raise ValueError(
                "No pair of shells lies between `minimum_frequency` and `maximum_frequency`."
            )
        self.grid = grid
        self.estimator = BinnedTrispectrum(
            grid, shell_1, shell_2, execution=_resolve_execution(execution)
        )

    @property
    def shell_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of shells compared, as two arrays of shell indices."""
        return np.asarray(self.estimator.shell_1), np.asarray(self.estimator.shell_2)

    def __call__(
        self,
        maps: Inexact[Array, "..."],
        other: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: Pairs | None = None,
    ) -> BinnedTrispectrumSums:
        """Compute the sums for two maps, or for pairs of maps in stacks, with the same
        arguments as `BinnedFSC`.

        **Returns:** a `BinnedTrispectrumSums`, with a leading pair axis for stacks.
        """
        return _compare(self.estimator, self.grid, maps, other, pairs, ids)


class MultipoleFSC(AbstractEstimator, strict=True):
    """Estimate the Fourier shell correlation (FSC) of maps resolved by direction: its
    multipoles, shell by shell.

    A front end to `MultipolePowerspectrum` for comparing maps; it returns the same sums. The
    monopole is the FSC (`correlate_shells`). With `normalization="power"`,
    `estimate_polyspectrum` gives every multipole normalized by the maps' power, the
    directional FSC (the quadrupole's phase, for example, gives the direction of best
    agreement):

        sums = cryospectra.MultipoleFSC(grid, basis)(map_a, map_b)
        directional = cryospectra.estimate_polyspectrum(sums, normalization="power")

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the maps.
    - `basis`: the `HarmonicBasis` of directions, with `max_l == max_L`, as for
      `MultipolePowerspectrum`.
    - `execution`: an `ExecutionOptions`, passed to the estimator underneath.
    """

    grid: FrequencyGrid
    basis: HarmonicBasis = eqx.field(static=True)
    execution: ExecutionOptions = eqx.field(static=True)

    def __init__(
        self,
        grid: FrequencyGrid,
        basis: HarmonicBasis,
        *,
        execution: ExecutionOptions | None = None,
    ):
        self.grid = grid
        self.basis = basis
        self.execution = _resolve_execution(execution)

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the results' last axis."""
        return self.basis._names(len(self.grid.real_shape), 1)

    def __call__(
        self,
        maps: Inexact[Array, "..."],
        other: Inexact[Array, "..."] | None = None,
        *,
        pairs: Pairs | None = None,
        ids: Pairs | None = None,
    ) -> MultipolePowerspectrumSums:
        """Compute the sums for two maps, or for pairs of maps in stacks, with the same
        arguments as `BinnedFSC`.

        **Returns:** a `MultipolePowerspectrumSums`, with the multipoles on the last axis (and
        a leading pair axis for stacks).
        """
        estimator = MultipolePowerspectrum(self.grid, self.basis, execution=self.execution)
        return _compare(estimator, self.grid, maps, other, pairs, ids)
