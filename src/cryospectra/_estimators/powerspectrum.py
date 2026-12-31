"""The power-spectrum estimators, binned and in multipoles."""

import dataclasses

import equinox as eqx
import numpy as np
from jaxtyping import Array, Inexact, Int

from .._basis import HarmonicBasis
from .._engines.fisher import configuration_of
from .._engines.power_multipoles import (
    MultipolePowerspectrumSums,
    compute_powerspectrum_multipole_sums,
)
from .._engines.powerspectrum import BinnedPowerspectrumSums, compute_powerspectrum_sums
from .._execution import ExecutionOptions, _resolve_execution
from .._grid import FrequencyGrid
from .base import AbstractEstimator


class BinnedPowerspectrum(AbstractEstimator, strict=True):
    """Estimate the binned power spectrum of an input, or the cross power spectrum of two.

    Computes, for each shell of `grid`, the sums from which `estimate_polyspectrum` forms the
    power spectrum and `correlate_shells` the Fourier shell correlation (FSC).

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.pair`, with `pairs`.
    """

    grid: FrequencyGrid
    execution: ExecutionOptions = eqx.field(static=True)

    def __init__(self, grid: FrequencyGrid, *, execution: ExecutionOptions | None = None):
        self.grid = grid
        self.execution = _resolve_execution(execution)

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        *,
        pairs: tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]] | None = None,
        ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    ) -> BinnedPowerspectrumSums:
        """Compute the sums for one input or two, or for listed pairs of inputs.

        **Arguments:**

        - `rfft_spectrum_1`, `rfft_spectrum_2`: the inputs' `rfftn`, each of the grid's
          `rfftn_shape`; `None` for the second compares the first with itself. With `pairs`,
          two stacks of them along a leading axis (`None` for the second: pairs within one).
        - `pairs`: two index arrays `(i, j)` into the two stacks; only the listed pairs are
          compared, and each input's own sums are computed once.
        - `ids`: identifiers of the two stacks' inputs, recorded in the result as `pair_1` and
          `pair_2` (by default, their positions in the stacks).

        **Returns:** a `BinnedPowerspectrumSums`, with a leading pair axis given `pairs`.
        """
        return compute_powerspectrum_sums(
            self.grid,
            rfft_spectrum_1,
            rfft_spectrum_2,
            pairs=pairs,
            ids=ids,
            input_batch_size=self.execution.batch_sizes.pair,
        )


class MultipolePowerspectrum(AbstractEstimator, strict=True):
    """Estimate the power spectrum, or cross power spectrum, resolved by direction: its
    multipoles, shell by shell.

    Each Fourier coefficient is weighted by every function of `basis` of its direction. Read the
    sums with `estimate_polyspectrum` (the power-spectrum multipoles) or `correlate_shells` (the
    FSC, from the monopole).

    Two effects of the grid:

    - Rotating multipoles are meaningful only for shells inside the sphere inscribed in the
      frequency cube (below Nyquist, 0.5 in grid units): beyond it, shells are cut by the cube.
    - A shell's grid points sample directions unevenly, with the lattice's symmetry, so even an
      isotropic input (such as white noise) shows small anisotropic multipoles. `deconvolve`
      with `GridDeconvolution` corrects for this.

    **Arguments:**

    - `grid`: the `FrequencyGrid` of the inputs.
    - `basis`: the `HarmonicBasis`. With one leg, a degree is a rotation degree, so the basis
      needs `max_l == max_L`, such as `HarmonicBasis(max_l=4, max_L=4)`.
    - `execution`: an `ExecutionOptions`, how the work is scheduled (memory against speed); this
      estimator reads its `batch_sizes.pair`.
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
        basis._labels(len(grid.real_shape), 1)  # raises for a basis unusable with one leg

    @property
    def multipole_names(self) -> tuple[str, ...]:
        """A readable name for each multipole, in the order of the results' last axis."""
        return self.basis._names(len(self.grid.real_shape), 1)

    @property
    def multipole_parities(self) -> tuple[str, ...]:
        """Each multipole's parity, in the order of the results' last axis: "odd" if a mirror
        image changes its sign (it then measures the hand), "even" if not, and "none" for a 2D
        rotating multipole, which a mirror image mixes with its partner."""
        return self.basis._parities(len(self.grid.real_shape), 1)

    def __call__(
        self,
        rfft_spectrum_1: Inexact[Array, "..."],
        rfft_spectrum_2: Inexact[Array, "..."] | None = None,
        *,
        pairs: tuple[Int[np.ndarray, " n_pairs"], Int[np.ndarray, " n_pairs"]] | None = None,
        ids: tuple[Int[np.ndarray, " n_1"], Int[np.ndarray, " n_2"]] | None = None,
    ) -> MultipolePowerspectrumSums:
        """Compute the sums for one input or two, or for listed pairs of inputs.

        Takes the same arguments as `BinnedPowerspectrum`, except that without `pairs` the
        inputs may share any leading batch axes, compared element by element.

        **Returns:** a `MultipolePowerspectrumSums`, with the multipoles on the last axis.
        """
        result = compute_powerspectrum_multipole_sums(
            self.grid,
            self.basis,
            rfft_spectrum_1,
            rfft_spectrum_2,
            pairs=pairs,
            ids=ids,
            input_batch_size=self.execution.batch_sizes.pair,
        )
        return dataclasses.replace(result, configuration=configuration_of(self.grid))
