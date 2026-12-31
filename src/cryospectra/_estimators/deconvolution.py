"""Deconvolution: undoing a known linear mixing of the multipoles in estimator sums."""

import dataclasses
from abc import abstractmethod
from typing import Any, TypeVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from .._engines.bispectrum import MultipoleBispectrumSums
from .._engines.fisher import deconvolve_configurations
from .._engines.multipoles import MultipoleTrispectrumSums
from .._engines.power_multipoles import MultipolePowerspectrumSums, fisher_inverse
from .._grid import FrequencyGrid
from .._internal import EXACT


MultipoleSumsT = TypeVar(
    "MultipoleSumsT", MultipolePowerspectrumSums, MultipoleBispectrumSums, MultipoleTrispectrumSums
)


class AbstractDeconvolution(eqx.Module, strict=True):
    """Base class of a known linear mixing of the multipoles, undone by `deconvolve`."""

    @abstractmethod
    def _deconvolve(self, sums: Any) -> Any:
        """The sums with the mixing undone, marked `deconvolved`."""


class GridDeconvolution(AbstractDeconvolution, strict=True):
    """Undo the mixing of the multipoles caused by the grid's uneven sampling of directions.

    A shell's grid points sample directions unevenly, with the lattice's symmetry, so the
    multipole sums mix the multipoles: each responds to every multipole through a coupling
    matrix of the shell (or configuration of shells). Deconvolving applies the inverse of that
    matrix, so that the multipoles are the coefficients of the angular dependence itself.
    Configurations sampled too poorly for the basis are `nan`.

    Applies to multipole power spectra, bispectra, and trispectra in the three-shell form
    (`MultipoleTrispectrum` with `shell_3` alone).
    """

    def _deconvolve(self, sums: Any) -> Any:
        key, *rest = sums.configuration
        real_shape, shell_width, minimum_frequency, maximum_frequency = key
        grid = FrequencyGrid(
            real_shape,
            shell_width=shell_width,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )
        if isinstance(sums, MultipolePowerspectrumSums):
            inverse = jnp.asarray(fisher_inverse(grid, sums.basis), sums.cross.dtype)
            changed = {
                name: jnp.einsum("sab,...sb->...sa", inverse, getattr(sums, name), precision=EXACT)
                for name in ("cross", "self_1", "self_2")
            }
            return dataclasses.replace(sums, **changed, deconvolved=True)
        rows, shape = rest
        shells = tuple(np.asarray(column).reshape(shape) for column in zip(*rows, strict=True))
        if isinstance(sums, MultipoleBispectrumSums):
            return deconvolve_configurations(sums, ("cross",), grid, sums.basis, shells)
        if len(shells) != 3:
            raise ValueError(
                "Grid deconvolution of trispectra is implemented for the three-shell form "
                "(shell_1, shell_2, shell_3, with the fourth leg free)."
            )
        names = ("cross", "disconnected_cross")
        return deconvolve_configurations(sums, names, grid, sums.basis, shells)


def deconvolve(sums: MultipoleSumsT, deconvolution: AbstractDeconvolution) -> MultipoleSumsT:
    """Undo a known linear mixing of the multipoles in multipole sums.

    On a grid, the multipole sums mix the multipoles: a map whose power does not depend on
    direction still shows small anisotropic multipoles, from the grid's own symmetry, and an
    anisotropic map's power leaks into the monopole, the binned estimate. Deconvolve before
    reading the sums as usual:

        sums = cryospectra.MultipolePowerspectrum(grid, basis)(rfft)
        sums = cryospectra.deconvolve(sums, cryospectra.GridDeconvolution())
        values = cryospectra.estimate_polyspectrum(sums)

    **Arguments:**

    - `sums`: multipole sums, as an estimator returns them.
    - `deconvolution`: what to undo, such as `GridDeconvolution()`.

    **Returns:** sums of the same type, marked `deconvolved`.
    """
    if not isinstance(
        sums, MultipolePowerspectrumSums | MultipoleBispectrumSums | MultipoleTrispectrumSums
    ):
        raise TypeError(
            "Deconvolution needs multipole sums: a binned sum is one number per bin, and what "
            "leaked into it cannot be unmixed. Estimate multipoles, deconvolve, and read the "
            "monopole."
        )
    if sums.deconvolved:
        raise ValueError("These sums are already deconvolved.")
    if sums.configuration is None:
        raise ValueError(
            "These sums do not record their configuration: make them with an estimator."
        )
    return deconvolution._deconvolve(sums)
