"""Reading estimator sums: `correlate_shells` (how alike two inputs are) and
`estimate_polyspectrum` (how much structure there is)."""

from typing import Literal, overload

import jax.numpy as jnp
from jaxtyping import Array, Float

from .._engines.bispectrum import (
    BinnedBispectrumSums,
    MultipoleBispectrumSums,
    binned_bispectrum,
)
from .._engines.multipoles import MultipoleTrispectrumSums
from .._engines.power_multipoles import (
    MultipolePowerspectrumSums,
    fsc_multipoles,
    powerspectrum_multipoles,
)
from .._engines.powerspectrum import BinnedPowerspectrumSums, binned_powerspectrum, fsc as _fsc
from .._engines.sums import safe_correlation
from .._engines.trispectrum import BinnedTrispectrumSums
from .._statistics import binned_trispectrum, multipole_trispectrum, tsc as _tsc, tsc_multipoles


Normalization = Literal["configurations", "power"]  # what a polyspectrum is relative to


@overload
def correlate_shells(sums: BinnedPowerspectrumSums) -> Float[Array, "*pairs n_shells"]: ...
@overload
def correlate_shells(sums: MultipolePowerspectrumSums) -> Float[Array, "... n_shells"]: ...
@overload
def correlate_shells(
    sums: BinnedTrispectrumSums,
    *,
    connected: bool = False,
    minimum_connected_fraction: float = 0.2,
) -> Float[Array, "..."]: ...
@overload
def correlate_shells(
    sums: MultipoleTrispectrumSums, *, connected: bool = False
) -> Float[Array, "..."]: ...
def correlate_shells(
    sums: BinnedPowerspectrumSums
    | MultipolePowerspectrumSums
    | BinnedBispectrumSums
    | MultipoleBispectrumSums
    | BinnedTrispectrumSums
    | MultipoleTrispectrumSums,
    *,
    connected: bool = False,
    minimum_connected_fraction: float = 0.2,
) -> Float[Array, "..."]:
    """Compute the shell correlation of two inputs from their sums: the FSC or the TSC.

    The correlation is the cross sum divided by the geometric mean of the two self sums: the
    cosine between two objects of the same kind, one from each input. It is at most 1, equal to
    1 for identical inputs, and unchanged when either input is scaled or the inputs are swapped.

    - From `BinnedPowerspectrumSums`: the Fourier shell correlation (FSC), per shell.
    - From `BinnedTrispectrumSums`: the trispectral shell correlation (TSC), per |K| bin, for
      configurations on the diagonal (map 2's shells equal to map 1's). With inputs `(A, B)`,
      it compares map A's pair map with map B's; with inputs `(A, B, B, A)`, the cross pair
      maps `Q_AB` and `Q_BA`.
    - From `MultipolePowerspectrumSums` or `MultipoleTrispectrumSums`: the FSC or TSC, from the
      monopole.

    A bispectrum has no shell correlation, nor do the other multipoles or the parity-odd
    trispectrum: read those with `estimate_polyspectrum(sums, normalization="power")`.

    **Arguments:**

    - `sums`: the output of a power-spectrum or trispectrum estimator, binned or multipole.
    - `connected`: trispectrum only. If `True`, the connected TSC: each sum minus its
      disconnected part, the part the power spectrum alone determines (all that noise or
      random phases contribute). The connected TSC is unbiased by independent noise; as a
      ratio of differences, it is not bounded by 1.
    - `minimum_connected_fraction`: binned trispectrum with `connected=True` only: |K| bins
      where either input's connected part is less than this fraction of its own sum are `nan`.

    **Returns:** the correlations, with the axes of the sums (for multipole sums, without the
    multipole axis).
    """
    match sums:
        case BinnedPowerspectrumSums():
            return _fsc(sums)
        case MultipolePowerspectrumSums():
            return fsc_multipoles(sums)[..., 0]  # the monopole: the FSC
        case BinnedBispectrumSums() | MultipoleBispectrumSums():
            raise TypeError(
                "A bispectrum has no shell correlation: three legs cannot be split into two "
                "objects of the same kind, one from each map. Read bispectrum sums, including "
                "cross-bispectra of several maps, with `estimate_polyspectrum`."
            )
        case BinnedTrispectrumSums():
            _require_diagonal(sums)
            return _tsc(sums, connected, minimum_connected_fraction, "even")
        case MultipoleTrispectrumSums():
            _require_diagonal(sums)
            return tsc_multipoles(sums, connected)[..., 0]  # the monopole: the TSC
        case _:
            raise TypeError(
                "`correlate_shells` takes power-spectrum or trispectrum sums, "
                f"not {type(sums).__name__}."
            )


def _require_diagonal(sums) -> None:
    """A TSC is a shell correlation only on the diagonal: map 2's legs on map 1's shells
    (in either order), so that the two pair maps are objects of the same kind."""
    if sums.shell_3 is None and sums.shell_4 is None:
        return
    if sums.shell_3 is not None and sums.shell_4 is not None:
        same = (sums.shell_3 == sums.shell_1) & (sums.shell_4 == sums.shell_2)
        swapped = (sums.shell_3 == sums.shell_2) & (sums.shell_4 == sums.shell_1)
        if bool(jnp.all(same | swapped)):
            return
    raise ValueError(
        "The TSC is a shell correlation only on the diagonal, with map 2's legs on map 1's "
        "shells: elsewhere it is not 1 for identical maps, nor unchanged when the maps are "
        "swapped. Read other configurations with `estimate_polyspectrum` (cross-trispectra), "
        "or pick the diagonal ones with `sums.diagonal()`."
    )


def _normalized_by_power(sums, connected: bool, parity: str, minimum_connected_fraction: float):
    """The cross sum over the geometric mean of the two self sums (the monopole's, for
    multipoles), for any sums: dimensionless and unchanged when an input is scaled."""
    match sums:
        case BinnedPowerspectrumSums():
            return _fsc(sums)
        case MultipolePowerspectrumSums():
            return fsc_multipoles(sums)
        case BinnedBispectrumSums():
            return safe_correlation(sums.cross, sums.self_1, sums.self_2)
        case MultipoleBispectrumSums():
            return safe_correlation(sums.cross, sums.self_1[..., None], sums.self_2[..., None])
        case BinnedTrispectrumSums():
            return _tsc(sums, connected, minimum_connected_fraction, parity)
        case MultipoleTrispectrumSums():
            if parity != "even":
                raise ValueError("In multipoles, the parity-odd parts are among the multipoles.")
            return tsc_multipoles(sums, connected, minimum_connected_fraction)
        case _:
            raise TypeError(
                "`estimate_polyspectrum` takes power-spectrum, bispectrum or trispectrum sums, "
                f"not {type(sums).__name__}."
            )


@overload
def estimate_polyspectrum(
    sums: BinnedPowerspectrumSums,
    *,
    normalization: Normalization = "configurations",
) -> Float[Array, "*pairs n_shells"]: ...
@overload
def estimate_polyspectrum(
    sums: MultipolePowerspectrumSums,
    *,
    normalization: Normalization = "configurations",
) -> Float[Array, "... n_shells n_multipoles"]: ...
@overload
def estimate_polyspectrum(
    sums: BinnedBispectrumSums | MultipoleBispectrumSums,
    *,
    normalization: Normalization = "configurations",
) -> Float[Array, "..."]: ...
@overload
def estimate_polyspectrum(
    sums: MultipoleTrispectrumSums,
    *,
    normalization: Normalization = "configurations",
    connected: bool = True,
    minimum_connected_fraction: float = 0.2,
) -> Float[Array, "..."]: ...
@overload
def estimate_polyspectrum(
    sums: BinnedTrispectrumSums,
    *,
    normalization: Normalization = "configurations",
    connected: bool = True,
    parity: Literal["even", "odd"] = "even",
    minimum_connected_fraction: float = 0.2,
) -> Float[Array, "..."]: ...
def estimate_polyspectrum(
    sums: BinnedPowerspectrumSums
    | MultipolePowerspectrumSums
    | BinnedBispectrumSums
    | MultipoleBispectrumSums
    | BinnedTrispectrumSums
    | MultipoleTrispectrumSums,
    *,
    normalization: Normalization = "configurations",
    connected: bool = True,
    parity: Literal["even", "odd"] = "even",
    minimum_connected_fraction: float = 0.2,
) -> Float[Array, "..."]:
    """Compute the binned polyspectrum (power spectrum, bispectrum or trispectrum) from
    estimator sums.

    The polyspectrum is the average, over each bin's configurations, of the product of Fourier
    coefficients, in physical units: `dx^((n - 1) d) / N` for an n-point spectrum in d
    dimensions, with `dx` the grid spacing and `N` the number of grid points.

    - From `BinnedPowerspectrumSums`: the power spectrum P(k), per shell.
    - From `BinnedBispectrumSums`: the bispectrum B(k1, k2, k3), per configuration.
    - From `BinnedTrispectrumSums`: the trispectrum T(k1, k2, k3, k4; |K|), per |K| bin.
    - From multipole sums: the same, per multipole.

    With different inputs, these are cross-spectra. The values match the idealized estimators of
    PolyBin3D, a cosmology package for binned power spectra and bispectra, whose wavenumbers are
    `2 pi` times cryospectra's.

    **Arguments:**

    - `sums`: the output of an estimator: binned (`BinnedPowerspectrum`, `BinnedBispectrum`,
      `BinnedTrispectrum`) or multipole (`MultipolePowerspectrum`, `MultipoleBispectrum`,
      `MultipoleTrispectrum`).
    - `normalization`: `"configurations"` (the default) gives the average over each bin's
      configurations, in physical units, as above. `"power"` divides the cross sum by the
      geometric mean of the two self sums (for multipoles, the monopole's): dimensionless and
      unchanged by scaling the inputs, but, unlike a shell correlation, not 1 for identical
      inputs. It gives the bicoherence, normalized multipole coefficients, and the parity-odd
      trispectrum relative to the inputs' own four-point power.
    - `connected`: trispectrum only. If `True`, subtract the disconnected part, the part the
      power spectrum alone determines (all that noise or random phases contribute); it is
      nonzero only where shells repeat.
    - `minimum_connected_fraction`: trispectrum with `normalization="power"` and `connected=True`
      only: values where either input's connected part is less than this fraction of its own
      sum are `nan`, since the normalization there divides by a difference of nearly equal sums.
      Set it to 0 to keep every value.
    - `parity`: trispectrum only. `"odd"` gives the parity-odd trispectrum, weighted by the
      triple product of the legs' directions; it has no disconnected part. Needs sums
      computed with `BinnedTrispectrum(..., parity="both")`.

    **Returns:** the polyspectrum, with the axes of the sums (multipoles on the last).
    """
    if normalization not in ("configurations", "power"):
        raise ValueError('`normalization` is "configurations" or "power".')
    if normalization == "power":
        return _normalized_by_power(sums, connected, parity, minimum_connected_fraction)
    match sums:
        case BinnedPowerspectrumSums():
            return binned_powerspectrum(sums)
        case MultipolePowerspectrumSums():
            return powerspectrum_multipoles(sums)
        case BinnedBispectrumSums() | MultipoleBispectrumSums():
            return binned_bispectrum(sums)
        case BinnedTrispectrumSums():
            return binned_trispectrum(sums, connected, parity)
        case MultipoleTrispectrumSums():
            if parity != "even":
                raise ValueError("In multipoles, the parity-odd parts are among the multipoles.")
            return multipole_trispectrum(sums, connected)
        case _:
            raise TypeError(
                "`estimate_polyspectrum` takes power-spectrum, bispectrum or trispectrum sums, "
                f"not {type(sums).__name__}."
            )
