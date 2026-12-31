"""Statistics of trispectrum sums. Public through `cryospectra.correlate_shells`,
`estimate_polyspectrum` and `connected_fraction`."""

import math

import jax.numpy as jnp
from jaxtyping import Array, Float

from ._engines.internal import safe_correlation, safe_divide
from ._engines.multipoles import MultipoleTrispectrumSums
from ._engines.trispectrum import BinnedTrispectrumSums


def _connected_parts(
    sums: BinnedTrispectrumSums | MultipoleTrispectrumSums,
) -> tuple[Array, Array, Array]:
    """The connected cross and self sums: each sum minus its disconnected part."""
    return (
        sums.cross - sums.disconnected_cross,
        sums.self_1 - sums.disconnected_1,
        sums.self_2 - sums.disconnected_2,
    )


def connected_fraction(
    sums: BinnedTrispectrumSums | MultipoleTrispectrumSums,
) -> Float[Array, "... 2"]:
    """The share of each input's four-point signal that its power spectrum does not explain:
    near 0 for noise or random phases, large for structured maps.

    For each entry of the sums, `(S_ii - D_ii) / S_ii`, where `S_ii` is input `i`'s own
    four-point sum (the power of its pair map) and `D_ii` its disconnected part, the
    quadrilaterals whose legs simply pair up. The connected readers (`connected=True`) divide
    by `S_ii - D_ii`, so they return `nan` where this share is below their
    `minimum_connected_fraction`: there the input has no structure to compare, and the ratio
    would be dominated by rounding error.

    **Arguments:**

    - `sums`: trispectrum sums, in |K| bins or in multipoles.

    **Returns:** an array with the axes of `sums` and a last axis of two, one entry per input.
    """
    return jnp.stack(
        [
            (sums.self_1 - sums.disconnected_1) / sums.self_1,
            (sums.self_2 - sums.disconnected_2) / sums.self_2,
        ],
        axis=-1,
    )


def tsc(
    sums: BinnedTrispectrumSums,
    connected: bool,
    minimum_connected_fraction: float = 0.2,
    parity: str = "even",
) -> Float[Array, "..."]:
    """The TSC, `Re S_12 / sqrt(S_11 S_22)`, or connected, with each sum minus its
    disconnected part: `nan` where a bin cannot be reached or, connected, where either
    input's connected fraction is below `minimum_connected_fraction`. With
    `parity="odd"`, the parity-odd cross sum over the same (even) self sums; it has no
    disconnected part."""
    if connected:
        cross, self_1, self_2 = _connected_parts(sums)
    else:
        cross, self_1, self_2 = sums.cross, sums.self_1, sums.self_2
    if parity == "odd":
        cross = _odd_cross(sums)
    elif parity != "even":
        raise ValueError("`parity` is 'even' or 'odd'.")
    reachable = sums.n_quadrilaterals > 0
    if not connected:
        return safe_correlation(cross, self_1, self_2, reachable)
    enough = jnp.all(connected_fraction(sums) >= minimum_connected_fraction, axis=-1)
    return safe_correlation(cross, jnp.abs(self_1), jnp.abs(self_2), enough & reachable)


def tsc_multipoles(
    sums: MultipoleTrispectrumSums, connected: bool, minimum_connected_fraction: float = 0.0
) -> Float[Array, "..."]:
    """Every multipole's cross sum over the geometric mean of the (0, 0, 0) multipole's
    self sums, the only ones that are always positive; connected, with every sum minus its
    disconnected part, and `nan` where either input's connected share of its monopole self
    sum is below `minimum_connected_fraction`."""
    i = 0  # the monopole, which every basis lists first
    if not connected:
        return safe_correlation(
            sums.cross, sums.self_1[..., i : i + 1], sums.self_2[..., i : i + 1]
        )
    if sums.shell_3 is not None and sums.shell_4 is None:
        raise ValueError(
            "With the fourth leg free (the three-shell form), map 2 has no connected self sum to "
            "normalize by: use `connected=False`, or the diagonal form for connected values."
        )
    cross, self_1, self_2 = _connected_parts(sums)
    value = safe_correlation(cross, self_1[..., i : i + 1], self_2[..., i : i + 1])
    if minimum_connected_fraction <= 0:
        return value
    share_1 = safe_divide(self_1[..., i], sums.self_1[..., i])
    share_2 = safe_divide(self_2[..., i], sums.self_2[..., i])
    defined = (share_1 >= minimum_connected_fraction) & (share_2 >= minimum_connected_fraction)
    return jnp.where(defined[..., None], value, jnp.nan)


def _odd_cross(sums: BinnedTrispectrumSums) -> Float[Array, "..."]:
    if sums.odd_cross is None:
        raise ValueError(
            "These sums hold no parity-odd part: compute them with "
            "`BinnedTrispectrum(..., parity='both')`."
        )
    return sums.odd_cross


def multipole_trispectrum(sums: MultipoleTrispectrumSums, connected: bool) -> Float[Array, "..."]:
    """The trispectrum in multipoles: each multipole's sum over quadrilaterals, divided by
    their number, in physical units (`dx^(3d) / N`), as the binned trispectrum."""
    if sums.n_quadrilaterals is None or sums.real_shape is None or sums.grid_spacing is None:
        raise ValueError("These sums do not record their counts: compute them with an estimator.")
    total = sums.cross - sums.disconnected_cross if connected else sums.cross
    n_points, n_dims = float(math.prod(sums.real_shape)), len(sums.real_shape)
    per_quadrilateral = safe_divide(total * n_points**2, sums.n_quadrilaterals[..., None])
    return per_quadrilateral * sums.grid_spacing ** (3 * n_dims) / n_points


def binned_trispectrum(
    sums: BinnedTrispectrumSums, connected: bool, parity: str = "even"
) -> Float[Array, "..."]:
    """The binned trispectrum: the sum over quadrilaterals divided by their number, in
    physical units (`dx^(3d) / N`); with `parity="odd"`, its parity-odd part."""
    if sums.real_shape is None or sums.grid_spacing is None:
        raise ValueError("These sums do not record their grid: compute them with an estimator.")
    total = sums.cross - sums.disconnected_cross if connected else sums.cross
    if parity == "odd":
        total = _odd_cross(sums)  # no disconnected part
    elif parity != "even":
        raise ValueError("`parity` is 'even' or 'odd'.")
    n_points, n_dims = float(math.prod(sums.real_shape)), len(sums.real_shape)
    # sums carry 1 / N per pair map, so the sum over quadrilaterals is N^2 times `cross`
    per_quadrilateral = safe_divide(total * n_points**2, sums.n_quadrilaterals)
    return per_quadrilateral * sums.grid_spacing ** (3 * n_dims) / n_points
