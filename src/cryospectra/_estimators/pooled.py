"""Pooled correlations: one weighted correlation per pair of inputs, from binned sums."""

from collections.abc import Callable

import jax.numpy as jnp
from jaxtyping import Array, Float

from .._engines.powerspectrum import BinnedPowerspectrumSums
from .._engines.trispectrum import BinnedTrispectrumSums
from .._statistics import connected_fraction
from .pairs import pair_matrix
from .statistics import _require_diagonal


Weight = Callable[[Float[Array, " n"]], Float[Array, " n"]]


def pool_correlation(
    sums: BinnedPowerspectrumSums | BinnedTrispectrumSums,
    weight: Weight | None = None,
    *,
    connected: bool = False,
    minimum_connected_fraction: float | None = None,
) -> Float[Array, "*pairs"]:
    """Pool binned FSC or TSC sums into one weighted correlation per pair of inputs.

    The weighted cross and self sums are each added over every bin (and, for the TSC, every
    pair of shells) before the ratio is taken: `rho_w = sum w x / sqrt(sum w y_1 sum w y_2)`,
    with `x` the cross sums, `y_1` and `y_2` the self sums and `w` the weights. With
    non-negative weights, `rho_w` is a cosine similarity between the inputs' weighted
    statistics (for the connected TSC, approximately: it can slightly exceed 1 for nearly
    identical inputs). As a table over inputs:

        rho = cryospectra.pool_correlation(sums, lambda k: k <= 0.05)
        correlations = cryospectra.pair_matrix(rho, sums, diagonal=1.0)

    Multipole sums cannot be pooled this way: their weights take both signs.

    **Arguments:**

    - `sums`: binned sums, from `BinnedPowerspectrum` or `BinnedTrispectrum` (on the diagonal).
    - `weight`: a function from the scale of each bin (shell centres for the FSC, |K| bin
      centres for the TSC, in inverse units of `grid_spacing`) to non-negative weights. `None`
      weights every bin equally. For example, with `grid_spacing` in angstroms,
      `lambda k: k <= 0.05` compares structure at 20 angstroms and coarser.
    - `connected`: TSC only: pool the connected sums, each minus its disconnected part (see
      `correlate_shells`). By default the sums themselves are pooled, as `correlate_shells`
      reads them by default.
    - `minimum_connected_fraction`: connected TSC only (default 0.2): pairs of shells where
      either input's connected part, over all |K|, is less than this fraction of its own sum
      are left out.

    **Returns:** one value per pair of inputs (a scalar for a single pair), `nan` where nothing
    qualifies.
    """
    if isinstance(sums, BinnedPowerspectrumSums) and connected:
        raise ValueError("The FSC has no disconnected part: `connected` applies to the TSC.")
    if minimum_connected_fraction is not None and not (
        isinstance(sums, BinnedTrispectrumSums) and connected
    ):
        raise ValueError("`minimum_connected_fraction` applies to the connected TSC only.")
    if isinstance(sums, BinnedPowerspectrumSums):
        w = _weights(weight, sums.shell_centres)
        reachable = sums.n_modes > 0
        x, y_1, y_2 = (
            jnp.sum(jnp.where(reachable, w * v, 0.0), axis=-1)
            for v in (sums.cross, sums.self_1, sums.self_2)
        )
        return _ratio(x, y_1, y_2)
    if isinstance(sums, BinnedTrispectrumSums):
        _require_diagonal(sums)
        threshold = 0.2 if minimum_connected_fraction is None else minimum_connected_fraction
        return _pooled_tsc(sums, weight, connected, threshold)
    raise TypeError(
        "Pooled correlations need binned sums of a shell correlation (from BinnedPowerspectrum or "
        "BinnedTrispectrum); "
        f"got {type(sums).__name__}. Multipole sums cannot be pooled: their weights take both "
        "signs."
    )


def _pooled_tsc(sums: BinnedTrispectrumSums, weight, connected: bool, minimum_connected_fraction):
    if sums.wavevector_axis is None or sums.wavevector_bins is None:
        raise ValueError("The |K| bins have already been summed; weights need them.")
    assert sums.n_quadrilaterals is not None  # always set with |K| bins
    bins = sums.wavevector_bins
    w = _weights(weight, bins - 0.5 * (bins[1] - bins[0]))  # bin centres, from upper edges
    reachable = sums.n_quadrilaterals > 0

    def weighted(values):
        return jnp.sum(jnp.where(reachable, w * values, 0.0), axis=-1)

    if connected:
        x = weighted(sums.cross - sums.disconnected_cross)
        y_1 = weighted(sums.self_1 - sums.disconnected_1)
        y_2 = weighted(sums.self_2 - sums.disconnected_2)
        fraction = connected_fraction(sums.sum_wavevector_bins())
        usable = jnp.all(fraction >= minimum_connected_fraction, axis=-1) & (y_1 > 0) & (y_2 > 0)
    else:
        x, y_1, y_2 = weighted(sums.cross), weighted(sums.self_1), weighted(sums.self_2)
        usable = (y_1 > 0) & (y_2 > 0)
    shell_axes = sums.shell_pair_axes

    def over_shells(v):
        return jnp.sum(jnp.where(usable, v, 0.0), axis=shell_axes)

    value = over_shells(x) / jnp.sqrt(over_shells(y_1) * over_shells(y_2))
    return jnp.where(jnp.any(usable, axis=shell_axes), value, jnp.nan)


def _weights(weight, centres):
    return jnp.ones(jnp.shape(centres)) if weight is None else weight(centres)


def _ratio(x, y_1, y_2):
    positive = (y_1 > 0) & (y_2 > 0)
    return jnp.where(positive, x / jnp.sqrt(jnp.where(positive, y_1 * y_2, 1.0)), jnp.nan)


def pairwise_correlation(
    sums: BinnedPowerspectrumSums | BinnedTrispectrumSums,
    weight: Weight | None = None,
    *,
    connected: bool = False,
    minimum_connected_fraction: float | None = None,
) -> Float[Array, "n n"]:
    """Pool FSC or TSC sums into a table of correlations between inputs: one row and column
    per input, 1 on the diagonal (an input against itself).

    The sums must come from comparing pairs of a set of inputs, as `BinnedFSC` and `BinnedTSC`
    do for a stack of maps. Each entry is `pool_correlation` of that pair.

        fsc = cryospectra.pairwise_correlation(cryospectra.BinnedFSC(grid)(maps))
        coarse = cryospectra.pairwise_correlation(tsc_sums, lambda k: k <= 0.05, connected=True)

    **Arguments:**

    - `sums`: FSC or TSC sums over pairs of inputs.
    - `weight`, `connected`, `minimum_connected_fraction`: as for `pool_correlation`.

    **Returns:** an `(n, n)` array, symmetric, `nan` where a pair has nothing to pool.
    """
    values = pool_correlation(
        sums, weight, connected=connected, minimum_connected_fraction=minimum_connected_fraction
    )
    return pair_matrix(values, sums, diagonal=1.0)
