"""Results over pairs of inputs: joining blocks of them, and arranging values as a table."""

import dataclasses
from typing import TypeVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from .._engines.bispectrum import BinnedBispectrumSums
from .._engines.multipoles import MultipoleTrispectrumSums
from .._engines.power_multipoles import MultipolePowerspectrumSums
from .._engines.powerspectrum import BinnedPowerspectrumSums
from .._engines.trispectrum import BinnedTrispectrumSums


# Fields with a leading axis over pairs of inputs; every other field describes the
# configuration and must be identical across the results joined.
_PAIR_FIELDS = {
    BinnedPowerspectrumSums: ("cross", "self_1", "self_2", "pair_1", "pair_2"),
    BinnedBispectrumSums: ("cross", "self_1", "self_2", "pair_1", "pair_2"),
    MultipolePowerspectrumSums: ("cross", "self_1", "self_2", "pair_1", "pair_2"),
    MultipoleTrispectrumSums: (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
        "pair_1",
        "pair_2",
    ),
    BinnedTrispectrumSums: (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
        "n_quadrilaterals",
        "n_disconnected",
        "odd_cross",
        "pair_1",
        "pair_2",
    ),
}

SumsT = TypeVar(
    "SumsT",
    BinnedPowerspectrumSums,
    MultipolePowerspectrumSums,
    BinnedBispectrumSums,
    BinnedTrispectrumSums,
    MultipoleTrispectrumSums,
)


def concatenate_sums(results: list[SumsT]) -> SumsT:
    """Join results over pairs of inputs, such as blocks computed separately, into one result
    along the pair axis.

    Every result must be of the same type, computed with `pairs` (so that it records the
    inputs' identifiers, given with `ids`), and with the same configuration: grid,
    shells, and |K| bins or multipoles.

    **Arguments:**

    - `results`: the results to join, in the order their pairs should appear.

    **Returns:** one result of the same type, its pair axis the results' pair axes joined.
    """
    if not results:
        raise ValueError("Nothing to concatenate.")
    kind = type(results[0])
    if kind not in _PAIR_FIELDS:
        raise TypeError(f"`concatenate_sums` does not support {kind.__name__}.")
    if any(type(r) is not kind for r in results):
        raise TypeError("All results must be of the same type.")
    if any(r.pair_1 is None for r in results):
        raise ValueError("Every result must be computed with `pairs` (and `ids`).")
    pair_fields = _PAIR_FIELDS[kind]
    names = [field.name for field in dataclasses.fields(kind)]
    # First check that the configurations agree, then join along the pair axis.
    for name in (n for n in names if n not in pair_fields):
        parts = [getattr(r, name) for r in results]
        if not all(_same(parts[0], other) for other in parts[1:]):
            raise ValueError(
                f"The results differ in `{name}`: they were computed with different configurations."
            )
    present = [n for n in pair_fields if getattr(results[0], n) is not None]
    if any((getattr(r, n) is None) for r in results for n in present) or any(
        getattr(r, n) is not None for r in results for n in pair_fields if n not in present
    ):
        raise ValueError("The results differ in which sums they hold (e.g. `odd_cross`).")
    joined = [
        jnp.concatenate([jnp.asarray(getattr(r, name)) for r in results], axis=0)
        for name in present
    ]
    # The configuration is shared, so the first result supplies it.
    return eqx.tree_at(lambda r: [getattr(r, name) for name in present], results[0], joined)


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if hasattr(a, "shape") or hasattr(b, "shape"):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and bool(np.array_equal(a, b))
    return a == b


def pair_matrix(
    values: Float[Array, " n_pairs"],
    sums: BinnedPowerspectrumSums | BinnedBispectrumSums | BinnedTrispectrumSums,
    *,
    diagonal: float = float("nan"),
) -> Float[Array, "n n"]:
    """Values for pairs of inputs, such as pooled correlations, as a square table.

    **Arguments:**

    - `values`: one value per pair of `sums`, in their order (from `pool_correlation`, say).
    - `sums`: the results the values come from, computed with `pairs`: their `pair_1` and
      `pair_2` give each value's row and column.
    - `diagonal`: the value for each input with itself, such as 1 for correlations.

    **Returns:** an `(n, n)` array, `n` one more than the largest input identifier. A pair given in
    one order fills both cells; a pair given in both orders keeps each value (for statistics
    that are not symmetric, such as cross-bispectra). Pairs not computed are `nan`.
    """
    if sums.pair_1 is None or sums.pair_2 is None:
        raise ValueError("The sums must be computed over pairs of inputs, with `pairs`.")
    pair_1, pair_2 = np.asarray(sums.pair_1), np.asarray(sums.pair_2)
    v = np.asarray(values, dtype=float)
    if v.shape != pair_1.shape:
        raise ValueError(f"Expected one value per pair, {pair_1.shape}; got {v.shape}.")
    n = int(max(pair_1.max(), pair_2.max())) + 1
    table = np.full((n, n), np.nan)
    np.fill_diagonal(table, diagonal)
    given = np.zeros((n, n), bool)
    table[pair_1, pair_2] = v
    given[pair_1, pair_2] = True
    mirror = ~given.T & given  # given as (i, j) only: (j, i) takes the same value
    table.T[mirror] = table[mirror]
    return jnp.asarray(table)
