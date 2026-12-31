"""The abstract four-point sums, and helpers shared by every kind of sums."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float


class AbstractTrispectrumSums(eqx.Module, strict=True):
    """Four-point sums of two inputs: their cross and self sums and disconnected parts.

    With `S_ij` the sum over quadrilaterals of `F_i(p1) F_i(p2) F_j*(p3) F_j*(p4)`, and
    `D_ij` its disconnected part (`p3 = p1` and `p4 = p2`):

    - `cross`, `self_1`, `self_2`: `Re S_12`, `S_11`, `S_22`.
    - `disconnected_cross`, `disconnected_1`, `disconnected_2`: `D_12`, `D_11`, `D_22`.

    All six share one shape. Subclasses say what their last axis indexes: |K| bins for
    `BinnedTrispectrumSums`, multipoles for `MultipoleTrispectrumSums`. Quantities that need
    only these six sums accept any subclass.
    """

    cross: eqx.AbstractVar[Float[Array, "*batch n"]]
    self_1: eqx.AbstractVar[Float[Array, "*batch n"]]
    self_2: eqx.AbstractVar[Float[Array, "*batch n"]]
    disconnected_cross: eqx.AbstractVar[Float[Array, "*batch n"]]
    disconnected_1: eqx.AbstractVar[Float[Array, "*batch n"]]
    disconnected_2: eqx.AbstractVar[Float[Array, "*batch n"]]


def check_sum_shapes(sums: AbstractTrispectrumSums) -> None:
    """Raise if the six sums of `sums` do not share one shape."""
    shapes = {
        "cross": sums.cross.shape,
        "self_1": sums.self_1.shape,
        "self_2": sums.self_2.shape,
        "disconnected_cross": sums.disconnected_cross.shape,
        "disconnected_1": sums.disconnected_1.shape,
        "disconnected_2": sums.disconnected_2.shape,
    }
    if len(set(shapes.values())) != 1:
        raise ValueError(f"The four-point sums must share one shape; got {shapes}.")


def safe_divide(numerator, denominator, valid=None):
    """`numerator / denominator` where `valid` and the denominator is nonzero, `nan` elsewhere,
    with gradients that stay finite. The denominator is replaced before dividing (the
    "double where"), so an entry that is masked out contributes no `0 * inf` to a gradient."""
    ok = denominator != 0 if valid is None else valid & (denominator != 0)
    return jnp.where(ok, numerator / jnp.where(ok, denominator, 1), jnp.nan)


def safe_correlation(cross, self_1, self_2, valid=None):
    """`cross / sqrt(self_1 self_2)` where the product is positive (and `valid`), `nan`
    elsewhere, with finite gradients (the square root, too, only sees positive values)."""
    product = self_1 * self_2
    ok = product > 0 if valid is None else valid & (product > 0)
    return jnp.where(ok, cross / jnp.sqrt(jnp.where(ok, product, 1)), jnp.nan)


def concrete_indices(values, what: str) -> np.ndarray:
    """`values` as a concrete integer array. Shells and pairs decide the structure of the
    computation (which transforms run, the shapes of the results), so they cannot be traced."""
    try:
        return np.asarray(values, dtype=int)
    except (
        jax.errors.TracerArrayConversionError,
        jax.errors.ConcretizationTypeError,
        jax.errors.TracerIntegerConversionError,
    ):
        raise TypeError(
            f"{what} decide the structure of the computation, so they must be concrete, not "
            "traced. Pass Python ints or tuples (static under `equinox.filter_jit`), or NumPy "
            "arrays from outside the transformed function: closed over, or with "
            "`jax.jit(..., static_argnames=...)` and hashable values such as tuples."
        ) from None
