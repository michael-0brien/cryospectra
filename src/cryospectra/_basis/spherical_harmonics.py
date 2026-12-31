"""
Real spherical harmonics, written as Cartesian polynomials so they compile with JAX.

They are orthonormal on the sphere, `integral Y_lm Y_l'm' = delta`, and satisfy the
addition theorem `sum_m Y_lm(a) Y_lm(b) = (2l + 1) / (4 pi) P_l(a . b)`. Components
are ordered m = -l, ..., l, and directions as (x, y, z).
"""

import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float


MAX_ORDER = 2  # the 3D trispectrum's limit: its isotropic couplings are tabulated to 2


def real_spherical_harmonics(
    order: int, directions: Float[Array, "... 3"] | Float[np.ndarray, "... 3"]
) -> Float[Array, "2l+1 ..."]:
    """The `2 * order + 1` real spherical harmonics of one order at unit `directions`.
    The zero vector, which has no direction, maps to zero. Orders up to 2 use explicit formulas;
    higher orders use the general polynomials of `rotations.real_harmonics`."""
    x, y, z = directions[..., 0], directions[..., 1], directions[..., 2]
    nonzero = (x * x + y * y + z * z) > 0
    if order == 0:
        values = [jnp.full(x.shape, 0.5 / math.sqrt(math.pi))]
    elif order == 1:
        c = math.sqrt(3 / (4 * math.pi))
        values = [c * y, c * z, c * x]
    elif order == 2:
        c = 0.5 * math.sqrt(15 / math.pi)
        values = [
            c * x * y,
            c * y * z,
            0.25 * math.sqrt(5 / math.pi) * (3 * z * z - 1),
            c * x * z,
            0.5 * c * (x * x - y * y),
        ]
    else:  # the general polynomials, in the same conventions
        from .rotations import real_harmonics

        return jnp.where(nonzero[None], real_harmonics(order, jnp.asarray(directions)), 0.0)
    return jnp.where(nonzero[None], jnp.stack(values), 0.0)
