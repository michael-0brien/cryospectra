"""Rotating multipole sums: the sums of rotated maps, from the sums of the maps."""

import dataclasses

import jax.numpy as jnp

from ._basis.rotations import as_rotation
from ._engines.bispectrum import MultipoleBispectrumSums
from ._engines.multipoles import MultipoleTrispectrumSums
from ._engines.power_multipoles import MultipolePowerspectrumSums
from ._precision import EXACT


_LINEAR_FIELDS = {
    MultipoleTrispectrumSums: (
        "cross",
        "self_1",
        "self_2",
        "disconnected_cross",
        "disconnected_1",
        "disconnected_2",
    ),
    MultipoleBispectrumSums: ("cross",),
    MultipolePowerspectrumSums: ("cross", "self_1", "self_2"),
}


def rotate_multipoles(sums, rotation):
    """The multipole sums of the inputs rotated by `rotation`, computed from their sums.

    `rotate_multipoles(sums, R)` equals the sums an estimator returns for the inputs rotated by
    `R`, without recomputing them. Rotating moves a feature at position $x$ to $R x$ (an
    active rotation, as cryoJAX's `SO3.apply`). Multipoles of rotation degree $L = 0$ are
    unchanged; each block of degree $L > 0$ is multiplied by that degree's rotation matrix.

    **Arguments:**

    - `sums`: multipole sums, from `MultipolePowerspectrum`, `MultipoleBispectrum` or
      `MultipoleTrispectrum`.
    - `rotation`: one rotation. In 3D, an object with `as_matrix()` (such as cryoJAX's
      `SO3`), a unit quaternion of shape `(4,)` with the scalar first, or a rotation matrix of
      shape `(3, 3)`; in 2D, an angle in radians, counterclockwise in (x, y). For many
      rotations, use `jax.vmap`.

    **Returns:** sums of the same type, basis and shells.
    """
    fields = _LINEAR_FIELDS.get(type(sums))
    if fields is None:
        raise TypeError(f"`rotate_multipoles` takes multipole sums, got {type(sums).__name__}.")
    n_dims = len(sums.real_shape)
    n_legs = {MultipoleTrispectrumSums: 3, MultipoleBispectrumSums: 2}.get(type(sums), 1)
    matrix = as_rotation(rotation, n_dims)
    if matrix.ndim != (2 if n_dims == 3 else 0):
        raise ValueError("`rotate_multipoles` takes one rotation; for many, use `jax.vmap`.")
    blocks = sums.basis._blocks(n_dims, n_legs)
    rotations = sums.basis._rotation(n_dims, n_legs, matrix)

    def apply(values):
        values = jnp.asarray(values)
        for (start, size, _), block in zip(blocks, rotations, strict=True):
            part = values[..., start : start + size]
            # One block at a time, so entries outside it (such as `nan` self sums) never mix in.
            values = values.at[..., start : start + size].set(
                jnp.matmul(part, block.T.astype(part.dtype), precision=EXACT)
            )
        return values

    return dataclasses.replace(sums, **{name: apply(getattr(sums, name)) for name in fields})
