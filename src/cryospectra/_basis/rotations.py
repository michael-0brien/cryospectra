"""Rotations: real spherical harmonics of any degree, their rotation (real Wigner D) matrices,
the coupling of two degrees to a total in the real basis, and conversion of rotation arguments.

Conventions follow cryoJAX's `SO3`: unit quaternions are scalar first (w, x, y, z), a rotation
acts actively (a vector v goes to R v, `SO3.apply`), and its matrix is `SO3.as_matrix()`. In 2D a
rotation is an angle in radians, counterclockwise in (x, y), with x along the last array axis.

Real spherical harmonics are orthonormal on the sphere, without the Condon-Shortley phase, ordered
m = -l, ..., l (sines for m < 0, cosines for m > 0), as in
`spherical_harmonics.real_spherical_harmonics`. The real Wigner D-matrix of degree l is defined
by Y_l(R v) = D^l(R) Y_l(v); in the real basis it is orthogonal [1, 2]. Coupling coefficients in
the real basis are the isometries Q with (D^l1 (x) D^l2)(R) Q = Q D^L(R), the real counterpart
of Clebsch-Gordan coefficients [3].

References:
[1] J. Ivanic and K. Ruedenberg, "Rotation matrices for real spherical harmonics. Direct
    determination by recursion," J. Phys. Chem. 100, 6342 (1996).
[2] M. A. Blanco, M. Florez and M. Bermejo, "Evaluation of the rotation matrices in the basis of
    real spherical harmonics," J. Mol. Struct. THEOCHEM 419, 19 (1997).
[3] D. A. Varshalovich, A. N. Moskalev and V. K. Khersonskii, *Quantum Theory of Angular
    Momentum* (World Scientific, 1988).
"""

import functools
import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from .._precision import EXACT


# --- Real spherical harmonics of any degree -------------------------------------------------


@functools.cache
def _legendre_derivative(l: int, m: int) -> np.ndarray:
    """Coefficients, highest power first, of the m-th derivative of the Legendre polynomial P_l."""
    lowest_first = np.polynomial.legendre.leg2poly(np.eye(l + 1)[l])
    return np.polyder(lowest_first[::-1], m)


def real_harmonics(l: int, v, xp=jnp) -> Array:
    """The 2l + 1 real spherical harmonics of degree l at unit vectors v (..., 3): shape
    (2l + 1, ...). Polynomials in x, y, z, so well defined everywhere on the sphere. `xp` is
    `jax.numpy` (the default) or `numpy`, for constants computed in double precision."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    values: list = [None] * (2 * l + 1)
    planar = 1.0 + 0.0j
    xy = x + 1j * y
    for m in range(l + 1):
        norm = math.sqrt(
            (2 * l + 1) / (4 * math.pi) * math.factorial(l - m) / math.factorial(l + m)
        )
        legendre = xp.polyval(xp.asarray(_legendre_derivative(l, m)), z)
        if m == 0:
            values[l] = norm * legendre
        else:
            planar = planar * xy
            values[l + m] = math.sqrt(2.0) * norm * legendre * xp.real(planar)
            values[l - m] = math.sqrt(2.0) * norm * legendre * xp.imag(planar)
    return xp.stack([xp.broadcast_to(value, x.shape) for value in values])


# --- Rotation matrices of real harmonics ----------------------------------------------------


@functools.cache
def _samples(l: int) -> tuple[np.ndarray, np.ndarray]:
    """Fixed sample directions, and the pseudo-inverse of the degree-l harmonics there."""
    n = 4 * (2 * l + 1)
    k = np.arange(n) + 0.5  # a Fibonacci lattice: well spread, deterministic
    z = 1 - 2 * k / n
    phi = np.pi * (1 + 5**0.5) * k
    points = np.stack([np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z], -1)
    harmonics = real_harmonics(l, points, xp=np)  # NumPy, double precision: never traced
    return points, np.linalg.pinv(harmonics)


def wigner_d(l: int, matrix) -> Array:
    """The real Wigner D-matrix of degree l, defined by Y_l(R v) = D^l(R) Y_l(v); batched over
    leading axes of the rotation matrix: shape (..., 2l + 1, 2l + 1)."""
    points, inverse = _samples(l)
    rotated = jnp.einsum(
        "...ij,kj->...ki", matrix, jnp.asarray(points, matrix.dtype), precision=EXACT
    )
    values = jnp.moveaxis(real_harmonics(l, rotated), 0, -2)  # (..., 2l + 1, samples)
    return jnp.matmul(values, jnp.asarray(inverse, values.dtype), precision=EXACT)


def _wigner_d_numpy(l: int, matrix: np.ndarray) -> np.ndarray:
    """The same matrix in NumPy, in double precision whatever JAX's precision, and never traced:
    the cached couplings are constants, possibly first needed inside a user's `jit`."""
    points, inverse = _samples(l)
    rotated = points @ np.asarray(matrix, np.float64).T
    return np.asarray(real_harmonics(l, rotated, xp=np)) @ inverse


# --- Coupling in the real basis -------------------------------------------------------------


def _test_rotations(n: int = 4) -> list[np.ndarray]:
    """Fixed random rotations, at which `coupling` imposes its defining equation."""
    rng = np.random.default_rng(20261229)
    return [np.asarray(quaternion_to_matrix(q)) for q in rng.standard_normal((n, 4))]


@functools.cache
def coupling(l1: int, l2: int, L: int) -> np.ndarray:
    """The real coupling of degrees l1 and l2 to a total L: an isometry Q, shape
    ((2 l1 + 1)(2 l2 + 1), 2L + 1), with (D^l1 (x) D^l2)(R) Q = Q D^L(R) for every rotation.
    Unique up to sign, fixed so that its largest entry is positive."""
    if not abs(l1 - l2) <= L <= l1 + l2:
        raise ValueError(f"Degrees {l1} and {l2} cannot couple to {L}.")
    d12, dL = (2 * l1 + 1) * (2 * l2 + 1), 2 * L + 1
    blocks = []
    for R in _test_rotations():
        T = np.kron(_wigner_d_numpy(l1, R), _wigner_d_numpy(l2, R))
        D = _wigner_d_numpy(L, R)
        blocks.append(np.kron(np.eye(dL), T) - np.kron(D.T, np.eye(d12)))
    _, singular, vt = np.linalg.svd(np.concatenate(blocks))
    n_null = int(np.sum(singular < 1e-8 * max(1.0, singular[0])))  # all zero for (0, 0) -> 0
    if n_null != 1:  # degrees that can couple do so exactly once
        raise RuntimeError(f"Coupling ({l1}, {l2}) -> {L}: {n_null} solutions, expected 1.")
    Q = vt[-1].reshape(dL, d12).T  # vec in column-major order
    Q = Q / np.sqrt(np.mean(np.sum(Q * Q, axis=0)))  # an isometry: Q^T Q = I
    return Q if Q.flat[np.argmax(np.abs(Q))] > 0 else -Q


# --- Rotation arguments ---------------------------------------------------------------------


def quaternion_to_matrix(q):
    """The rotation matrix of unit quaternions (..., 4), scalar first (w, x, y, z), as cryoJAX's
    `SO3.as_matrix()`; normalized first."""
    xp = jnp if not isinstance(q, np.ndarray) else np
    q = q / xp.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    return xp.stack([xp.stack(row, axis=-1) for row in rows], axis=-2)


def as_rotation(rotation, n_dims: int) -> Float[Array, "..."]:
    """A rotation argument as a matrix (..., 3, 3) in 3D, or an angle (...) in 2D.

    3D accepts any object with `as_matrix()` (such as cryoJAX's `SO3`), quaternions (..., 4)
    scalar first, or matrices (..., 3, 3). 2D accepts angles in radians."""
    if n_dims == 2:
        if (
            hasattr(rotation, "as_matrix")
            or np.ndim(rotation)
            and np.shape(rotation)[-1:] in ((4,), (3,))
        ):
            raise ValueError("2D multipoles rotate by an angle in radians.")
        return jnp.asarray(rotation)
    if hasattr(rotation, "as_matrix"):
        rotation = rotation.as_matrix()
    rotation = jnp.asarray(rotation)
    if rotation.shape[-1:] == (4,):
        return jnp.asarray(quaternion_to_matrix(rotation))
    if rotation.shape[-2:] == (3, 3):
        return rotation
    raise ValueError(
        "3D multipoles rotate by an object with `as_matrix()` (such as cryoJAX's SO3), a "
        "quaternion (..., 4) scalar first, or a rotation matrix (..., 3, 3); "
        f"got shape {rotation.shape}."
    )
