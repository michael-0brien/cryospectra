"""
The isotropic basis for functions of three directions, up to order 2: in 3D, the basis
of Cahn & Slepian [1]; in 2D, the real form of the D = 2 case of Philcox & Slepian [2].

A function of three unit vectors a, b, c that does not change when all three rotate
together can be expanded in basis functions P_{l1 l2 l3}(a, b, c), one for every
triple of orders satisfying the triangle condition |l1 - l2| <= l3 <= l1 + l2. Each is
a sum of products of harmonics of order l1 in a, l2 in b and l3 in c. Under inversion
(a, b, c) -> (-a, -b, -c), P picks up (-1)^(l1 + l2 + l3): multipoles with an odd sum
are parity-odd and change sign for a mirror image.

Here each function is defined by a short Cartesian formula, then expressed in the real
spherical harmonics of `_harmonics` by an exact least-squares fit, which gives the
coupling coefficients the FFT estimator needs. Normalization: the mean of P^2 over all
directions is 1.

In 2D, directions are angles and the harmonics are e^{i m theta}. Rotating all three
angles by alpha multiplies e^{i(m1 theta1 + m2 theta2 + m3 theta3)} by
e^{i(m1 + m2 + m3) alpha}, so the invariant functions are those with m1 + m2 + m3 = 0:
states of zero combined angular momentum, as in [2]. We use their real form,
sqrt(2) cos and sqrt(2) sin of m1 theta1 + m2 theta2 + m3 theta3, for three reasons.
Maps are real, so the coefficients of (m1, m2, m3) and (-m1, -m2, -m3) are complex
conjugates and each pair becomes one cosine and one sine multipole, with no redundancy.
A mirror (theta -> -theta) leaves cosines unchanged and flips sines, so each multipole has
a definite parity, as in 3D. And all arithmetic stays real.

References:

[1] R. N. Cahn and Z. Slepian, "Isotropic N-point basis functions and their
    properties," J. Phys. A 56, 325204 (2023), arXiv:2010.14418.
[2] O. H. E. Philcox and Z. Slepian, "Efficient computation of N-point correlation
    functions in D dimensions," PNAS 119, e2111366119 (2022), arXiv:2106.10278.
"""

import itertools
from functools import cache

import jax
import numpy as np

from ._basis.spherical_harmonics import MAX_ORDER, real_spherical_harmonics


def _traceless(v):
    """`v v^T - I / 3` for an array of unit vectors."""
    return v[..., :, None] * v[..., None, :] - np.eye(3) / 3


def _cartesian_basis_function(multipole, a, b, c):
    """Unnormalized P_{l1 l2 l3}(a, b, c) for orders up to 2."""
    dot = lambda u, v: np.sum(u * v, axis=-1)
    A, B, C = _traceless(a), _traceless(b), _traceless(c)
    formulas = {
        (0, 0, 0): lambda: np.ones(a.shape[:-1]),
        (1, 1, 0): lambda: dot(a, b),
        (1, 0, 1): lambda: dot(a, c),
        (0, 1, 1): lambda: dot(b, c),
        (2, 2, 0): lambda: np.einsum("...ij,...ij->...", A, B),
        (2, 0, 2): lambda: np.einsum("...ij,...ij->...", A, C),
        (0, 2, 2): lambda: np.einsum("...ij,...ij->...", B, C),
        (1, 1, 1): lambda: dot(a, np.cross(b, c)),
        (1, 1, 2): lambda: np.einsum("...i,...ij,...j->...", a, C, b),
        (1, 2, 1): lambda: np.einsum("...i,...ij,...j->...", a, B, c),
        (2, 1, 1): lambda: np.einsum("...i,...ij,...j->...", b, A, c),
        (1, 2, 2): lambda: _levi_civita_contract(a, B, C),
        (2, 1, 2): lambda: _levi_civita_contract(b, C, A),
        (2, 2, 1): lambda: _levi_civita_contract(c, A, B),
        (2, 2, 2): lambda: np.einsum("...ij,...jk,...ki->...", A, B, C),
    }
    return formulas[multipole]()


def _levi_civita_contract(v, M, N):
    """`epsilon_ijk v_i (M N)_jk`: a vector against the antisymmetric part of a
    product of two symmetric tensors. Parity-odd."""
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    return np.einsum("ijk,...i,...jl,...lk->...", eps, v, M, N)


@cache
def multipoles(max_order: int = MAX_ORDER) -> tuple[tuple[int, int, int], ...]:
    """Every (l1, l2, l3) with each order at most `max_order` satisfying the triangle
    condition, sorted by total order and then lexically."""
    out = [
        (l1, l2, l3)
        for l1, l2, l3 in itertools.product(range(max_order + 1), repeat=3)
        if abs(l1 - l2) <= l3 <= l1 + l2
    ]
    return tuple(sorted(out, key=lambda lc: (sum(lc), lc)))


def is_parity_odd(multipole) -> bool:
    """Whether the multipole changes sign under a mirror image: an odd l1 + l2 + l3 in 3D,
    a sine multipole in 2D."""
    if len(multipole) == 4:
        return multipole[3] == "sin"
    return sum(multipole) % 2 == 1


def _random_directions(n, rng):
    v = rng.standard_normal((n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@cache
def coupling(multipole: tuple[int, int, int]) -> np.ndarray:
    """Coefficients G[m1, m2, m3] with
    P_{l1 l2 l3}(a, b, c) = sum G[m1, m2, m3] Y_{l1 m1}(a) Y_{l2 m2}(b) Y_{l3 m3}(c),
    normalized so that the mean of P^2 over all directions is 1."""
    # Evaluate eagerly even if first called while JAX is tracing a function.
    with jax.ensure_compile_time_eval():
        return _fit_coupling(multipole)


def _fit_coupling(multipole):
    l1, l2, l3 = multipole
    rng = np.random.default_rng(0)
    n = 4 * (2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) + 50
    a, b, c = (_random_directions(n, rng) for _ in range(3))
    ya, yb, yc = (
        np.asarray(real_spherical_harmonics(l, v))
        for l, v in zip(multipole, (a, b, c), strict=True)
    )
    design = np.einsum("in,jn,kn->nijk", ya, yb, yc).reshape(n, -1)
    target = _cartesian_basis_function(multipole, a, b, c)
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    G = solution.reshape(ya.shape[0], yb.shape[0], yc.shape[0])
    # With orthonormal harmonics, the integral of P^2 over all directions is sum G^2,
    # so its mean over the three spheres is sum G^2 / (4 pi)^3.
    return G * np.sqrt((4 * np.pi) ** 3 / np.sum(G**2))


def _evaluate_basis_function(multipole, a, b, c) -> np.ndarray:
    """P_{l1 l2 l3}(a, b, c) for arrays of unit vectors, from the coupling
    coefficients (so this is exactly what the estimator uses)."""
    G = coupling(tuple(multipole))
    ya, yb, yc = (
        np.asarray(real_spherical_harmonics(l, np.asarray(v)))
        for l, v in zip(multipole, (a, b, c), strict=True)
    )
    return np.einsum("ijk,i...,j...,k...->...", G, ya, yb, yc)


# --- Two dimensions ----------------------------------------------------------------------
#
# cos and sin of m1 theta_1 + m2 theta_2 + m3 theta_3 with m1 + m2 + m3 = 0 (see the module
# docstring). (m) and (-m) give the same functions up to sign, so each triple is kept once,
# with its first nonzero order positive.


@cache
def multipoles_2d(max_order: int = MAX_ORDER) -> tuple[tuple[int, int, int, str], ...]:
    """Multipoles (m1, m2, m3, kind) with m1 + m2 + m3 = 0, each |m| at most `max_order`,
    and kind 'cos' or 'sin' ((0, 0, 0) has only 'cos').

    Each pair (m1, m2, m3) and (-m1, -m2, -m3) is listed once, with its first nonzero m
    positive: for real maps the two carry the same information (see the module
    docstring)."""
    out: list[tuple[int, int, int, str]] = []
    for m1, m2, m3 in itertools.product(range(-max_order, max_order + 1), repeat=3):
        if m1 + m2 + m3 != 0:
            continue
        first = next((x for x in (m1, m2, m3) if x != 0), 0)
        if first < 0:
            continue
        out.append((m1, m2, m3, "cos"))
        if first > 0:
            out.append((m1, m2, m3, "sin"))
    return tuple(sorted(out, key=lambda c: (sum(abs(x) for x in c[:3]), c[:3], c[3])))


def _evaluate_basis_function_2d(multipole, a, b, c) -> np.ndarray:
    """P(a, b, c) for a 2D multipole (m1, m2, m3, kind), for arrays of unit vectors
    with components ordered (x, y)."""
    m1, m2, m3, kind = multipole
    angle = lambda v: np.arctan2(np.asarray(v)[..., 1], np.asarray(v)[..., 0])
    phase = m1 * angle(a) + m2 * angle(b) + m3 * angle(c)
    scale = 1.0 if (m1, m2, m3) == (0, 0, 0) else np.sqrt(2.0)
    return scale * (np.cos(phase) if kind == "cos" else np.sin(phase))
