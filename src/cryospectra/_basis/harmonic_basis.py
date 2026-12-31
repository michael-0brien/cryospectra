"""The multipole basis: the functions of the legs' directions that weight every configuration.

Every multipole statistic has the form

    sum over configurations of F(p1) ... F*(pn) w_j(p1_hat, ..., p_{n-1}_hat),

a product of Fourier coefficients weighted by basis functions w_j of the free legs'
directions (the last leg follows from closure). A `HarmonicBasis` *is* that vector of
functions: calling it evaluates every w_j at once, in the order of the results' last axis.

Degrees. Each leg's direction is expanded in harmonics of degree l (spherical harmonics in
3D, e^{i m theta} in 2D), up to `max_l`. The legs' harmonics combine into functions of a
total, or rotation, degree L, up to `max_L`: the functions of rotation degree 0 do not change
when every direction rotates together (the isotropic multipoles); those of degree L > 0 rotate
like spherical harmonics of degree L. For one free leg (the power spectrum) a leg's degree is
its rotation degree, so `max_l` and `max_L` must be equal.

Conventions. Real form throughout: in 3D the isotropic basis of Cahn & Slepian [1], in 2D
sqrt(2) cos and sqrt(2) sin [2], each function with mean square 1 over directions, so the
all-zero function is 1 and comes first. For a real map a function that is odd under inversion
(every direction reversed) gives a purely imaginary sum; its imaginary part is reported. In
3D that is the trispectrum multipoles with odd l1 + l2 + l3, which change sign under a mirror
image; every 2D isotropic function is even under inversion (a rotation by pi in 2D), and its
sine functions change sign under a mirror image instead.

References:
[1] R. N. Cahn and Z. Slepian, "Isotropic N-point basis functions and their properties,"
    J. Phys. A 56, 325204 (2023), arXiv:2010.14418.
[2] O. H. E. Philcox and Z. Slepian, "Efficient computation of N-point correlation functions
    in D dimensions," PNAS 119, e2111366119 (2022), arXiv:2106.10278.
"""

import functools
import itertools
import math
from collections.abc import Sequence

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from .._isotropic_basis import (
    coupling as _isotropic_coupling,
    multipoles as _trispectrum_3d,
    multipoles_2d,
)
from .._precision import EXACT
from .base import AbstractBasis
from .rotations import coupling, real_harmonics, wigner_d
from .spherical_harmonics import MAX_ORDER, real_spherical_harmonics


class HarmonicBasis(AbstractBasis, strict=True):
    """The basis functions of multipole statistics: every function of the legs' directions
    up to leg degree `max_l` and rotation degree `max_L`.

    Calling the basis evaluates every function at once: `basis(p)` for the power spectrum,
    `basis(p1, p2)` for the bispectrum and `basis(p1, p2, p3)` for the trispectrum, with unit
    vectors of 2 or 3 components and any leading batch shape. The result's last axis follows the
    estimators' results: summing the configurations' products of Fourier coefficients weighted
    by these functions reproduces each multipole (its imaginary part for functions odd under
    inversion).

    Functions come in blocks that rotate within themselves when every direction rotates
    together: the isotropic functions (rotation degree 0) first, unchanged by rotation, then the
    blocks of rotation degree L = 1, ..., `max_L`. In 3D a block is 2L + 1 functions, the legs'
    real spherical harmonics coupled to a total degree L, which rotate like real spherical
    harmonics of degree L; in 2D it is the cosine and sine of the total phase, with total angular
    frequency L, which rotate into each other. Every function has mean square 1 over directions.
    `cryospectra.rotate_multipoles` rotates multipole results block by block.

    **Arguments:**

    - `max_l`: the highest degree of each leg's harmonics (default 2). Any degree for the power
      spectrum, the bispectrum and the 2D trispectrum; at most 2 for the 3D trispectrum, whose
      memory and work grow as the cube of the components per leg.
    - `max_L`: the highest rotation degree (default 0: only the isotropic multipoles). For the
      power spectrum (one free leg) it must equal `max_l`; with n legs it is at most n `max_l`.
    - `l`: instead of `max_l`, exactly these leg degrees, such as `l=(0, 2)`.
    - `L`: instead of `max_L`, exactly these rotation degrees, such as `L=(0, 2)`.

    Give `max_l` or `l`, and `max_L` or `L`, not both of a pair. Both sets must include 0: the
    monopole is what every correlation is normalized by. Every rotation degree asked for must be
    reachable from the leg degrees. Memory and work scale with the number of leg components
    (2l + 1 per degree in 3D, 2 per order in 2D), so `l` is the knob that saves memory:
    `l=(0, 2)` uses 6 components per leg instead of 9, which lowers the 3D trispectrum's peak
    memory by about 40%. `L` chooses which multipoles are returned and costs almost nothing.
    """

    l: tuple[int, ...] = eqx.field(static=True)
    L: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        max_l: int | None = None,
        max_L: int | None = None,
        *,
        l: int | Sequence[int] | None = None,
        L: int | Sequence[int] | None = None,
    ):
        self.l = _degrees("l", max_l, l, default=2)
        self.L = _degrees("L", max_L, L, default=0)
        for name, values in (("l", self.l), ("L", self.L)):
            if 0 not in values:
                raise ValueError(
                    f"`{name}` must include 0: the monopole (every leg of degree 0, rotation "
                    "degree 0) is what every correlation is normalized by."
                )

    @property
    def max_l(self) -> int:
        """The highest leg degree."""
        return max(self.l)

    @property
    def max_L(self) -> int:
        """The highest rotation degree."""
        return max(self.L)

    def __call__(self, *directions: Float[Array, "... d"]) -> Float[Array, "... n_multipoles"]:
        """Every basis function at the given directions, along the last axis.

        **Arguments:**

        - `directions`: one array of 2- or 3-component vectors per free leg, with matching
          leading shapes; they need not be unit vectors.
        """
        if not directions:
            raise ValueError("Give one direction per free leg.")
        n_dims = int(np.shape(directions[0])[-1])
        units = [_unit(jnp.asarray(v)) for v in directions]
        labels = self._labels(n_dims, len(directions))
        return jnp.stack([_evaluate(label, n_dims, units) for label in labels], axis=-1)

    # --- What the estimators use ----------------------------------------------------------

    def _labels(self, n_dims: int, n_legs: int) -> tuple:
        """The internal label of every function, in result order (monopole first)."""
        return _labels(self.l, self.L, n_dims, n_legs)

    def _names(self, n_dims: int, n_legs: int) -> tuple[str, ...]:
        """A readable name for every function, in result order."""
        return tuple(_name(label, n_dims, n_legs) for label in self._labels(n_dims, n_legs))

    def _parities(self, n_dims: int, n_legs: int) -> tuple[str, ...]:
        """Each function's parity: "odd" if a mirror image changes its sign (it then measures
        handedness), "even" if not. In 3D, odd l1 + l2 (+ l3); for rotating functions a mirror
        image also rotates the block, so this is the sign under inversion. In 2D, the sines at
        rotation degree 0; a 2D rotating function has "none", as a mirror image mixes its pair."""
        return tuple(_parity(label, n_dims, n_legs) for label in self._labels(n_dims, n_legs))

    def _inversion_odd(self, n_dims: int, n_legs: int) -> tuple[bool, ...]:
        """Whether each function is odd under inversion, every direction reversed (its sum is
        then imaginary): in 3D, odd l1 + l2 (+ l3); in 2D, odd rotation degree M."""
        return tuple(
            _inversion_odd(label, n_dims, n_legs) for label in self._labels(n_dims, n_legs)
        )

    def _blocks(self, n_dims: int, n_legs: int) -> tuple[tuple[int, int, int], ...]:
        """The rotating blocks: (start, size, rotation degree), contiguous in result order."""
        return _blocks(self.l, self.L, n_dims, n_legs)

    def _rotation(self, n_dims: int, n_legs: int, rotation) -> list:
        """The rotation matrix of every rotating block, in `_blocks` order, for a rotation (a
        matrix (..., 3, 3) in 3D, an angle (...) in 2D): basis(R p, ...) = rho(R) basis(p, ...)."""
        matrices = []
        for _, _, degree in self._blocks(n_dims, n_legs):
            if n_dims == 3:
                matrices.append(wigner_d(degree, rotation))
            else:
                c, s = jnp.cos(degree * rotation), jnp.sin(degree * rotation)
                matrices.append(jnp.stack([jnp.stack([c, -s], -1), jnp.stack([s, c], -1)], -2))
        return matrices


@functools.cache
def _labels(ls: tuple, Ls: tuple, n_dims: int, n_legs: int) -> tuple:
    """Every function's label for leg degrees `ls` and rotation degrees `Ls`: the isotropic
    ones first (the monopole first of all), then each rotating block, contiguous."""
    if n_dims not in (2, 3):
        raise ValueError(f"Directions have 2 or 3 components, got {n_dims}.")
    if n_legs not in (1, 2, 3):
        raise ValueError(f"Multipoles have 1, 2 or 3 free legs, got {n_legs}.")
    if n_dims == 3 and n_legs == 3 and max(ls) > MAX_ORDER:
        raise NotImplementedError(
            f"The 3D trispectrum's leg degrees go up to {MAX_ORDER}: its isotropic couplings are "
            "tabulated to 2, and its memory and work grow as the cube of the number of harmonic "
            "components per leg (729 products per configuration at degree 2, 15,625 at 4). The "
            "power spectrum, the bispectrum and the 2D trispectrum take any degree."
        )
    if n_legs == 1 and ls != Ls:
        raise ValueError(
            "For one free leg (the power spectrum), a direction's degree is also its rotation "
            "degree, so the leg and rotation degrees must be equal: use "
            f"HarmonicBasis(max_l={max(ls)}, max_L={max(ls)}), or the same set for `l` and `L`."
        )
    if max(Ls) > n_legs * max(ls):
        raise ValueError(
            f"Rotation degree {max(Ls)} exceeds the highest rotation degree {n_legs} legs of "
            f"degrees {ls} can reach ({n_legs * max(ls)})."
        )
    rotating = _rotating_labels(ls, Ls, n_dims, n_legs)
    reached = {label[3] if label[0] == "L" else sum(label[1]) for label in rotating}
    missing = [L for L in Ls if L > 0 and L not in reached]
    if missing:
        raise ValueError(
            f"Rotation degrees {missing} cannot be formed by {n_legs} legs of degrees {ls}."
        )
    return _isotropic_labels(ls, n_dims, n_legs) + rotating


def _isotropic_labels(ls: tuple, n_dims: int, n_legs: int) -> tuple:
    if n_legs == 1:
        return (0,)
    if n_legs == 2:
        if n_dims == 3:
            return tuple(ls)
        return ((0, "cos"),) + tuple((l, kind) for l in ls if l > 0 for kind in ("cos", "sin"))
    if n_dims == 3:
        return tuple(c for c in _trispectrum_3d(max(ls)) if all(l in ls for l in c))
    return tuple(c for c in multipoles_2d(max(ls)) if all(abs(m) in ls for m in c[:3]))


def _rotating_labels(ls: tuple, Ls: tuple, n_dims: int, n_legs: int) -> tuple:
    """Blocks of the rotation degrees L > 0 in Ls, each contiguous: in 3D ("L", legs, l12, L, m)
    for m = -L..L; in 2D ("M", frequencies, kind) for the cosine and sine of the total phase."""
    labels = []
    if n_dims == 3:
        for L in (L for L in Ls if L > 0):
            for legs, intermediate in _couplings(ls, n_legs, L):
                labels += [("L", legs, intermediate, L, m) for m in range(-L, L + 1)]
    else:
        frequencies = sorted({sign * l for l in ls for sign in (1, -1)})
        for M in (M for M in Ls if M > 0):
            for ms in itertools.product(frequencies, repeat=n_legs):
                if sum(ms) == M:
                    labels += [("M", ms, "cos"), ("M", ms, "sin")]
    return tuple(labels)


def _couplings(ls: tuple, n_legs: int, L: int) -> list:
    """The leg degrees in `ls` (and intermediate degree, for three legs) that reach a total L."""
    if n_legs == 1:
        return [((L,), None)] if L in ls else []
    if n_legs == 2:
        pairs = itertools.product(ls, repeat=2)
        return [((l1, l2), None) for l1, l2 in pairs if abs(l1 - l2) <= L <= l1 + l2]
    found = []
    for l1, l2, l3 in itertools.product(ls, repeat=3):
        for l12 in range(abs(l1 - l2), l1 + l2 + 1):
            if abs(l12 - l3) <= L <= l12 + l3:
                found.append(((l1, l2, l3), l12))
    return found


def _degrees(name: str, maximum, values, default: int) -> tuple[int, ...]:
    """The sorted set of degrees from `max_<name>` (every degree up to it) or `<name>` (exactly
    these): one or the other, never both."""
    if maximum is not None and values is not None:
        raise ValueError(f"Pass `max_{name}` or `{name}`, not both.")
    if values is None:
        maximum = default if maximum is None else maximum
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0:
            raise ValueError(f"`max_{name}` is a non-negative integer, got {maximum!r}.")
        return tuple(range(maximum + 1))
    message = f"`{name}` is a non-negative integer or a set of them, got {values!r}."
    if isinstance(values, bool):
        raise ValueError(message)
    if isinstance(values, int):
        items: tuple = (values,)
    else:
        try:
            items = tuple(values)
        except TypeError:
            raise ValueError(message) from None
    if not items or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in items):
        raise ValueError(message)
    return tuple(sorted(set(items)))


@functools.cache
def _blocks(ls: tuple, Ls: tuple, n_dims: int, n_legs: int) -> tuple:
    labels = _labels(ls, Ls, n_dims, n_legs)
    blocks, i = [], 0
    while i < len(labels):
        label = labels[i]
        if isinstance(label, tuple) and label and label[0] in ("L", "M"):
            degree = label[3] if label[0] == "L" else sum(label[1])
            size = 2 * degree + 1 if label[0] == "L" else 2
            blocks.append((i, size, degree))
            i += size
        else:
            i += 1
    return tuple(blocks)


def _parity(label, n_dims: int, n_legs: int) -> str:
    if isinstance(label, tuple) and label and label[0] == "L":
        return "odd" if sum(label[1]) % 2 else "even"
    if isinstance(label, tuple) and label and label[0] == "M":
        return "none"
    if n_dims == 2:
        return "odd" if n_legs >= 2 and label[-1] == "sin" else "even"
    return "odd" if n_legs == 3 and sum(label) % 2 else "even"


def _inversion_odd(label, n_dims: int, n_legs: int) -> bool:
    if isinstance(label, tuple) and label and label[0] == "L":
        return sum(label[1]) % 2 == 1
    if isinstance(label, tuple) and label and label[0] == "M":
        return sum(label[1]) % 2 == 1
    return n_dims == 3 and n_legs == 3 and sum(label) % 2 == 1


def _name(label, n_dims: int, n_legs: int) -> str:
    if isinstance(label, tuple) and label and label[0] == "L":
        _, legs, intermediate, L, m = label
        middle = f" l12={intermediate}" if intermediate is not None else ""
        return f"l=({','.join(map(str, legs))}{',' if len(legs) == 1 else ''}){middle} L={L} m={m}"
    if isinstance(label, tuple) and label and label[0] == "M":
        _, ms, kind = label
        return f"m=({','.join(map(str, ms))}{',' if len(ms) == 1 else ''}) {kind}"
    if n_legs == 1:
        return "l=(0,)"
    if n_legs == 2:
        if n_dims == 3:
            return f"l=({label},{label})"
        l, kind = label
        return f"m=({l},{-l}) {kind}"
    if n_dims == 3:
        return "l=({},{},{})".format(*label)
    return "m=({},{},{}) {}".format(*label)


def _unit(v):
    norm = jnp.linalg.norm(v, axis=-1, keepdims=True)
    return jnp.where(norm > 0, v / jnp.where(norm > 0, norm, 1.0), 0.0)


def _angle(v):
    return jnp.arctan2(v[..., 1], v[..., 0])


def _evaluate(label, n_dims: int, units: list) -> Array:
    """One basis function, exactly as the estimators weight configurations."""
    shape = units[0].shape[:-1]
    if isinstance(label, tuple) and label and label[0] == "M":  # sqrt(2) cos, sin of the total
        _, ms, kind = label
        phase = sum(m * _angle(v) for m, v in zip(ms, units, strict=True))
        return math.sqrt(2.0) * (jnp.cos(phase) if kind == "cos" else jnp.sin(phase))
    if isinstance(label, tuple) and label and label[0] == "L":  # coupled real harmonics
        _, legs, intermediate, L, m = label
        ys = [real_harmonics(l, v) for l, v in zip(legs, units, strict=True)]
        scale = (4 * math.pi) ** (len(legs) / 2)  # mean square 1 over directions
        if len(legs) == 1:
            return scale * ys[0][m + L]
        if len(legs) == 2:
            Q = jnp.asarray(coupling(legs[0], legs[1], L)[:, m + L]).reshape(len(ys[0]), len(ys[1]))
            return scale * jnp.einsum("ij,i...,j...->...", Q, ys[0], ys[1], precision=EXACT)
        first = jnp.asarray(coupling(legs[0], legs[1], intermediate)).reshape(
            len(ys[0]), len(ys[1]), 2 * intermediate + 1
        )
        second = jnp.asarray(coupling(intermediate, legs[2], L)[:, m + L]).reshape(
            2 * intermediate + 1, len(ys[2])
        )
        return scale * jnp.einsum("ijk,kl,i...,j...,l...->...", first, second, *ys, precision=EXACT)
    if len(units) == 1:
        return jnp.ones(shape)
    if len(units) == 2:
        a, b = units
        if n_dims == 3:  # sqrt(2l + 1) P_l(a . b), through the addition theorem
            assert isinstance(label, int)
            l = label
            ya, yb = real_spherical_harmonics(l, a), real_spherical_harmonics(l, b)
            return 4 * math.pi / math.sqrt(2 * l + 1) * jnp.sum(ya * yb, axis=0)
        l, kind = label
        if l == 0:
            return jnp.ones(shape)
        phase = l * (_angle(a) - _angle(b))
        return math.sqrt(2.0) * (jnp.cos(phase) if kind == "cos" else jnp.sin(phase))
    a, b, c = units
    if n_dims == 3:  # the Cahn-Slepian functions, from their coupling coefficients
        G = jnp.asarray(_isotropic_coupling(tuple(label)))
        ys = [real_spherical_harmonics(l, v) for l, v in zip(label, (a, b, c), strict=True)]
        return jnp.einsum("ijk,i...,j...,k...->...", G, *ys, precision=EXACT)
    m1, m2, m3, kind = label
    phase = m1 * _angle(a) + m2 * _angle(b) + m3 * _angle(c)
    scale = 1.0 if (m1, m2, m3) == (0, 0, 0) else math.sqrt(2.0)
    return scale * (jnp.cos(phase) if kind == "cos" else jnp.sin(phase))
