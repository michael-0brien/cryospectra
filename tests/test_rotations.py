"""Rotations: real harmonics, their rotation matrices and couplings, the rotating basis
functions, and `rotate_multipoles`, which gives the sums of rotated maps from the sums of the
maps."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis
from cryospectra._basis.rotations import coupling, quaternion_to_matrix, real_harmonics, wigner_d
from cryospectra._basis.spherical_harmonics import real_spherical_harmonics
from cryospectra._engines.multipoles import MultipoleTrispectrumSums
from test_basis import _brute_force, _directions


def _random_rotation(seed):
    q = np.random.default_rng(seed).standard_normal(4)
    return np.asarray(quaternion_to_matrix(q / np.linalg.norm(q)))


# --- Harmonics, rotation matrices, couplings, quaternions ----------------------------------


def test_harmonics():
    v = _directions(500, 3, 0)
    for l in range(3):  # the same functions as the existing harmonics
        np.testing.assert_allclose(real_harmonics(l, v), real_spherical_harmonics(l, v), atol=1e-14)
    w = _directions(400_000, 3, 1)
    for l in range(7):  # orthonormal on the sphere (Monte Carlo)
        Y = np.asarray(real_harmonics(l, w))
        np.testing.assert_allclose(4 * np.pi * Y @ Y.T / len(w), np.eye(2 * l + 1), atol=0.02)


def test_wigner_d():
    v = _directions(50, 3, 2)
    R1, R2 = _random_rotation(3), _random_rotation(4)
    for l in range(7):
        D1, D2 = (np.asarray(wigner_d(l, jnp.asarray(R))) for R in (R1, R2))
        np.testing.assert_allclose(D1 @ D1.T, np.eye(2 * l + 1), atol=1e-12)
        np.testing.assert_allclose(wigner_d(l, jnp.asarray(R1 @ R2)), D1 @ D2, atol=1e-12)
        np.testing.assert_allclose(wigner_d(l, jnp.eye(3)), np.eye(2 * l + 1), atol=1e-12)
        np.testing.assert_allclose(
            real_harmonics(l, v @ R1.T), D1 @ real_harmonics(l, v), atol=1e-12
        )
    batched = wigner_d(2, jnp.stack([jnp.asarray(R1), jnp.asarray(R2)]))
    assert batched.shape == (2, 5, 5)


def test_couplings():
    rotations = [_random_rotation(s) for s in (5, 6)]
    for l1, l2 in itertools.product(range(5), range(3)):
        for L in range(abs(l1 - l2), l1 + l2 + 1):
            Q = coupling(l1, l2, L)
            np.testing.assert_allclose(Q.T @ Q, np.eye(2 * L + 1), atol=1e-12)
            for R in rotations:
                D = [np.asarray(wigner_d(l, jnp.asarray(R))) for l in (l1, l2, L)]
                np.testing.assert_allclose(np.kron(D[0], D[1]) @ Q, Q @ D[2], atol=1e-12)
    with pytest.raises(ValueError, match="cannot couple"):
        coupling(1, 1, 3)


def test_quaternions_follow_cryojax():
    rotations = pytest.importorskip("cryojax.rotations")
    rng = np.random.default_rng(7)
    v = jnp.asarray(_directions(1, 3, 8)[0])
    for q in rng.standard_normal((20, 4)):
        q = jnp.asarray(q / np.linalg.norm(q))
        so3 = rotations.SO3(wxyz=q)
        np.testing.assert_allclose(quaternion_to_matrix(q), so3.as_matrix(), atol=1e-12)
        np.testing.assert_allclose(quaternion_to_matrix(q) @ v, so3.apply(v), atol=1e-12)  # active


# --- Rotating basis functions -----------------------------------------------------------------


CASES = [(n_dims, n_legs) for n_dims in (2, 3) for n_legs in (1, 2, 3)]


def _basis(n_legs):
    return HarmonicBasis(max_l=2, max_L=2)


@pytest.mark.parametrize("n_dims, n_legs", CASES)
def test_rotating_functions_rotate_by_their_blocks(n_dims, n_legs):
    basis = _basis(n_legs)
    directions = [_directions(60, n_dims, 10 + s) for s in range(n_legs)]
    values = np.asarray(basis(*directions))
    blocks = basis._blocks(n_dims, n_legs)
    inside = np.zeros(values.shape[-1], bool)
    for start, size, _ in blocks:
        inside[start : start + size] = True
    for seed in range(3):
        if n_dims == 3:
            R = _random_rotation(20 + seed)
            rotation, rotated = jnp.asarray(R), [d @ R.T for d in directions]
        else:
            alpha = 0.7 + 1.3 * seed
            c, s = math.cos(alpha), math.sin(alpha)
            rotation, rotated = (
                jnp.asarray(alpha),
                [d @ np.array([[c, -s], [s, c]]).T for d in directions],
            )
        moved = np.asarray(basis(*rotated))
        np.testing.assert_allclose(moved[:, ~inside], values[:, ~inside], atol=1e-11)  # rotation 0
        for (start, size, _), block in zip(
            blocks, basis._rotation(n_dims, n_legs, rotation), strict=True
        ):
            np.testing.assert_allclose(
                moved[:, start : start + size],
                values[:, start : start + size] @ np.asarray(block).T,
                atol=1e-11,
            )


@pytest.mark.parametrize("n_dims, n_legs", CASES)
def test_rotating_functions_are_orthonormal_and_extend_the_isotropic_ones(n_dims, n_legs):
    basis = _basis(n_legs)
    isotropic = HarmonicBasis(max_l=2, max_L=0) if n_legs > 1 else HarmonicBasis(max_l=0, max_L=0)
    labels = basis._labels(n_dims, n_legs)
    if n_legs > 1:
        assert labels[: len(isotropic._labels(n_dims, n_legs))] == isotropic._labels(n_dims, n_legs)
    names = basis._names(n_dims, n_legs)
    assert len(names) == len(set(names)) == len(labels)
    directions = [_directions(200_000, n_dims, 30 + s) for s in range(n_legs)]
    w = np.asarray(basis(*directions))
    gram = w.T @ w / len(w)
    np.testing.assert_allclose(np.diag(gram), 1.0, atol=0.03)  # mean square 1
    for start, size, _ in basis._blocks(n_dims, n_legs):  # orthonormal within each block
        np.testing.assert_allclose(
            gram[start : start + size, start : start + size], np.eye(size), atol=0.03
        )


def test_counts():
    basis = HarmonicBasis(max_l=2, max_L=2)
    assert len(basis._labels(3, 2)) == 51 and len(basis._labels(3, 3)) == 323
    assert len(HarmonicBasis(max_l=2, max_L=2)._labels(3, 1)) == 1 + 3 + 5
    with pytest.raises(ValueError, match="exceeds"):
        HarmonicBasis(max_l=1, max_L=3)._labels(3, 2)


@pytest.mark.parametrize("n_dims, n_legs", CASES)
def test_inversion_signs(n_dims, n_legs):
    basis = _basis(n_legs)
    directions = [_directions(60, n_dims, 40 + s) for s in range(n_legs)]
    signs = np.where(np.asarray(basis._inversion_odd(n_dims, n_legs)), -1.0, 1.0)
    np.testing.assert_allclose(
        basis(*(-d for d in directions)), basis(*directions) * signs, atol=1e-11
    )


# --- `rotate_multipoles`: the sums of rotated maps ---------------------------------------


def _rotate_map_90(x, n_dims):
    """The map rotated by 90 degrees counterclockwise in (x, y) about the grid origin, on the
    periodic grid, which is exact. Axes are (z,) y, x, with x along the last axis.

    The rotation R takes (x, y) to (-y, x); an active rotation gives new(r) = old(R^T r), and
    R^T (x, y) = (y, -x): the new map at row y, column x is the old one at row -x, column y."""
    n = x.shape[-1]
    rows, columns = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return x[..., (-columns) % n, rows % n]


@pytest.mark.parametrize(
    "n_dims", [2, pytest.param(3, marks=[pytest.mark.validation, pytest.mark.gpu])]
)
def test_rotate_gives_the_sums_of_the_rotated_maps(n_dims):
    # small enough for a brute force over every configuration
    shape = (10, 10, 10) if n_dims == 3 else (24, 24)
    configuration = ((0, 1), (0, 1)) if n_dims == 3 else ((2, 3), (2, 3))
    rng = np.random.default_rng(50 + n_dims)
    x1 = rng.standard_normal(shape) ** 2
    x2 = x1 + 0.5 * rng.standard_normal(shape)
    # in 3D, leg degree 1 keeps the brute force fast while still rotating blocks of L = 1, 2
    basis = HarmonicBasis(max_l=2 if n_dims == 2 else 1, max_L=2)
    before = _brute_force(x1, x2, *configuration, basis, n_dims)
    after = _brute_force(
        _rotate_map_90(x1, n_dims), _rotate_map_90(x2, n_dims), *configuration, basis, n_dims
    )
    zeros = jnp.zeros_like(jnp.asarray(before))
    sums = MultipoleTrispectrumSums(
        cross=jnp.asarray(before),
        self_1=zeros,
        self_2=zeros,
        disconnected_cross=zeros,
        disconnected_1=zeros,
        disconnected_2=zeros,
        basis=basis,
        real_shape=shape,
    )
    if n_dims == 3:
        rotation = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    else:
        rotation = jnp.asarray(math.pi / 2)
    rotated = cryospectra.rotate_multipoles(sums, rotation)
    np.testing.assert_allclose(rotated.cross, after, rtol=1e-9, atol=1e-9 * np.max(np.abs(after)))
    assert not np.allclose(before, after)  # the rotating multipoles did change


def test_rotate_accepts_every_rotation_form_and_vmap():
    shape = (12, 12, 12)
    basis = HarmonicBasis(max_l=2, max_L=2)
    n = len(basis._labels(3, 3))
    values = jnp.asarray(np.random.default_rng(60).standard_normal((4, n)))
    nan = values.at[:, 1:].set(jnp.nan)  # self sums defined for the monopole only
    sums = MultipoleTrispectrumSums(
        cross=values, self_1=values, self_2=nan, disconnected_cross=values,
        disconnected_1=values, disconnected_2=values, basis=basis, real_shape=shape,
    )  # fmt: skip
    q = np.random.default_rng(61).standard_normal(4)
    q = q / np.linalg.norm(q)
    by_matrix = cryospectra.rotate_multipoles(sums, quaternion_to_matrix(jnp.asarray(q)))
    by_quaternion = cryospectra.rotate_multipoles(sums, jnp.asarray(q))

    class LikeSO3:  # anything with as_matrix(), such as cryoJAX's SO3
        def as_matrix(self):
            return quaternion_to_matrix(jnp.asarray(q))

    by_object = cryospectra.rotate_multipoles(sums, LikeSO3())
    for other in (by_quaternion, by_object):
        np.testing.assert_allclose(other.cross, by_matrix.cross, atol=1e-12)
    np.testing.assert_allclose(
        by_matrix.self_2[:, 0], values[:, 0]
    )  # the monopole, untouched by nan
    many = jnp.stack([jnp.asarray(_random_rotation(s)) for s in range(3)])
    stacked = jax.vmap(lambda R: cryospectra.rotate_multipoles(sums, R).cross)(many)
    np.testing.assert_allclose(
        stacked[1], cryospectra.rotate_multipoles(sums, many[1]).cross, atol=1e-12
    )
    with pytest.raises(ValueError, match="one rotation"):
        cryospectra.rotate_multipoles(sums, many)
    with pytest.raises(ValueError, match="angle"):
        cryospectra.rotate_multipoles(
            MultipoleTrispectrumSums(
                cross=values[:, :1],
                self_1=values[:, :1],
                self_2=values[:, :1],
                disconnected_cross=values[:, :1],
                disconnected_1=values[:, :1],
                disconnected_2=values[:, :1],
                basis=HarmonicBasis(max_l=0),
                real_shape=(24, 24),
            ),  # fmt: skip
            jnp.asarray(q),
        )
