"""Multipole trispectra with one input per leg: they reduce to the two-input sums for
(A, A, B, B), and match basis-weighted sums over every quadrilateral for any four inputs."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis, MultipoleTrispectrum
from reference_multipoles import _routes, full_grid_shells


FIELDS = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")
BASES = [HarmonicBasis(max_l=2), HarmonicBasis(max_l=1, max_L=1)]
CONFIGURATIONS = [(1, 2), (1, 1), (1, 2, 2, 1), (0, 1, 1, 2), (1, 1, 1, 1)]


def _maps(shape, n):
    rng = np.random.default_rng(2)
    return [rng.standard_normal(shape) ** 2 + 0.3 * rng.standard_normal(shape) for _ in range(n)]


def _close(a, b, scale=None):
    a, b = np.asarray(a), np.asarray(b)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    a, b = np.nan_to_num(a), np.nan_to_num(b)
    scale = np.abs(b).max() if scale is None else scale
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(scale, 1e-300))


def _brute_force_four(fs, first, second, basis, shape):
    """Every quadrilateral p1 + p2 = p3 + p4 = K != 0 with p1, p2 on `first` and p3, p4 on
    `second`: (total, disconnected) of F1(p1) F2(p2) F3*(p3) F4*(p4) basis(p1, p2, p3), with
    the real or imaginary part by inversion parity. Disconnected: {p3, p4} = {p1, p2} as grid
    points, each quadrilateral once."""
    shell, k = full_grid_shells(shape)
    norm = np.linalg.norm(k, axis=-1, keepdims=True)
    unit = np.where(norm > 0, k / np.where(norm > 0, norm, 1), 0.0)
    routes_a, routes_b = _routes(shell, k, shape, *first), _routes(shell, k, shape, *second)
    legs = [[], [], [], []]
    for K, pairs_a in routes_a.items():
        pairs_b = routes_b.get(K, [])
        if not pairs_b or not np.any(k[K]):
            continue
        a, b = (np.array([p[i] for p in pairs_a]) for i in (0, 1))
        c, d = (np.array([p[i] for p in pairs_b]) for i in (0, 1))
        for leg, values, axis in ((0, a, 1), (1, b, 1), (2, c, 0), (3, d, 0)):
            tiled = np.repeat(values, len(c), axis=0) if axis == 1 else np.tile(values, (len(a), 1))
            legs[leg].append(tiled)
    a, b, c, d = (np.concatenate(leg) for leg in legs)
    f1, f2, f3, f4 = fs
    product = f1[tuple(a.T)] * f2[tuple(b.T)] * np.conj(f3[tuple(c.T)] * f4[tuple(d.T)])
    weights = np.asarray(basis(unit[tuple(a.T)], unit[tuple(b.T)], unit[tuple(c.T)]))
    same = lambda u, v: np.all(u == v, axis=-1)  # noqa: E731
    paired = (same(a, c) & same(b, d)) | (same(a, d) & same(b, c))
    odd = np.asarray(basis._inversion_odd(len(shape), 3))
    part = lambda z: np.where(odd, np.imag(z), np.real(z))  # noqa: E731
    return part(product @ weights), part((product * paired) @ weights)


@pytest.mark.parametrize("shape", [(16, 16), (12, 12, 12)])
@pytest.mark.parametrize("basis", BASES)
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_reduces_to_two_inputs(shape, basis, configuration):
    a, b = (jnp.fft.rfftn(x) for x in _maps(shape, 2))
    estimator = MultipoleTrispectrum(cryospectra.FrequencyGrid(shape), *configuration, basis=basis)
    two, four = estimator(a, b), estimator(a, a, b, b)
    for name in FIELDS:
        _close(getattr(four, name), getattr(two, name))


def test_one_input_fills_every_leg():
    (a,) = (jnp.fft.rfftn(x) for x in _maps((12, 12, 12), 1))
    estimator = MultipoleTrispectrum(cryospectra.FrequencyGrid((12, 12, 12)), 1, 2, basis=BASES[1])
    one, four = estimator(a), estimator(a, a, a, a)
    for name in FIELDS:
        _close(getattr(one, name), getattr(four, name))


@pytest.mark.parametrize("shape", [(16, 16), (12, 12, 12)])
@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_matches_brute_force(shape, configuration):
    basis = BASES[1]
    xs = _maps(shape, 4)
    sums = MultipoleTrispectrum(cryospectra.FrequencyGrid(shape), *configuration, basis=basis)(
        *(jnp.fft.rfftn(x) for x in xs)
    )
    fs = [np.fft.fftn(x) for x in xs]
    first = configuration[:2]
    second = configuration[2:] if len(configuration) == 4 else first
    n2 = np.prod(shape) ** 2
    for (maps, a_shells, b_shells), names in (
        ((fs, first, second), ("cross", "disconnected_cross")),
        (((fs[0], fs[1], fs[0], fs[1]), first, first), ("self_1", "disconnected_1")),
        (((fs[2], fs[3], fs[2], fs[3]), second, second), ("self_2", "disconnected_2")),
    ):
        total, disconnected = _brute_force_four(maps, a_shells, b_shells, basis, shape)
        scale = np.max(np.abs(total))
        _close(n2 * np.asarray(getattr(sums, names[0])), total, scale)
        _close(n2 * np.asarray(getattr(sums, names[1])), disconnected, scale)


def test_four_inputs_need_every_leg_on_a_shell():
    shape = (16, 16, 16)
    a = jnp.fft.rfftn(_maps(shape, 1)[0])
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipoleTrispectrum(grid, 1, 1, 1, basis=BASES[0])
    with pytest.raises(ValueError, match="three-shell form takes two inputs"):
        estimator(a, a, a, a)
