"""Equal shells (k1 = k2): two disconnected pairings, against brute force and a null test."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum
from reference_trispectrum import brute, brute_disconnected


SHAPE = (16, 16, 16)
N_POINTS = np.prod(SHAPE)


def close(actual, expected):
    """Equal to rounding: FFT round-off leaves ~1e-15 of the largest sum in empty bins."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = max(np.abs(expected).max(), 1.0)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12 * scale)


@pytest.fixture(scope="module")
def maps():
    rng = np.random.default_rng(11)
    blobs = np.zeros(SHAPE)
    for c in rng.uniform(4, 12, (12, 3)):  # some structure, so the connected part is not zero
        grid_points = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1)
        blobs += np.exp(-np.sum((grid_points - c) ** 2, -1) / 2.0)
    return blobs + 0.3 * rng.standard_normal(SHAPE), blobs + 0.3 * rng.standard_normal(SHAPE)


@pytest.mark.parametrize("shell", [1, 2])
def test_equal_shells_match_brute_force(maps, shell):
    x1, x2 = maps
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = BinnedTrispectrum(grid, shell, shell)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    cross, n_quadrilaterals = brute(x1, x2, grid, shell, shell, shell, shell)
    d_cross, n_disconnected = brute_disconnected(x1, x2, grid, shell, shell, shell, shell)
    d_1, _ = brute_disconnected(x1, x1, grid, shell, shell, shell, shell)
    d_2, _ = brute_disconnected(x2, x2, grid, shell, shell, shell, shell)
    scale = N_POINTS**2
    close(np.asarray(sums.cross) * scale, cross)
    close(np.asarray(sums.disconnected_cross) * scale, d_cross)
    close(np.asarray(sums.disconnected_1) * scale, d_1)
    close(np.asarray(sums.disconnected_2) * scale, d_2)
    np.testing.assert_allclose(np.asarray(sums.n_quadrilaterals), n_quadrilaterals)
    np.testing.assert_allclose(np.asarray(sums.n_disconnected), n_disconnected)


def test_equal_pairs_on_each_side(maps):
    # (k1, k2) = (1, 1) for map 1 and (k3, k4) = (2, 2) for map 2: no pairing across the
    # two maps, but each map's own sums keep both pairings
    x1, x2 = maps
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = BinnedTrispectrum(grid, 1, 1, 2, 2)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    scale = N_POINTS**2
    np.testing.assert_allclose(np.asarray(sums.disconnected_cross), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sums.n_disconnected), 0.0)
    d_1, _ = brute_disconnected(x1, x1, grid, 1, 1, 1, 1)
    d_2, _ = brute_disconnected(x2, x2, grid, 2, 2, 2, 2)
    close(np.asarray(sums.disconnected_1) * scale, d_1)
    close(np.asarray(sums.disconnected_2) * scale, d_2)


def test_pairs_match_single_calls_with_equal_shells(maps):
    grid = cryospectra.FrequencyGrid(SHAPE)
    stack = jnp.stack([jnp.fft.rfftn(x) for x in maps])
    shell_1, shell_2 = grid.valid_shell_pairs(first_shell=1, include_equal=True)
    estimator = BinnedTrispectrum(grid, shell_1, shell_2)
    many = estimator(stack, None, pairs=(np.array([0, 0]), np.array([0, 1])))
    for k, (i, j) in enumerate([(0, 0), (0, 1)]):
        single = estimator(stack[i], stack[j])
        for name in (
            "cross",
            "self_1",
            "self_2",
            "disconnected_cross",
            "disconnected_1",
            "disconnected_2",
            "n_disconnected",
        ):
            np.testing.assert_allclose(
                getattr(many, name)[k], getattr(single, name), rtol=1e-9, atol=1e-12
            )


def test_connected_part_of_a_gaussian_field_vanishes_on_equal_shells():
    # A Gaussian field has no connected trispectrum: (S - D) / S averages to zero. Missing
    # the second pairing would leave about half of S.
    grid = cryospectra.FrequencyGrid(SHAPE)
    rng = np.random.default_rng(12)
    estimator = BinnedTrispectrum(grid, 2, 2)
    ratios = []
    for _ in range(40):
        r = jnp.fft.rfftn(rng.standard_normal(SHAPE))
        sums = estimator(r, r).sum_wavevector_bins()
        ratios.append(float((sums.self_1 - sums.disconnected_1) / sums.self_1))
    ratios = np.asarray(ratios)
    assert abs(ratios.mean()) < 4 * ratios.std() / np.sqrt(ratios.size)
    assert abs(ratios.mean()) < 0.05


def test_multipoles_accept_equal_shells():
    # equal shells are supported by the multipoles too: their monopole is the binned sum
    grid = cryospectra.FrequencyGrid(SHAPE)
    r = jnp.fft.rfftn(np.random.default_rng(13).standard_normal(SHAPE))
    binned = BinnedTrispectrum(grid, 2, 2)(r, r).sum_wavevector_bins()
    monopole = cryospectra.MultipoleTrispectrum(grid, 2, 2)(r, r)  # monopole first
    close(np.asarray(monopole.cross)[..., 0], np.asarray(binned.cross))
    close(np.asarray(monopole.disconnected_cross)[..., 0], np.asarray(binned.disconnected_cross))


def test_enumerators():
    grid = cryospectra.FrequencyGrid((48, 48, 48))
    k1, k2 = grid.valid_shell_pairs(1, include_equal=True)
    assert np.all(k1 <= k2) and np.any(k1 == k2)
    q = np.stack(grid.valid_shell_quadruplets(1))
    assert np.all(q[0] <= q[1]) and np.all(q[2] <= q[3])
    assert np.all((q[0] < q[2]) | ((q[0] == q[2]) & (q[1] <= q[3])))  # each configuration once
    assert len({tuple(x) for x in q.T}) == q.shape[1]
    t = np.stack(grid.valid_shell_triplets(1))
    assert np.all((t[0] <= t[1]) & (t[1] <= t[2]))
    t_all = np.stack(grid.valid_shell_triplets(1, all_orderings=True))
    assert t_all.shape[1] > t.shape[1] and np.all(t_all[0] <= t_all[1])
