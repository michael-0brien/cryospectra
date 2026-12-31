"""BinnedFSC, BinnedTSC and MultipoleFSC are front ends to the spectrum estimators: the same sums.
pairwise_correlation is pool_correlation of every pair, as a table; pooling is plain by default."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra


def _maps(n=4, shape=(24, 24, 24), seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(shape)
    return jnp.fft.rfftn(
        jnp.asarray([base + 0.8 * rng.standard_normal(shape) for _ in range(n)]), axes=(1, 2, 3)
    )


def test_binned_fsc_is_the_power_spectrum_estimator_over_every_pair():
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps()
    first, second = np.triu_indices(4, 1)
    expected = cryospectra.BinnedPowerspectrum(grid)(maps, None, pairs=(first, second))
    sums = cryospectra.BinnedFSC(grid)(maps)
    np.testing.assert_allclose(np.asarray(sums.cross), np.asarray(expected.cross), rtol=1e-12)
    two = cryospectra.BinnedFSC(grid)(maps[0], maps[1])
    np.testing.assert_allclose(
        np.asarray(cryospectra.correlate_shells(two)),
        np.asarray(cryospectra.fsc(maps[0], maps[1], grid)),
        rtol=1e-12,
        equal_nan=True,
    )


def test_binned_tsc_uses_every_pair_of_shells_up_to_the_frequency():
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps()
    centres = np.asarray(grid.shell_centres())
    estimator = cryospectra.BinnedTSC(grid, minimum_frequency=centres[2], maximum_frequency=0.2)
    shell_1, shell_2 = (np.asarray(s) for s in grid.valid_shell_pairs(2))
    keep = (centres[shell_1] <= 0.2) & (centres[shell_2] <= 0.2)
    np.testing.assert_array_equal(estimator.shell_pairs[0], shell_1[keep])
    np.testing.assert_array_equal(estimator.shell_pairs[1], shell_2[keep])
    expected = cryospectra.BinnedTrispectrum(grid, shell_1[keep], shell_2[keep])(
        maps, None, pairs=np.triu_indices(4, 1)
    )
    np.testing.assert_allclose(
        np.asarray(estimator(maps).cross), np.asarray(expected.cross), rtol=1e-12
    )
    with pytest.raises(ValueError, match="No pair of shells"):
        cryospectra.BinnedTSC(grid, maximum_frequency=0.0)


@pytest.mark.parametrize("shell_batch_size", [1, 8])
def test_binned_tsc_execution_changes_memory_not_results(shell_batch_size):
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps()
    plain = cryospectra.BinnedTSC(grid, maximum_frequency=0.2)
    options = cryospectra.ExecutionOptions(
        batch_sizes=cryospectra.BatchSizes(shell=shell_batch_size, pair=shell_batch_size)
    )
    batched = cryospectra.BinnedTSC(grid, maximum_frequency=0.2, execution=options)
    assert batched.estimator.execution == options
    for inputs in [(maps,), (maps[0], maps[1])]:
        expected, sums = plain(*inputs), batched(*inputs)
        for field in ("cross", "self_1", "self_2"):
            np.testing.assert_allclose(
                np.asarray(getattr(sums, field)), np.asarray(getattr(expected, field)), rtol=1e-12
            )


@pytest.mark.parametrize("connected", [False, True])
def test_pairwise_correlation_is_the_pooled_correlation_of_every_pair(connected):
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps()
    sums = cryospectra.BinnedTSC(grid, maximum_frequency=0.2)(maps)
    weight = lambda k: np.exp(-(k**2) / (2 * 0.1**2))  # noqa: E731
    table = np.asarray(cryospectra.pairwise_correlation(sums, weight, connected=connected))
    kw = {"connected": True, "minimum_connected_fraction": 0.0} if connected else {}
    expected = cryospectra.pair_matrix(
        cryospectra.pool_correlation(sums, weight, **kw), sums, diagonal=1.0
    )
    if connected:  # Gaussian maps: the default minimum connected share leaves pairs out
        table = np.asarray(
            cryospectra.pairwise_correlation(
                sums, weight, connected=True, minimum_connected_fraction=0.0
            )
        )
    np.testing.assert_allclose(table, np.asarray(expected), rtol=1e-12, equal_nan=True)
    assert (
        table.shape == (4, 4)
        and np.allclose(np.diag(table), 1.0)
        and np.allclose(table, table.T, equal_nan=True)
    )


def test_pooling_is_plain_by_default():
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps(n=2)
    sums = cryospectra.BinnedTSC(grid, maximum_frequency=0.2)(maps[0], maps[1])
    reached = np.asarray(sums.n_quadrilaterals) > 0
    x, y1, y2 = (
        np.where(reached, np.asarray(v), 0.0).sum() for v in (sums.cross, sums.self_1, sums.self_2)
    )
    assert float(cryospectra.pool_correlation(sums)) == pytest.approx(
        x / np.sqrt(y1 * y2), rel=1e-10
    )
    fsc_sums = cryospectra.BinnedFSC(grid)(maps[0], maps[1])
    with pytest.raises(ValueError, match="no disconnected part"):
        cryospectra.pairwise_correlation(fsc_sums, connected=True)


def test_multipole_fsc_monopole_is_the_fsc():
    grid, maps = cryospectra.FrequencyGrid((24, 24, 24)), _maps(n=3)
    basis = cryospectra.HarmonicBasis(max_l=2, max_L=2)
    sums = cryospectra.MultipoleFSC(grid, basis)(maps[0], maps[1])
    np.testing.assert_allclose(
        np.asarray(cryospectra.correlate_shells(sums)),
        np.asarray(cryospectra.fsc(maps[0], maps[1], grid)),
        rtol=1e-10,
        equal_nan=True,
    )
    stacked = cryospectra.MultipoleFSC(grid, basis)(maps)
    assert np.asarray(stacked.cross).shape[0] == 3  # every pair of three maps
