"""The TSC's diagonal: general sums sliced with `diagonal()` equal sums computed on it."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum, HarmonicBasis, MultipoleTrispectrum, correlate_shells


SHAPE = (16, 16, 16)
NAMES = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


@pytest.fixture(scope="module")
def maps():
    rng = np.random.default_rng(41)
    x1 = rng.standard_normal(SHAPE)
    return jnp.fft.rfftn(x1), jnp.fft.rfftn(0.6 * x1 + rng.standard_normal(SHAPE))


def _configurations(grid):
    q = np.stack(grid.valid_shell_quadruplets(1))
    return q[:, :12]  # diagonal and off-diagonal configurations


def test_binned_diagonal_matches_the_slice(maps):
    grid = cryospectra.FrequencyGrid(SHAPE)
    q = _configurations(grid)
    general = BinnedTrispectrum(grid, *q)(*maps).diagonal()
    on = (q[0] == q[2]) & (q[1] == q[3])
    direct = BinnedTrispectrum(grid, q[0][on], q[1][on])(*maps)
    assert general.shell_3 is None and general.cross.shape == direct.cross.shape
    for name in (*NAMES, "n_quadrilaterals", "n_disconnected"):
        np.testing.assert_allclose(
            getattr(general, name), getattr(direct, name), rtol=1e-12, atol=1e-14
        )
    np.testing.assert_allclose(correlate_shells(general), correlate_shells(direct), equal_nan=True)


def test_binned_diagonal_keeps_the_pair_axis(maps):
    grid = cryospectra.FrequencyGrid(SHAPE)
    q = _configurations(grid)
    stack = jnp.stack(maps)
    many = BinnedTrispectrum(grid, *q)(
        stack, None, pairs=(np.array([0, 0]), np.array([0, 1]))
    ).diagonal()
    on = (q[0] == q[2]) & (q[1] == q[3])
    single = BinnedTrispectrum(grid, q[0][on], q[1][on])(maps[0], maps[1])
    np.testing.assert_allclose(many.cross[1], single.cross, rtol=1e-10, atol=1e-14)


def test_multipole_diagonal_matches_the_slice(maps):
    grid = cryospectra.FrequencyGrid(SHAPE)
    q = _configurations(grid)[:, :6]
    general = MultipoleTrispectrum(grid, *q, basis=HarmonicBasis(max_l=1))(*maps).diagonal()
    on = (q[0] == q[2]) & (q[1] == q[3])
    direct = MultipoleTrispectrum(grid, q[0][on], q[1][on], basis=HarmonicBasis(max_l=1))(*maps)
    for name in NAMES:
        np.testing.assert_allclose(
            getattr(general, name), getattr(direct, name), rtol=1e-10, atol=1e-14
        )


def test_shell_correlations_need_the_diagonal(maps):
    # elsewhere the TSC is not 1 for identical maps nor symmetric: a cross-trispectrum instead
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = MultipoleTrispectrum(grid, 1, 2, 1, 3, basis=HarmonicBasis(max_l=1))(*maps)
    with pytest.raises(ValueError, match="only on the diagonal"):
        correlate_shells(sums, connected=True)
    assert np.all(np.isfinite(np.asarray(cryospectra.estimate_polyspectrum(sums))))
    swapped = MultipoleTrispectrum(grid, 1, 2, 2, 1, basis=HarmonicBasis(max_l=1))(*maps)
    # map 2's legs on map 1's shells in the other order: the same pair map, so the same TSC
    # (the monopole; the other multipoles weight leg 3's direction, which the swap changes)
    diagonal = MultipoleTrispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=1))(*maps)
    np.testing.assert_allclose(correlate_shells(swapped), correlate_shells(diagonal), rtol=1e-10)


def test_free_fourth_leg_has_no_diagonal(maps):
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = MultipoleTrispectrum(grid, 1, 1, 1, basis=HarmonicBasis(max_l=1))(*maps)
    with pytest.raises(ValueError, match="no diagonal"):
        sums.diagonal()
    with pytest.raises(ValueError, match="Give `shell_3` with `shell_4`"):
        MultipoleTrispectrum(grid, 1, 2, None, 3)
