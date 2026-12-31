"""Pooled correlations, and pair results as square tables: one weighted correlation per pair of
inputs, for the FSC and TSC."""

import jax.numpy as jnp
import numpy as np
import pytest

import _legacy as legacy
import cryospectra
from cryospectra import (
    BinnedPowerspectrum,
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleTrispectrum,
    correlate_shells,
    pair_matrix,
    pool_correlation,
)


def _blobs(shape, centres, width=1.3):
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).astype(float)
    volume = np.zeros(shape)
    for c in centres:
        volume += np.exp(-np.sum((grid - c) ** 2, -1) / (2 * width**2))
    return volume


SHAPE = (40, 40, 40)


@pytest.fixture(scope="module")
def maps():
    rng = np.random.default_rng(0)
    base = rng.uniform(13, 27, (60, 3))
    moved = base.copy()
    moved[base[:, 0] > 21] += [0, 1.5, 0]  # one part shifted
    partner = rng.uniform(4, 10, (25, 3)) + [0, 26, 0]  # a separate piece added
    volumes = {
        "base": _blobs(SHAPE, base),
        "moved": _blobs(SHAPE, moved),
        "added": _blobs(SHAPE, np.vstack([base, partner])),
    }
    sd = volumes["base"].std()

    def noisy(volume, seed):
        noise = 0.3 * sd * np.random.default_rng(seed).standard_normal(SHAPE)
        return jnp.fft.rfftn(volume + noise)

    out = {name: noisy(v, seed) for seed, (name, v) in enumerate(volumes.items())}
    out["base again"] = noisy(volumes["base"], 10)
    return out


def _coarse(k):
    # emphasizes comparisons over about 20 voxels and longer
    return jnp.exp(-(k**2) / (2 * 0.05**2))


def _tsc(maps, a, b, weight):
    grid = cryospectra.FrequencyGrid(SHAPE)
    shell_1, shell_2 = grid.valid_shell_pairs(first_shell=1)
    return float(
        pool_correlation(
            BinnedTrispectrum(grid, shell_1, shell_2)(maps[a], maps[b]), weight, connected=True
        )
    )


# --- The TSC -------------------------------------------------------------------------------


def test_tsc_matches_its_definition(maps):
    radial = legacy.make_radial_frequencies(SHAPE)
    s1, s2 = legacy.make_valid_shell_pairs(maps["base"].shape, first_shell=1)
    r = legacy.compute_4fsc(maps["base"], maps["moved"], radial, s1, s2, real_shape=SHAPE)
    rho = float(pool_correlation(r, _coarse, connected=True, minimum_connected_fraction=0.0))
    bins = np.asarray(r.wavevector_bins)
    w = np.asarray(_coarse(bins - 0.5 * (bins[1] - bins[0])))
    ok = np.asarray(r.n_quadrilaterals) > 0
    wsum = lambda a: np.sum(np.where(ok, w * np.asarray(a), 0.0), axis=-1)  # noqa: E731
    x, y1, y2 = (
        wsum(r.cross - r.disconnected_cross),
        wsum(r.self_1 - r.disconnected_1),
        wsum(r.self_2 - r.disconnected_2),
    )
    use = (y1 > 0) & (y2 > 0)
    assert rho == pytest.approx(x[use].sum() / np.sqrt(y1[use].sum() * y2[use].sum()), rel=1e-4)


def test_same_structure_is_close(maps):
    assert _tsc(maps, "base", "base again", None) > 0.995
    assert _tsc(maps, "base", "base again", _coarse) > 0.995


def test_coarse_weights_favour_added_over_moved_material(maps):
    # compared at every scale, both changes are clearly visible
    assert _tsc(maps, "base", "moved", None) < 0.995
    assert _tsc(maps, "base", "added", None) < 0.995

    # weighted toward coarse scales, the shift nearly vanishes while the added piece remains
    def change(name, weight):
        return 1 - _tsc(maps, "base", name, weight)

    moved = change("moved", _coarse) / change("moved", None)
    added = change("added", _coarse) / change("added", None)
    assert added > 4 * moved


def test_cutoff_weights(maps):
    # zero weight on some bins: pairs of shells left with nothing to sum drop out
    cutoff = lambda k: (k <= 0.1).astype(float)  # noqa: E731
    same = _tsc(maps, "base", "base again", cutoff)
    added = _tsc(maps, "base", "added", cutoff)
    assert np.isfinite(same) and same > 0.995 > added


# --- The FSC -----------------------------------------------------------------------------


def test_fsc_matches_its_definition_and_one_shell_is_the_fsc(maps):
    grid = cryospectra.FrequencyGrid(SHAPE, grid_spacing=1.5)
    sums = BinnedPowerspectrum(grid)(maps["base"], maps["moved"])
    centres = np.asarray(sums.shell_centres)
    w = np.asarray(_coarse(centres))
    ok = np.asarray(sums.n_modes) > 0
    x, y1, y2 = (
        np.sum(np.where(ok, w * np.asarray(v), 0.0)) for v in (sums.cross, sums.self_1, sums.self_2)
    )
    assert float(pool_correlation(sums, _coarse)) == pytest.approx(x / np.sqrt(y1 * y2), rel=1e-12)
    k = 7  # a weight on one shell alone gives that shell's FSC
    one = float(pool_correlation(sums, lambda c: (c == centres[k]).astype(float)))
    assert one == pytest.approx(float(correlate_shells(sums)[k]), rel=1e-12)


# --- Pair tables ---------------------------------------------------------------------------


def test_pair_matrix_matches_single_pairs():
    rng = np.random.default_rng(3)
    centres = [rng.uniform(13, 27, (40, 3)) for _ in range(4)]
    rffts = jnp.stack(
        [jnp.fft.rfftn(_blobs(SHAPE, c) + 0.2 * rng.standard_normal(SHAPE)) for c in centres]
    )
    grid = cryospectra.FrequencyGrid(SHAPE)
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    sums = BinnedTrispectrum(grid, s1, s2)(rffts, None, pairs=np.triu_indices(4, 1))
    for weight in (None, _coarse):
        rho = pool_correlation(sums, weight, connected=True)
        assert rho.shape == (6,)  # one per pair of inputs
        table = np.asarray(pair_matrix(rho, sums, diagonal=1.0))
        np.testing.assert_allclose(np.diag(table), 1.0)
        for i, j in zip(*np.triu_indices(4, 1), strict=True):
            single = pool_correlation(
                BinnedTrispectrum(grid, s1, s2)(rffts[i], rffts[j]), weight, connected=True
            )
            np.testing.assert_allclose(table[i, j], single, rtol=1e-5)
            np.testing.assert_allclose(table[j, i], single, rtol=1e-5)  # one order fills both


def test_pair_matrix_rules():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    rng = np.random.default_rng(4)
    stack = jnp.stack([jnp.fft.rfftn(rng.standard_normal((16, 16, 16))) for _ in range(4)])
    sums = BinnedPowerspectrum(grid)(stack, None, pairs=(np.array([0, 2]), np.array([1, 3])))
    table = np.asarray(pair_matrix(np.array([0.5, 0.7]), sums))
    assert table.shape == (4, 4) and np.isnan(np.diag(table)).all()  # nan unless given
    assert table[0, 1] == table[1, 0] == 0.5 and table[2, 3] == table[3, 2] == 0.7
    assert np.isnan(table[0, 2])  # never computed
    with pytest.raises(ValueError, match="one value per pair"):
        pair_matrix(np.array([0.5]), sums)
    with pytest.raises(ValueError, match="with `pairs`"):
        pair_matrix(np.array([0.5]), BinnedPowerspectrum(grid)(stack[0], stack[1]))


def test_errors():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    r = jnp.fft.rfftn(np.random.default_rng(5).standard_normal((16, 16, 16)))
    with pytest.raises(ValueError, match="connected TSC only"):
        pool_correlation(BinnedPowerspectrum(grid)(r, r), minimum_connected_fraction=0.1)
    with pytest.raises(TypeError, match="cannot be pooled"):
        pool_correlation(MultipoleTrispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=1))(r, r))
