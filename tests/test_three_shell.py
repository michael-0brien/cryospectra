"""The general multipole form, as in ENCORE: three shells, map 2's second leg free."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum, HarmonicBasis, MultipoleTrispectrum, correlate_shells
from cryospectra._isotropic_basis import multipoles as multipoles_3d
from reference_multipoles import brute_force_three_shell


DEGREE_2 = HarmonicBasis(max_l=2)


SHAPE = (12, 12, 12)


def _maps(seed):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(SHAPE)
    return x1, 0.6 * x1 + rng.standard_normal(SHAPE)


@pytest.mark.parametrize("shells", [(0, 1, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1)])
def test_three_shell_form_matches_brute_force(shells):
    x1, x2 = _maps(31)
    basis = multipoles_3d(2)
    expected, self_terms = brute_force_three_shell(x1, x2, *shells, basis)
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = MultipoleTrispectrum(grid, *shells, basis=DEGREE_2)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    n2 = np.prod(SHAPE) ** 2
    scale = max(np.abs(v).max() for v in expected.values())
    for i, ch in enumerate(sums._labels):
        got = n2 * np.array([float(sums.cross[i]), float(sums.disconnected_cross[i])])
        np.testing.assert_allclose(got, expected[ch], rtol=1e-9, atol=1e-9 * scale, err_msg=str(ch))
    mono = sums._labels.index((0, 0, 0))
    got_self = n2 * np.array(
        [
            float(sums.self_1[mono]),
            float(sums.self_2[mono]),
            float(sums.disconnected_1[mono]),
            float(sums.disconnected_2[mono]),
        ]
    )
    np.testing.assert_allclose(
        got_self, self_terms, rtol=1e-9, atol=1e-9 * np.abs(self_terms).max()
    )


def test_three_shell_sums_are_spectra_and_other_self_multipoles_are_undefined():
    # the fourth leg is free, so map 2's pair map is not on map 1's shells: no shell correlation
    x1, x2 = _maps(32)
    grid = cryospectra.FrequencyGrid(SHAPE)
    sums = MultipoleTrispectrum(grid, 0, 1, 0, basis=DEGREE_2)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    mono = sums._labels.index((0, 0, 0))
    with pytest.raises(ValueError, match="only on the diagonal"):
        correlate_shells(sums)
    assert np.all(np.isfinite(np.asarray(cryospectra.estimate_polyspectrum(sums))))
    others = np.delete(np.asarray(sums.self_2), mono)
    assert np.all(np.isnan(others))


def test_gaussian_field_has_no_connected_three_shell_multipoles():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    rng = np.random.default_rng(33)
    estimator = MultipoleTrispectrum(grid, 1, 1, 1, basis=DEGREE_2)
    values = []
    for _ in range(30):
        r = jnp.fft.rfftn(rng.standard_normal((16, 16, 16)))
        sums = estimator(r, r)
        mono = sums._labels.index((0, 0, 0))
        values.append(np.asarray(sums.cross - sums.disconnected_cross) / float(sums.self_1[mono]))
    values = np.asarray(values)
    mean, error = values.mean(0), values.std(0) / np.sqrt(len(values))
    assert np.all(np.abs(mean) < 4 * error + 1e-3), (mean, error)


def test_guard_rails():
    grid = cryospectra.FrequencyGrid(SHAPE)
    r = jnp.fft.rfftn(np.random.default_rng(34).standard_normal(SHAPE))
    with pytest.raises(ValueError, match="Nyquist"):
        MultipoleTrispectrum(grid, 1, 2, 2)(r, r)
    with pytest.raises(ValueError, match="map 2's two shells"):
        BinnedTrispectrum(grid, 0, 1, 0)


@pytest.mark.parametrize("shells", [(1, 2, 1), (2, 1, 1), (2, 2, 2), (1, 1, 3), (2, 3, 2)])
def test_three_shell_form_matches_brute_force_in_2d(shells):
    shape = (24, 24)
    rng = np.random.default_rng(36)
    x1 = rng.standard_normal(shape)
    x2 = 0.6 * x1 + rng.standard_normal(shape)
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipoleTrispectrum(grid, *shells, basis=DEGREE_2)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    expected, self_terms = brute_force_three_shell(x1, x2, *shells, list(sums._labels))
    n2 = np.prod(shape) ** 2
    scale = max(np.abs(v).max() for v in expected.values())
    for i, ch in enumerate(sums._labels):
        got = n2 * np.array([float(sums.cross[i]), float(sums.disconnected_cross[i])])
        np.testing.assert_allclose(got, expected[ch], rtol=1e-9, atol=1e-9 * scale, err_msg=str(ch))
    mono = sums._labels.index((0, 0, 0, "cos"))
    got_self = n2 * np.array(
        [
            float(sums.self_1[mono]),
            float(sums.self_2[mono]),
            float(sums.disconnected_1[mono]),
            float(sums.disconnected_2[mono]),
        ]
    )
    np.testing.assert_allclose(
        got_self, self_terms, rtol=1e-9, atol=1e-9 * np.abs(self_terms).max()
    )


def test_gaussian_images_have_no_connected_three_shell_multipoles():
    grid = cryospectra.FrequencyGrid((32, 32))
    rng = np.random.default_rng(37)
    estimator = MultipoleTrispectrum(grid, 2, 2, 2, basis=DEGREE_2)
    values = []
    for _ in range(30):
        r = jnp.fft.rfftn(rng.standard_normal((32, 32)))
        sums = estimator(r, r)
        mono = sums._labels.index((0, 0, 0, "cos"))
        values.append(np.asarray(sums.cross - sums.disconnected_cross) / float(sums.self_1[mono]))
    values = np.asarray(values)
    mean, error = values.mean(0), values.std(0) / np.sqrt(len(values))
    assert np.all(np.abs(mean) < 4 * error + 1e-3), (mean, error)
