"""Statistical calibration: the scatter of the estimators, not only their means."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedPowerspectrum,
    BinnedTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)
from fields import frequency_norms, gaussian_field, smooth_power
from reference_multipoles import full_grid_shells


pytestmark = pytest.mark.validation


def test_power_spectrum_variance():
    # each independent mode pair contributes |F|^2 / N ~ P Exp(1): Var = 2 sum P^2 / n^2
    shape, n_real = (16, 16, 16), 200
    power = smooth_power(0.15)
    grid = cryospectra.FrequencyGrid(shape)
    shell, _ = full_grid_shells(shape)
    p = power(frequency_norms(shape))
    rng = np.random.default_rng(91)
    samples = []
    for _ in range(n_real):
        r = jnp.fft.rfftn(gaussian_field(shape, power, rng))
        sums = BinnedPowerspectrum(grid)(r, r)
        samples.append(np.asarray(estimate_polyspectrum(sums)))
    n = np.asarray(sums.n_modes)
    predicted = np.array([2 * np.sum(p[shell == s] ** 2) for s in range(n.size)]) / n**2
    ratio = np.var(samples, axis=0, ddof=1)[2:-1] / predicted[2:-1]  # well-populated shells
    assert np.all(np.abs(ratio - 1) < 0.35), np.round(ratio, 2)
    assert abs(ratio.mean() - 1) < 0.08, ratio.mean()


def test_fsc_of_independent_noise_has_the_textbook_spread():
    # the FSC of two independent white-noise maps has standard deviation 1 / sqrt(n) per shell
    shape, n_real = (24, 24, 24), 150
    grid = cryospectra.FrequencyGrid(shape)
    rng = np.random.default_rng(92)
    values = []
    for _ in range(n_real):
        a, b = (jnp.fft.rfftn(rng.standard_normal(shape)) for _ in range(2))
        sums = BinnedPowerspectrum(grid)(a, b)
        values.append(np.asarray(correlate_shells(sums)))
    n = np.asarray(sums.n_modes)
    z = np.asarray(values)[:, 2:-1] * np.sqrt(n[2:-1])
    assert abs(z.std() - 1) < 0.06, z.std()
    assert abs(z.mean()) < 0.06, z.mean()


def test_tsc_of_independent_maps_matches_its_predicted_spread():
    # for independent maps, Var(S_12) = sum over the bin's wavevectors of |Q_1|^2 |Q_2|^2,
    # from the pair maps: the TSC's z-scores have unit spread
    shape, n_real, k1, k2 = (20, 20, 20), 60, 2, 3
    grid = cryospectra.FrequencyGrid(shape)
    shell, _ = full_grid_shells(shape)
    n_points = np.prod(shape)
    rng = np.random.default_rng(93)
    estimator = BinnedTrispectrum(grid, k1, k2)
    zs = []
    for _ in range(n_real):
        x1, x2 = rng.standard_normal(shape), rng.standard_normal(shape)
        tsc = np.asarray(correlate_shells(estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))))
        q = []
        for x in (x1, x2):
            f = np.fft.fftn(x)
            a, b = (np.fft.ifftn(f * (shell == k)) for k in (k1, k2))
            q.append(np.abs(n_points * np.fft.fftn(a * b)) ** 2)
        for bin_ in np.flatnonzero(np.isfinite(tsc)):
            on = shell == bin_
            std = np.sqrt(np.sum(q[0][on] * q[1][on]) / (np.sum(q[0][on]) * np.sum(q[1][on])))
            zs.append(tsc[bin_] / std)
    zs = np.asarray(zs)
    assert abs(zs.std() - 1) < 0.08, zs.std()
    assert abs(zs.mean()) < 0.08, zs.mean()


@pytest.mark.parametrize("parity", ["even", "odd"])
def test_null_pulls_are_unit_normal(parity):
    # Gaussian fields have no connected or parity-odd trispectrum: across every configuration
    # and bin, the pulls of the mean have mean 0 and spread 1 (Student-t with n - 1 dof)
    shape, n_real = (16, 16, 16), 40
    grid = cryospectra.FrequencyGrid(shape)
    quads = np.stack(grid.valid_shell_quadruplets(1))
    quads = quads[:, quads[0] != quads[1]]  # odd needs k1 != k2
    estimator = BinnedTrispectrum(grid, *quads, parity="both")
    power = smooth_power(0.2)
    rng = np.random.default_rng(94)
    samples = []
    for _ in range(n_real):
        r = jnp.fft.rfftn(gaussian_field(shape, power, rng))
        sums = estimator(r, r)
        samples.append(np.asarray(estimate_polyspectrum(sums, parity=parity)))
    samples = np.asarray(samples)
    informative = np.asarray(sums.n_quadrilaterals) > np.asarray(sums.n_disconnected)
    keep = informative & np.all(np.isfinite(samples), axis=0)
    mean, error = samples.mean(0)[keep], samples.std(0, ddof=1)[keep] / np.sqrt(n_real)
    pulls = mean / error
    expected_std = np.sqrt((n_real - 1) / (n_real - 3))
    assert pulls.size > 50
    assert abs(pulls.std() / expected_std - 1) < 0.2, (pulls.std(), pulls.size)
    assert abs(pulls.mean()) < 0.3, pulls.mean()
