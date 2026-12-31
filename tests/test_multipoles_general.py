"""Multipoles for every configuration: map 2 on other shells, swapped pairs, equal shells."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum, HarmonicBasis, MultipoleTrispectrum
from cryospectra._isotropic_basis import multipoles as multipoles_3d, multipoles_2d
from reference_multipoles import brute_force_multipoles_general


TERMS = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


def _engine(grid, x1, x2, configuration, **choice):
    # four shells: the same configurations as the binned TSC, resolved by shape
    return MultipoleTrispectrum(grid, *configuration, **choice)(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(shape)
    return x1, 0.6 * x1 + rng.standard_normal(shape)


def _compare(shape, configuration, basis, seed):
    x1, x2 = _maps(shape, seed)
    expected = brute_force_multipoles_general(x1, x2, configuration, basis)
    grid = cryospectra.FrequencyGrid(shape)
    sums = _engine(grid, x1, x2, configuration, basis=HarmonicBasis(max_l=2))
    n2 = np.prod(shape) ** 2
    # some multipoles vanish by symmetry: compare to round-off of the largest value
    scale = max(np.abs(v).max() for v in expected.values())
    for i, ch in enumerate(sums._labels):
        got = n2 * np.array([float(getattr(sums, name)[i]) for name in TERMS])
        np.testing.assert_allclose(
            got, expected[ch], rtol=1e-9, atol=1e-9 * scale, err_msg=str((configuration, ch))
        )


@pytest.mark.parametrize(
    "configuration",
    [
        pytest.param((1, 2, 1, 2), marks=pytest.mark.gpu),
        pytest.param((1, 2, 2, 1), marks=pytest.mark.gpu),
        (0, 1, 1, 2),
        (0, 0, 1, 1),
        pytest.param((1, 1, 1, 1), marks=pytest.mark.gpu),
    ],
)
def test_3d_configurations_match_brute_force(configuration):
    _compare((12, 12, 12), configuration, multipoles_3d(2), seed=21)


@pytest.mark.parametrize(
    "configuration", [(2, 3, 2, 3), (2, 3, 3, 2), (1, 2, 2, 3), (1, 1, 2, 2), (2, 2, 2, 2)]
)
def test_2d_configurations_match_brute_force(configuration):
    _compare((16, 16), configuration, multipoles_2d(2), seed=22)


@pytest.mark.parametrize("configuration", [(1, 2, 2, 1), (0, 1, 1, 2), (1, 1, 1, 1), (0, 0, 1, 1)])
def test_monopole_is_the_binned_sum_over_every_bin(configuration):
    shape = (12, 12, 12)
    x1, x2 = _maps(shape, seed=23)
    grid = cryospectra.FrequencyGrid(shape)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    binned = BinnedTrispectrum(grid, *configuration)(r1, r2).sum_wavevector_bins()
    monopole = _engine(grid, x1, x2, configuration)  # monopole first
    for name in TERMS:
        a, b = np.asarray(getattr(monopole, name))[..., 0], np.asarray(getattr(binned, name))
        np.testing.assert_allclose(
            a, b, rtol=1e-9, atol=1e-12 * max(abs(float(b)), 1.0), err_msg=name
        )


def test_gaussian_field_has_no_connected_multipoles_on_equal_shells():
    # every connected multipole of a Gaussian field averages to zero, equal shells included
    shape = (16, 16, 16)
    grid = cryospectra.FrequencyGrid(shape)
    rng = np.random.default_rng(24)
    estimator = MultipoleTrispectrum(grid, 2, 2, basis=HarmonicBasis(max_l=2))
    values = []
    for _ in range(30):
        r = jnp.fft.rfftn(rng.standard_normal(shape))
        sums = estimator(r, r)
        monopole_self = float(sums.self_1[0])
        values.append(np.asarray(sums.self_1 - sums.disconnected_1) / monopole_self)
    values = np.asarray(values)
    mean, error = values.mean(0), values.std(0) / np.sqrt(len(values))
    assert np.all(np.abs(mean) < 4 * error + 1e-3), (mean, error)
