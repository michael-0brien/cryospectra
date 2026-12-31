"""The trispectrum with one input per leg: it reduces to the two-input sums for (A, A, B, B),
and matches brute-force sums over every quadrilateral for any four inputs."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum
from reference_trispectrum import brute_four


FIELDS = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


def _maps(shape, n):
    rng = np.random.default_rng(1)
    return [rng.standard_normal(shape) ** 2 + 0.3 * rng.standard_normal(shape) for _ in range(n)]


def _close(a, b):
    a, b = np.nan_to_num(np.asarray(a)), np.nan_to_num(np.asarray(b))
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * max(np.abs(b).max(), 1.0))


@pytest.mark.parametrize("shape", [(24, 24), (20, 20, 20)])
@pytest.mark.parametrize(
    "config", [(2, 3, None, None), (3, 3, None, None), (2, 3, 3, 2), (2, 4, 3, 3), (3, 3, 3, 3)]
)
def test_reduces_to_two_inputs(shape, config):
    a, b = (jnp.fft.rfftn(x) for x in _maps(shape, 2))
    grid = cryospectra.FrequencyGrid(shape)
    estimator = BinnedTrispectrum(grid, *config[:2], *(() if config[2] is None else config[2:]))
    two, four = estimator(a, b), estimator(a, a, b, b)
    for name in FIELDS + ("n_quadrilaterals", "n_disconnected"):
        _close(getattr(four, name), getattr(two, name))


def test_one_input_fills_every_leg():
    (a,) = (jnp.fft.rfftn(x) for x in _maps((16, 16), 1))
    estimator = BinnedTrispectrum(cryospectra.FrequencyGrid((16, 16)), 2, 3)
    one, four = estimator(a), estimator(a, a, a, a)
    for name in FIELDS:
        _close(getattr(one, name), getattr(four, name))


@pytest.mark.parametrize(
    "config", [(2, 3, 2, 3), (2, 3, 3, 2), (3, 3, 3, 3), (3, 3, 2, 4), (2, 4, 3, 3)]
)
def test_matches_brute_force(config):
    shape = (24, 24)
    xs = _maps(shape, 4)
    grid = cryospectra.FrequencyGrid(shape)
    sums = BinnedTrispectrum(grid, *config)(*(jnp.fft.rfftn(x) for x in xs))
    n = float(np.prod(shape))
    cases = {
        ("cross", "disconnected_cross"): (xs, config),
        ("self_1", "disconnected_1"): ((xs[0], xs[1], xs[0], xs[1]), (*config[:2], *config[:2])),
        ("self_2", "disconnected_2"): ((xs[2], xs[3], xs[2], xs[3]), (*config[2:], *config[2:])),
    }
    for (total_name, part_name), (maps, shells) in cases.items():
        total, part = brute_four(maps, grid, *shells)
        _close(getattr(sums, total_name), total / n**2)
        _close(getattr(sums, part_name), part / n**2)


def test_rejects_three_inputs_and_pairs():
    a = jnp.fft.rfftn(_maps((16, 16), 1)[0])
    estimator = BinnedTrispectrum(cryospectra.FrequencyGrid((16, 16)), 2, 3)
    with pytest.raises(ValueError, match="one input, two, or four"):
        estimator(a, a, a)
    with pytest.raises(ValueError, match="one call at a time"):
        estimator(jnp.stack([a, a]), jnp.stack([a, a]), a, a, pairs=(np.array([0]), np.array([1])))
