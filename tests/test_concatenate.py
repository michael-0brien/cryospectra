"""Joining results computed block by block."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedBispectrum, BinnedPowerspectrum, BinnedTrispectrum, concatenate_sums


SHAPE = (16, 16, 16)


@pytest.fixture(scope="module")
def blocks():
    rng = np.random.default_rng(9)
    stack = jnp.stack([jnp.fft.rfftn(rng.standard_normal(SHAPE) ** 2) for _ in range(4)])
    grid = cryospectra.FrequencyGrid(SHAPE)
    s1, s2 = grid.valid_shell_pairs(first_shell=1)
    return stack, grid, s1[:3], s2[:3]


@pytest.mark.parametrize("kind", ["power", "bispectrum", "trispectrum"])
def test_blocks_join_into_the_full_result(blocks, kind):
    stack, grid, s1, s2 = blocks
    estimator = {
        "power": BinnedPowerspectrum(grid),
        "bispectrum": BinnedBispectrum(grid, s1, s2, s2),
        "trispectrum": BinnedTrispectrum(grid, s1, s2),
    }[kind]
    ids = np.arange(10, 14)
    full = estimator(stack, None, pairs=np.triu_indices(4, 1), ids=(ids, ids))
    # the same pairs, as within block 0, within block 1, and between the two blocks
    a, b = stack[:2], stack[2:]
    parts = [
        estimator(a, None, pairs=(np.array([0]), np.array([1])), ids=(ids[:2], ids[:2])),
        estimator(b, None, pairs=(np.array([0]), np.array([1])), ids=(ids[2:], ids[2:])),
        estimator(
            a, b, pairs=(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])), ids=(ids[:2], ids[2:])
        ),
    ]
    joined = concatenate_sums(parts)
    order = [
        list(zip(np.asarray(joined.pair_1), np.asarray(joined.pair_2), strict=True)).index(p)
        for p in zip(np.asarray(full.pair_1), np.asarray(full.pair_2), strict=True)
    ]
    first = {"power": "cross", "bispectrum": "cross", "trispectrum": "cross"}[kind]
    np.testing.assert_allclose(
        np.asarray(getattr(joined, first))[order], getattr(full, first), rtol=1e-10, atol=1e-12
    )


def test_mismatched_configurations_are_rejected(blocks):
    stack, grid, s1, s2 = blocks
    one = BinnedTrispectrum(grid, s1, s2)(stack, None, pairs=(np.array([0]), np.array([1])))
    other = BinnedTrispectrum(grid, s1[:2] + 0, s2[:2] + 0)(
        stack, None, pairs=(np.array([0]), np.array([1]))
    )
    with pytest.raises(ValueError):
        concatenate_sums([one, other])
    with pytest.raises(ValueError, match="with `pairs`"):
        concatenate_sums([BinnedTrispectrum(grid, s1, s2)(stack[0], stack[1])])
