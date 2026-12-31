"""Vectorizing over shells, configurations or pairs of inputs (`BatchSizes.shell` and
`BatchSizes.pair`) changes nothing."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BatchSizes, ExecutionOptions, HarmonicBasis


DEGREE_1 = HarmonicBasis(max_l=1)


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(111)
    volumes = [rng.standard_normal((20, 20, 20)) for _ in range(3)]
    images = [rng.standard_normal((32, 32)) for _ in range(2)]
    return [jnp.fft.rfftn(v) for v in volumes], [jnp.fft.rfftn(i) for i in images]


def _floats(sums):
    for name in sums.__dataclass_fields__:
        x = getattr(sums, name)
        if hasattr(x, "shape") and getattr(x, "dtype", None) is not None and x.dtype.kind in "fc":
            yield name, np.asarray(x)


def _same(a, b):
    """Equal to rounding: batching reorders floating-point operations. The absolute tolerance
    follows the largest sum, not each field's own: a field that vanishes by symmetry (the odd
    sums of real inputs) holds only rounding noise, which any reordering changes."""
    scale = max((np.nanmax(np.abs(x)) for _, x in _floats(a) if np.isfinite(x).any()), default=1.0)
    for name, x in _floats(a):
        y = np.asarray(getattr(b, name))
        np.testing.assert_allclose(
            x, y, rtol=1e-10, atol=1e-12 * scale, equal_nan=True, err_msg=name
        )


def test_batching_changes_nothing(inputs):
    (r1, r2, r3), (i1, i2) = inputs
    grid, grid_2d = cryospectra.FrequencyGrid((20, 20, 20)), cryospectra.FrequencyGrid((32, 32))
    quads = np.stack(grid.valid_shell_quadruplets(1))[:, :9]
    stack = jnp.stack([r1, r2, r3])
    cases = [
        (
            lambda b: cryospectra.BinnedTrispectrum(
                grid, [1, 2, 2], [2, 3, 2], parity="both", execution=b
            ),
            (r1, r2),
            {},
        ),
        (
            lambda b: cryospectra.BinnedTrispectrum(grid, *quads, parity="both", execution=b),
            (r1, r2),
            {},
        ),
        (
            lambda b: cryospectra.BinnedTrispectrum(
                grid, [1, 2], [2, 3], parity="both", execution=b
            ),
            (stack, None),
            {"pairs": (np.array([0, 0, 1]), np.array([1, 2, 2]))},
        ),
        (
            lambda b: cryospectra.MultipoleTrispectrum(
                grid, [1, 2], [2, 3], basis=DEGREE_1, execution=b
            ),
            (r1, r2),
            {},
        ),
        (
            lambda b: cryospectra.MultipoleTrispectrum(
                grid, [1, 1], [1, 2], [1, 1], basis=DEGREE_1, execution=b
            ),
            (r1, r2),
            {},
        ),
        (
            lambda b: cryospectra.MultipoleTrispectrum(
                grid_2d, [2, 3], [3, 3], [2, 3], basis=DEGREE_1, execution=b
            ),
            (i1, i2),
            {},
        ),
        (
            lambda b: cryospectra.BinnedBispectrum(
                grid, [1, 2, 2], [2, 2, 3], [2, 3, 4], execution=b
            ),
            (r1, r1, r2),
            {},
        ),
        (
            lambda b: cryospectra.MultipoleBispectrum(grid, [1, 2], [2, 3], execution=b),
            (r1, r1, r2),
            {},
        ),
    ]
    options = [
        ExecutionOptions(batch_sizes=BatchSizes(shell=4, pair=4)),
        ExecutionOptions(batch_sizes=BatchSizes(shell=1, pair=2)),  # nested loops, both batched
        ExecutionOptions(batch_sizes=BatchSizes(pair=2)),  # sizes that do not divide the counts
        ExecutionOptions(batch_sizes=BatchSizes(shell=3)),
    ]
    for make, args, kwargs in cases:
        reference = make(ExecutionOptions())(*args, **kwargs)
        for option in options:
            _same(reference, make(option)(*args, **kwargs))
