"""Building each leg's harmonics a batch at a time (`BatchSizes.harmonic`) changes nothing but
memory and the number of inverse FFTs: results and gradients are those of building them all."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra


jax.config.update("jax_enable_x64", True)
FIELDS = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


def _maps(shape, seed=0):
    rng = np.random.default_rng(seed)
    axes = tuple(range(1, len(shape) + 1))
    return jnp.fft.rfftn(jnp.asarray(rng.standard_normal((2, *shape))), axes=axes)


@pytest.mark.parametrize(
    "shape, shells, basis",
    [
        ((20, 20, 20), ([2, 3], [3, 3]), cryospectra.HarmonicBasis(max_l=2)),  # 3D, diagonal
        (
            (32, 32, 32),
            ([2, 2], [2, 3], [2, 2]),
            cryospectra.HarmonicBasis(max_l=1),
        ),  # 3D, three-shell
        ((32, 32), ([3, 4], [4, 5]), cryospectra.HarmonicBasis(max_l=3, max_L=3)),  # 2D, diagonal
        ((32, 32), ([3, 3], [3, 4], [3, 3]), cryospectra.HarmonicBasis(max_l=2)),  # 2D, three-shell
    ],
)
def test_grouping_harmonics_changes_nothing(shape, shells, basis):
    grid = cryospectra.FrequencyGrid(shape)
    a, b = _maps(shape)
    reference = cryospectra.MultipoleTrispectrum(grid, *shells, basis=basis)(a, b)
    for size in (1, 2, 3, 100):  # including sizes that do not divide the number of harmonics
        grouped = cryospectra.MultipoleTrispectrum(
            grid,
            *shells,
            basis=basis,
            execution=cryospectra.ExecutionOptions(
                batch_sizes=cryospectra.BatchSizes(harmonic=size)
            ),
        )(a, b)
        for name in FIELDS:
            expected, actual = (
                np.asarray(getattr(reference, name)),
                np.asarray(getattr(grouped, name)),
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-10,
                atol=1e-12 * np.nanmax(np.abs(expected)),
                equal_nan=True,
            )


def test_grouped_gradient_matches_finite_differences():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    estimator = cryospectra.MultipoleTrispectrum(
        grid,
        [1, 2],
        [2, 2],
        basis=cryospectra.HarmonicBasis(max_l=1),
        execution=cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(harmonic=2)),
    )
    rng = np.random.default_rng(3)
    x, v = (jnp.asarray(rng.standard_normal((16, 16, 16))) for _ in range(2))

    def loss(m):
        r = jnp.fft.rfftn(m)
        return jnp.sum(estimator(r, r).cross)

    eps = 1e-5
    finite = (loss(x + eps * v) - loss(x - eps * v)) / (2 * eps)
    assert np.isclose(float(jnp.vdot(jax.grad(loss)(x), v)), float(finite), rtol=1e-6)


def test_harmonic_batch_size_is_positive():
    with pytest.raises(ValueError, match="positive integer"):
        cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(harmonic=0))


@pytest.mark.parametrize(
    "shape, shells",
    [((20, 20, 20), ([2, 3], [3, 3])), ((32, 32), ([3, 4], [4, 5]))],
)
def test_contraction_limit_changes_nothing(shape, shells):
    """A tiny `max_contraction_elements` splits the contraction into many blocks of grid
    points: the sums are those of the default."""
    grid, basis = cryospectra.FrequencyGrid(shape), cryospectra.HarmonicBasis(max_l=2)
    a, b = _maps(shape)
    reference = cryospectra.MultipoleTrispectrum(grid, *shells, basis=basis)(a, b)
    tiny = cryospectra.ExecutionOptions(
        kernels=cryospectra.XLAKernels(max_contraction_elements=4096)
    )
    blocked = cryospectra.MultipoleTrispectrum(grid, *shells, basis=basis, execution=tiny)(a, b)
    for name in FIELDS:
        expected = np.asarray(getattr(reference, name))
        np.testing.assert_allclose(
            np.asarray(getattr(blocked, name)),
            expected,
            rtol=1e-10,
            atol=1e-12 * np.nanmax(np.abs(expected)),
            equal_nan=True,
        )


def test_grouping_harmonics_saves_memory():
    grid = cryospectra.FrequencyGrid((48, 48, 48))
    r = jnp.zeros(grid.rfftn_shape, jnp.complex64)
    temporaries = {}
    for size in (None, 3):
        estimator = cryospectra.MultipoleTrispectrum(
            grid,
            [2, 3],
            [3, 4],
            basis=cryospectra.HarmonicBasis(max_l=2),
            execution=cryospectra.ExecutionOptions(
                batch_sizes=cryospectra.BatchSizes(harmonic=size)
            ),
        )
        compiled = jax.jit(lambda x, e=estimator: e(x, x).cross).lower(r).compile()
        temporaries[size] = compiled.memory_analysis().temp_size_in_bytes
    assert temporaries[3] < 0.6 * temporaries[None]  # 9 harmonics per leg, built 3 at a time


ROTATING = cryospectra.HarmonicBasis(max_l=2, max_L=2)


@pytest.mark.parametrize(
    "shape, shells", [((20, 20, 20), ([2, 3], [3, 3])), ((32, 32), ([3, 4], [4, 5]))]
)
def test_bispectrum_grouping_changes_nothing(shape, shells):
    grid = cryospectra.FrequencyGrid(shape)
    a, b = _maps(shape)
    reference = cryospectra.MultipoleBispectrum(grid, *shells, basis=ROTATING)(a, a, b)
    for size in (1, 2, 3, 100):
        grouped = cryospectra.MultipoleBispectrum(
            grid,
            *shells,
            basis=ROTATING,
            execution=cryospectra.ExecutionOptions(
                batch_sizes=cryospectra.BatchSizes(harmonic=size)
            ),
        )(a, a, b)
        for name in ("cross", "self_1", "self_2"):
            expected = np.asarray(getattr(reference, name))
            np.testing.assert_allclose(
                np.asarray(getattr(grouped, name)),
                expected,
                rtol=1e-10,
                atol=1e-12 * np.nanmax(np.abs(expected)),
                equal_nan=True,
            )


def test_bispectrum_grouped_gradient_matches_finite_differences():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    estimator = cryospectra.MultipoleBispectrum(
        grid,
        [1, 2],
        [2, 2],
        basis=ROTATING,
        execution=cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(harmonic=2)),
    )
    rng = np.random.default_rng(4)
    x, v = (jnp.asarray(rng.standard_normal((16, 16, 16))) for _ in range(2))

    def loss(m):
        r = jnp.fft.rfftn(m)
        return jnp.sum(estimator(r, r, r).cross)

    eps = 1e-5
    finite = (loss(x + eps * v) - loss(x - eps * v)) / (2 * eps)
    assert np.isclose(float(jnp.vdot(jax.grad(loss)(x), v)), float(finite), rtol=1e-6)


def test_bispectrum_grouping_saves_memory():
    grid = cryospectra.FrequencyGrid((48, 48, 48))
    r = jnp.zeros(grid.rfftn_shape, jnp.complex64)
    temporaries = {}
    for size in (None, 3):
        estimator = cryospectra.MultipoleBispectrum(
            grid,
            [2, 3],
            [3, 4],
            basis=cryospectra.HarmonicBasis(max_l=4, max_L=4),
            execution=cryospectra.ExecutionOptions(
                batch_sizes=cryospectra.BatchSizes(harmonic=size)
            ),
        )
        compiled = jax.jit(lambda x, e=estimator: e(x, x, x).cross).lower(r).compile()
        temporaries[size] = compiled.memory_analysis().temp_size_in_bytes
    assert temporaries[3] < 0.6 * temporaries[None]
