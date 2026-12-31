"""The streaming engine: each pair of shells is visited once, whatever the number of third shells;
gradients are exact and their memory does not grow with the number of pairs of shells."""

import jax
import jax.numpy as jnp
import numpy as np

import cryospectra
from fft_counting import fft_count


jax.config.update("jax_enable_x64", True)


def _triangles(grid, top):
    s1, s2 = (np.asarray(s) for s in grid.valid_shell_pairs(2, include_equal=True))
    keep = s2 <= top
    triangles = [
        (a, b, c)
        for a, b in zip(s1[keep], s2[keep], strict=True)
        for c in range(2, top + 1)
        if abs(a - b) <= c <= a + b
    ]
    return tuple(np.array(x) for x in zip(*triangles, strict=True))


def test_binned_bispectrum_ffts_scale_with_pairs_of_shells_not_triangles():
    grid = cryospectra.FrequencyGrid((32, 32))
    k1, k2, k3 = _triangles(grid, 14)
    n_pairs = len(set(zip(k1.tolist(), k2.tolist(), strict=True)))
    estimator = cryospectra.BinnedBispectrum(grid, k1, k2, k3)
    r = jnp.fft.rfft2(jnp.asarray(np.random.default_rng(0).standard_normal((32, 32))))
    count = fft_count(lambda x: estimator(x).cross, r)
    assert len(k1) > 4 * n_pairs  # many third shells per pair, so the test can tell
    assert count == 6 * n_pairs  # per pair: the pair map (3 FFTs) and its paths (3)


def test_gradient_matches_finite_differences():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    estimator = cryospectra.BinnedBispectrum(grid, *_triangles(grid, 6))
    rng = np.random.default_rng(1)
    x, v = (jnp.asarray(rng.standard_normal((16, 16, 16))) for _ in range(2))

    def loss(m):
        sums = estimator(jnp.fft.rfftn(m))
        return jnp.sum(sums.cross) + 1e-3 * jnp.sum(sums.self_1)

    eps = 1e-5
    finite = (loss(x + eps * v) - loss(x - eps * v)) / (2 * eps)
    assert np.isclose(float(jnp.vdot(jax.grad(loss)(x), v)), float(finite), rtol=1e-6)


def test_gradient_memory_does_not_grow_with_pairs_of_shells():
    grid = cryospectra.FrequencyGrid((32, 32, 32))
    x = jnp.zeros((32, 32, 32), jnp.float32)
    temporaries = []
    for top in (6, 10):
        estimator = cryospectra.BinnedBispectrum(grid, *_triangles(grid, top))
        grad = jax.jit(jax.grad(lambda m, e=estimator: jnp.sum(e(jnp.fft.rfftn(m)).cross)))
        temporaries.append(grad.lower(x).compile().memory_analysis().temp_size_in_bytes)
    small, large = temporaries
    assert large < 1.5 * small  # several times more pairs of shells, about the same memory


def test_multipole_memory_does_not_grow_with_shells():
    """Each configuration builds its own shells' maps: memory does not hold every shell's."""
    grid = cryospectra.FrequencyGrid((32, 32, 32))
    r = jnp.zeros(grid.rfftn_shape, jnp.complex64)
    basis = cryospectra.HarmonicBasis(max_l=1)
    temporaries = []
    for top in (6, 12):
        s1, s2 = (np.asarray(s) for s in grid.valid_shell_pairs(2, include_equal=True))
        keep = s1 + s2 <= top
        estimator = cryospectra.MultipoleTrispectrum(grid, s1[keep], s2[keep], basis=basis)
        compiled = jax.jit(lambda x, e=estimator: e(x, x).cross).lower(r).compile()
        temporaries.append(compiled.memory_analysis().temp_size_in_bytes)
    small, large = temporaries
    assert large < 1.5 * small  # twice as many shells, about the same memory


def test_binned_trispectrum_memory_does_not_grow_with_shells():
    grid = cryospectra.FrequencyGrid((32, 32, 32))
    r = jnp.zeros(grid.rfftn_shape, jnp.complex64)
    temporaries = []
    for top in (6, 14):
        s1, s2 = (np.asarray(s) for s in grid.valid_shell_pairs(1, include_equal=True))
        keep = s1 + s2 <= top
        estimator = cryospectra.BinnedTrispectrum(grid, s1[keep], s2[keep])
        compiled = jax.jit(lambda x, e=estimator: e(x, x).cross).lower(r).compile()
        temporaries.append(compiled.memory_analysis().temp_size_in_bytes)
    small, large = temporaries
    assert large < 1.5 * small  # many more shells, about the same memory


def test_three_shell_ffts_do_not_grow_with_third_shells():
    """The three-shell cross sums: one FFT per pair of shells and harmonic pair, read for every
    third shell at once, so adding third shells adds almost no FFTs."""
    grid = cryospectra.FrequencyGrid((32, 32, 32))
    r = jnp.fft.rfftn(jnp.asarray(np.random.default_rng(5).standard_normal((32, 32, 32))))
    basis = cryospectra.HarmonicBasis(max_l=1)
    pairs = [(2, 3), (3, 3), (2, 4)]
    counts = []
    for thirds in ((2,), (2, 3, 4, 5)):
        rows = [(a, b, c) for a, b in pairs for c in thirds]
        k1, k2, k3 = (np.array(x) for x in zip(*rows, strict=True))
        estimator = cryospectra.MultipoleTrispectrum(grid, k1, k2, k3, basis=basis)
        counts.append(fft_count(lambda x, e=estimator: e(x, x).cross, r))
    one, four = counts
    # four times the configurations: only the three new shells' own terms are added (a few
    # FFTs each), nothing per configuration
    assert four - one <= 3 * 6
