"""Power-spectrum multipoles: each shell's power and cross power resolved by direction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedPowerspectrum,
    HarmonicBasis,
    MultipolePowerspectrum,
    correlate_shells,
    estimate_polyspectrum,
)
from reference_multipoles import full_grid_shells
from test_rotations import _rotate_map_90


SHAPES = [(16, 16, 16), (32, 32)]
BASIS = HarmonicBasis(max_l=4, max_L=4)


def _inside(grid):
    """Shells inside the sphere inscribed in the frequency cube (upper edge at most Nyquist).
    Beyond it, shells are cut by the cube, and at Nyquist a wavevector is its own partner, so its
    direction is ambiguous: rotating multipoles are meaningful inside only."""
    return [s for s in range(grid.n_shells) if float(grid.shell_bins[s]) <= 0.5]


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    blob = np.zeros(shape)
    blob[(slice(2, 6),) * len(shape)] = 1.0  # an anisotropic feature: power depends on direction
    x1 = blob + 0.3 * rng.standard_normal(shape)
    return x1, x1 + 0.3 * rng.standard_normal(shape)


@pytest.mark.parametrize("shape", SHAPES)
def test_monopole_is_the_binned_power_spectrum(shape):
    x1, x2 = _maps(shape, 0)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    grid = cryospectra.FrequencyGrid(shape)
    multipoles = MultipolePowerspectrum(grid, BASIS)(r1, r2)
    binned = BinnedPowerspectrum(grid)(r1, r2)
    for name in ("cross", "self_1", "self_2"):
        np.testing.assert_allclose(
            getattr(multipoles, name)[:, 0], getattr(binned, name), rtol=1e-12
        )
    np.testing.assert_allclose(
        correlate_shells(multipoles), correlate_shells(binned), rtol=1e-12, equal_nan=True
    )
    np.testing.assert_allclose(
        estimate_polyspectrum(multipoles)[:, 0],
        estimate_polyspectrum(binned),
        rtol=1e-12,
        equal_nan=True,
    )


@pytest.mark.parametrize("shape", SHAPES)
def test_sums_are_the_full_grid_sums(shape):
    # every member of every pair p, -p on the full grid, with the real part for functions even
    # under inversion and the imaginary part for odd ones: checks the half-grid sum, derived
    x1, x2 = _maps(shape, 1)
    grid = cryospectra.FrequencyGrid(shape)
    sums = MultipolePowerspectrum(grid, BASIS)(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    shell, k = full_grid_shells(shape)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    norm = np.linalg.norm(k, axis=-1, keepdims=True)
    w = np.asarray(BASIS(np.where(norm > 0, k / np.where(norm > 0, norm, 1), 0.0)))
    odd = np.asarray(BASIS._inversion_odd(len(shape), 1))
    for s in _inside(grid):
        on = shell == s
        if not on.any():
            continue
        total = np.einsum("i,im->m", (f1 * np.conj(f2))[on], w[on])
        expected = np.where(odd, total.imag, total.real)
        np.testing.assert_allclose(
            sums.cross[s], expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max()
        )
        own = np.einsum("i,im->m", np.abs(f1[on]) ** 2, w[on])
        np.testing.assert_allclose(
            sums.self_1[s], np.where(odd, 0.0, own.real), atol=1e-9 * np.abs(own).max()
        )
        np.testing.assert_allclose(own.real[odd], 0.0, atol=1e-9 * np.abs(own).max())  # odd vanish


@pytest.mark.parametrize("shape", SHAPES)
def test_rotate_gives_the_sums_of_the_rotated_maps(shape):
    x1, x2 = _maps(shape, 2)
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipolePowerspectrum(grid, BASIS)
    before = estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    after = estimator(
        jnp.fft.rfftn(_rotate_map_90(x1, len(shape))), jnp.fft.rfftn(_rotate_map_90(x2, len(shape)))
    )
    if len(shape) == 3:
        rotation = jnp.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    else:
        rotation = jnp.asarray(np.pi / 2)
    rotated = cryospectra.rotate_multipoles(before, rotation)
    inside = _inside(grid)
    for name in ("cross", "self_1", "self_2"):
        expected = np.asarray(getattr(after, name))[inside]
        np.testing.assert_allclose(
            np.asarray(getattr(rotated, name))[inside],
            expected,
            rtol=1e-9,
            atol=1e-9 * np.abs(expected).max(),
        )
    assert not np.allclose(before.cross, after.cross)  # the anisotropic feature turned


@pytest.mark.parametrize("shape", SHAPES)
def test_isotropic_noise_gives_only_the_lattice_term(shape):
    # In the continuum, isotropic noise has no rotating power. On a grid, a shell's points carry
    # the lattice's symmetry (four-fold in 2D, cubic in 3D), so its own multipoles, sum over the
    # shell of w(p), are not all zero: the expected rotating power of white noise is its
    # monopole times the shell's multipoles relative to the shell's monopole. Measured here:
    # after removing that term, nothing remains.
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipolePowerspectrum(grid, BASIS)
    shell = _inside(grid)[-1]
    unit = estimator(jnp.ones(grid.rfftn_shape, jnp.complex128))  # the shell's own multipoles
    lattice = np.asarray(unit.self_1[shell, 1:]) / float(unit.self_1[shell, 0])
    rng = np.random.default_rng(3)
    values = []
    for _ in range(40):
        r = jnp.fft.rfftn(rng.standard_normal(shape))
        sums = estimator(r, r)
        values.append(np.asarray(sums.self_1[shell, 1:]) / float(sums.self_1[shell, 0]) - lattice)
    values = np.asarray(values)
    varying = np.std(values, axis=0) > 0  # odd degrees are identically zero
    z = values.mean(0)[varying] / (values.std(0)[varying] / np.sqrt(len(values)))
    assert np.all(np.abs(z) < 4.5), z
    assert np.max(np.abs(lattice)) > 1e-3  # the lattice term is real, not zero


def test_functions_and_errors():
    shape = (16, 16, 16)
    x1, x2 = _maps(shape, 4)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    grid = cryospectra.FrequencyGrid(shape)
    estimator = MultipolePowerspectrum(grid, BASIS)
    np.testing.assert_allclose(  # the normalized multipoles' monopole is the FSC
        estimate_polyspectrum(estimator(r1, r2), normalization="power")[..., 0],
        cryospectra.fsc(r1, r2, grid),
        rtol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        cryospectra.powerspectrum(r1, grid, basis=BASIS),
        estimate_polyspectrum(estimator(r1)),
        equal_nan=True,
    )
    stack = jnp.stack([r1, r2, r1 + r2])
    batched = cryospectra.powerspectrum(stack, grid, basis=BASIS)
    assert batched.shape == (3, grid.n_shells, len(estimator.multipole_names))
    np.testing.assert_allclose(batched[1], estimate_polyspectrum(estimator(r2)), equal_nan=True)
    assert estimator.multipole_names[:2] == ("l=(0,)", "l=(1,) L=1 m=-1")
    with pytest.raises(ValueError, match="must be equal"):
        MultipolePowerspectrum(grid, HarmonicBasis(max_l=2))
    with pytest.raises(ValueError, match="must be equal"):
        cryospectra.powerspectrum(r1, grid, basis=HarmonicBasis(max_l=2, max_L=1))


def test_transformations():
    shape = (16, 16, 16)
    x1, x2 = _maps(shape, 5)
    grid = cryospectra.FrequencyGrid(shape)

    def run(x):
        sums = MultipolePowerspectrum(grid, BASIS)(jnp.fft.rfftn(x), jnp.fft.rfftn(jnp.asarray(x2)))
        return estimate_polyspectrum(sums, normalization="power")

    eager = np.asarray(run(jnp.asarray(x1)))
    floor = 1e-12 * np.nanmax(np.abs(eager))  # entries at rounding level may differ in sign
    np.testing.assert_allclose(
        jax.jit(run)(jnp.asarray(x1)), eager, rtol=1e-10, atol=floor, equal_nan=True
    )

    def loss(x):
        values = run(x)
        return jnp.sum(jnp.where(jnp.isfinite(values), values, 0.0))

    assert np.all(np.isfinite(np.asarray(jax.grad(loss)(jnp.asarray(x1)))))
