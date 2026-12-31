"""The parity-odd binned trispectrum: quadrilaterals weighted by the triple product of their
legs' directions (in 2D, the cross product of map 1's legs)."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleTrispectrum,
    concatenate_sums,
    estimate_polyspectrum,
)
from reference_multipoles import full_grid_shells


def _odd(sums, connected=False, minimum_connected_fraction=0.0):
    """The parity-odd trispectrum normalized by power: a normalized polyspectrum, not a shell
    correlation. Every value is kept (no minimum connected share), as these tests check the
    formula itself."""
    return estimate_polyspectrum(
        sums,
        normalization="power",
        connected=connected,
        parity="odd",
        minimum_connected_fraction=minimum_connected_fraction,
    )


def brute_force_odd(x1, x2, configuration, n_bins):
    """The weighted sum over quadrilaterals, per |K| bin, from the full FFT grid."""
    k1, k2, k3, k4 = configuration
    shape = x1.shape
    n_dims = len(shape)
    shell, k = full_grid_shells(shape)
    norm = np.linalg.norm(k, axis=-1)
    unit = k / np.where(norm > 0, norm, 1.0)[..., None]
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)

    def to_index(v):
        return tuple(int(round(c * n)) % n for c, n in zip(v[::-1], shape, strict=True))

    on = {s: [tuple(i) for i in np.argwhere(shell == s)] for s in {k1, k2, k3, k4}}
    out = np.zeros(n_bins, complex)
    for a in on[k1]:
        for b in on[k2]:
            K = k[a] + k[b]
            Ki = to_index(K)
            if not 0 <= shell[Ki] < n_bins:
                continue
            pair = f1[a] * f1[b]
            for c in on[k3]:
                d = to_index(K - k[c])
                if shell[d] != k4:
                    continue
                if n_dims == 3:
                    weight = np.dot(unit[a], np.cross(unit[b], unit[c]))
                else:
                    weight = unit[a][0] * unit[b][1] - unit[a][1] * unit[b][0]
                out[shell[Ki]] += pair * np.conj(f2[c]) * np.conj(f2[d]) * weight
    return out


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(shape)
    return x1, 0.6 * x1 + rng.standard_normal(shape)


@pytest.mark.parametrize(
    "shape, configuration",
    [
        ((12, 12, 12), (1, 2, 1, 2)),
        ((12, 12, 12), (1, 2, 2, 1)),
        ((12, 12, 12), (1, 1, 1, 1)),
        ((12, 12, 12), (0, 2, 1, 1)),
        ((24, 24), (2, 3, 2, 3)),
        ((24, 24), (3, 3, 3, 3)),
        ((24, 24), (2, 4, 3, 3)),
    ],
)
def test_odd_sums_match_brute_force(shape, configuration):
    x1, x2 = _maps(shape, 51)
    grid = cryospectra.FrequencyGrid(shape)
    sums = BinnedTrispectrum(grid, *configuration, parity="both")(
        jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    )
    assert sums.odd_cross is not None
    n2 = np.prod(shape) ** 2
    expected = brute_force_odd(x1, x2, configuration, sums.cross.shape[-1])
    # 3D: a mirror pair contributes z w - z* w, so the sum is imaginary; 2D: reversing every
    # leg is a rotation, so the weight keeps its sign and the sum is real
    if len(shape) == 3:
        odd_part, other = expected.imag, expected.real
    else:
        odd_part, other = expected.real, expected.imag
    if configuration[0] == configuration[1]:
        # swapping p1 and p2 reverses the weight but not F1(p1) F1(p2): with both legs on one
        # shell, every quadrilateral cancels its swapped partner
        even_scale = n2 * np.abs(np.asarray(sums.cross)).max()
        assert np.abs(expected).max() < 1e-9 * even_scale
        assert n2 * np.abs(np.asarray(sums.odd_cross)).max() < 1e-9 * even_scale
        return
    scale = np.abs(odd_part).max()
    assert scale > 0
    np.testing.assert_allclose(
        n2 * np.asarray(sums.odd_cross), odd_part, rtol=1e-9, atol=1e-9 * scale
    )
    np.testing.assert_allclose(other, 0.0, atol=1e-9 * scale)


@pytest.mark.parametrize(
    "shape, configuration", [((16, 16, 16), (1, 2, 1, 2)), ((24, 24), (2, 3, 2, 3))]
)
def test_mirror_images_flip_only_the_odd_part(shape, configuration):
    x1, x2 = _maps(shape, 52)

    def mirror(x):
        return np.roll(x[..., ::-1], 1, axis=-1)  # x -> -x on the periodic grid

    grid = cryospectra.FrequencyGrid(shape)
    estimator = BinnedTrispectrum(grid, *configuration, parity="both")
    a = estimator(jnp.fft.rfftn(x1), jnp.fft.rfftn(x2))
    b = estimator(jnp.fft.rfftn(mirror(x1)), jnp.fft.rfftn(mirror(x2)))
    np.testing.assert_allclose(b.odd_cross, -a.odd_cross, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(b.cross, a.cross, rtol=1e-8, atol=1e-12)
    # one map's own parity-odd trispectrum: its hand, which a mirror image reverses
    own = estimator(*(jnp.fft.rfftn(x1),) * 2)
    own_mirror = estimator(*(jnp.fft.rfftn(mirror(x1)),) * 2)
    np.testing.assert_allclose(
        _odd(own_mirror),
        -_odd(own),
        rtol=1e-8,
        atol=1e-12,
        equal_nan=True,
    )


def test_achiral_maps_have_no_odd_part():
    rng = np.random.default_rng(53)
    x = rng.standard_normal((16, 16, 16))
    inverted = np.roll(x[::-1, ::-1, ::-1], 1, axis=(0, 1, 2))
    symmetric = x + inverted  # symmetric under inversion: no hand in 3D
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    sums = BinnedTrispectrum(grid, 1, 2, parity="both")(*(jnp.fft.rfftn(symmetric),) * 2)
    assert np.abs(np.asarray(sums.odd_cross)).max() < 1e-10 * np.abs(np.asarray(sums.cross)).max()
    y = rng.standard_normal((24, 24))
    mirrored = y + np.roll(y[:, ::-1], 1, axis=1)  # symmetric under a 2D mirror
    grid_2d = cryospectra.FrequencyGrid((24, 24))
    sums_2d = BinnedTrispectrum(grid_2d, 2, 3, parity="both")(*(jnp.fft.rfftn(mirrored),) * 2)
    assert (
        np.abs(np.asarray(sums_2d.odd_cross)).max()
        < 1e-10 * np.abs(np.asarray(sums_2d.cross)).max()
    )


def test_summed_over_bins_it_is_the_111_multipole():
    # p1 . (p2 x p3) is proportional to the (1, 1, 1) basis function: the same constant for
    # any maps and any configuration
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    ratios = []
    for seed, (k1, k2) in ((54, (1, 2)), (55, (2, 3)), (56, (1, 3))):
        r1, r2 = (jnp.fft.rfftn(x) for x in _maps((16, 16, 16), seed))
        binned = BinnedTrispectrum(grid, k1, k2, parity="both")(r1, r2)
        multipole = MultipoleTrispectrum(grid, k1, k2, basis=HarmonicBasis(max_l=1))(r1, r2)
        index = multipole._labels.index((1, 1, 1))
        ratios.append(float(jnp.sum(binned.odd_cross)) / float(multipole.cross[index]))
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-8)


def test_pairs_slicing_and_joining_carry_the_odd_part():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    x1, x2 = _maps((16, 16, 16), 57)
    stack = jnp.stack([jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)])
    q = np.stack(grid.valid_shell_quadruplets(1))[:, :8]
    estimator = BinnedTrispectrum(grid, *q, parity="both")
    many = estimator(
        stack, None, pairs=(np.array([0, 0]), np.array([0, 1])), ids=(np.arange(2), np.arange(2))
    )
    single = estimator(stack[0], stack[1])
    np.testing.assert_allclose(many.odd_cross[1], single.odd_cross, rtol=1e-10, atol=1e-14)
    on = (q[0] == q[2]) & (q[1] == q[3])
    diagonal = single.diagonal()
    direct = BinnedTrispectrum(grid, q[0][on], q[1][on], parity="both")(stack[0], stack[1])
    np.testing.assert_allclose(diagonal.odd_cross, direct.odd_cross, rtol=1e-10, atol=1e-14)
    pooled = single.sum_wavevector_bins()
    np.testing.assert_allclose(
        pooled.odd_cross, np.sum(single.odd_cross, axis=-1), rtol=1e-10, atol=1e-14
    )
    joined = concatenate_sums([many, many])
    assert joined.odd_cross is not None and joined.odd_cross.shape[0] == 4


def test_functions_and_errors():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    r1, r2 = (jnp.fft.rfftn(x) for x in _maps((16, 16, 16), 58))
    sums = BinnedTrispectrum(grid, 1, 2, parity="both")(r1, r2)
    # no disconnected part of its own: the connected version only uses the connected self sums
    # (nan where either map has no connected structure: a connected self sum not above zero)
    n1 = np.asarray(sums.self_1 - sums.disconnected_1)
    n2 = np.asarray(sums.self_2 - sums.disconnected_2)
    # and nan in bins no quadrilateral reaches, whose sums are round-off
    valid = (n1 > 0) & (n2 > 0) & (np.asarray(sums.n_quadrilaterals) > 0)
    expected = np.where(valid, np.asarray(sums.odd_cross) / np.sqrt(np.abs(n1 * n2)), np.nan)
    np.testing.assert_allclose(_odd(sums, connected=True), expected, rtol=1e-12, equal_nan=True)
    assert np.all(
        np.isfinite(
            cryospectra.trispectrum(r1, grid, 1, 2, parity="odd")[sums.n_quadrilaterals > 0]
        )
    )
    np.testing.assert_allclose(
        estimate_polyspectrum(sums, parity="odd")[sums.n_quadrilaterals > 0] * 0, 0
    )
    with pytest.raises(ValueError, match="no parity-odd part"):
        _odd(BinnedTrispectrum(grid, 1, 2)(r1, r2))
    with pytest.raises(ValueError, match="'even' or 'both'"):
        BinnedTrispectrum(grid, 1, 2, parity="odd")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="among the multipoles"):
        _odd(MultipoleTrispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=1))(r1, r2))


def test_gaussian_fields_have_no_odd_trispectrum():
    grid = cryospectra.FrequencyGrid((16, 16, 16))
    rng = np.random.default_rng(59)
    estimator = BinnedTrispectrum(grid, 1, 2, parity="both")
    values = []
    for _ in range(20):
        r = jnp.fft.rfftn(rng.standard_normal((16, 16, 16)))
        sums = estimator(r, r)
        values.append(float(jnp.sum(sums.odd_cross)) / float(jnp.sum(sums.self_1)))
    values = np.asarray(values)
    assert abs(values.mean()) < 4 * values.std() / np.sqrt(values.size) + 1e-12
