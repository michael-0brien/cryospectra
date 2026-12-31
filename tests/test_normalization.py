"""Both normalizations of the polyspectra: the bispectrum's self sums against brute force (over
the K its cross sum runs over), `estimate_polyspectrum(..., normalization="power")` for every
order, and `correlate_shells` keeping to shell correlations (the monopole, for multipoles)."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    BinnedTrispectrum,
    HarmonicBasis,
    MultipoleBispectrum,
    MultipoleTrispectrum,
    correlate_shells,
    estimate_polyspectrum,
)
from reference_bispectrum import full_shell_indices


def _maps(shape, n, seed=4):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal(shape) ** 2 + 0.3 * rng.standard_normal(shape) for _ in range(n)]


def _brute_self_sums(fields, grid, a, b, c=None):
    """sum over the K the cross sum runs over (reached by shells a and b; on shell c, or on any
    shell) of |Q_12(K)|^2 and |F_3(K)|^2, with Q_12 the pair map of fields 1 and 2."""
    shape = grid.real_shape
    f1, f2, f3 = (np.fft.fftn(x) for x in fields)
    shells = full_shell_indices(grid)
    freq = np.stack(np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij"), -1)
    q = {}
    for k1 in map(tuple, np.argwhere(shells == a)):
        for k2 in map(tuple, np.argwhere(shells == b)):
            kk = tuple(int(v) % n for v, n in zip(freq[k1] + freq[k2], shape, strict=True))
            on = shells[kk] == c if c is not None else shells[kk] < grid.n_shells
            if on and any(kk):
                q[kk] = q.get(kk, 0) + f1[k1] * f2[k2]
    return sum(abs(v) ** 2 for v in q.values()), sum(abs(f3[kk]) ** 2 for kk in q)


@pytest.mark.parametrize("shape", [(24, 24), (12, 12, 12)])
@pytest.mark.parametrize("triangle", [(1, 2, 2), (2, 2, 3), (1, 1, 2)])
def test_bispectrum_self_sums_match_brute_force(shape, triangle):
    xs = _maps(shape, 3)
    grid = cryospectra.FrequencyGrid(shape)
    sums = BinnedBispectrum(grid, *triangle)(*(jnp.fft.rfftn(x) for x in xs))
    pair, single = _brute_self_sums(xs, grid, *triangle)
    n = float(np.prod(shape))
    np.testing.assert_allclose(float(sums.self_1), pair / n**2, rtol=1e-9)
    np.testing.assert_allclose(float(sums.self_2), single, rtol=1e-9)
    multipoles = MultipoleBispectrum(grid, *triangle[:2])(*(jnp.fft.rfftn(x) for x in xs))
    pair, single = _brute_self_sums(xs, grid, *triangle[:2])
    np.testing.assert_allclose(float(multipoles.self_1), pair / n**2, rtol=1e-9)
    np.testing.assert_allclose(float(multipoles.self_2), single, rtol=1e-9)


def _ratio(sums):
    return np.asarray(sums.cross) / np.sqrt(np.asarray(sums.self_1 * sums.self_2))


def test_power_normalization_is_the_ratio_for_every_order():
    shape = (16, 16, 16)
    a, b = (jnp.fft.rfftn(x) for x in _maps(shape, 2))
    grid = cryospectra.FrequencyGrid(shape)
    power = BinnedPowerspectrum(grid)(a, b)
    bi = BinnedBispectrum(grid, [1, 2], [2, 2], [2, 3])(a, a, b)
    tri = BinnedTrispectrum(grid, [1, 2], [2, 3])(a, b)
    multi = MultipoleBispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=2))(a, a, b)

    def normalized(sums, **options):
        return np.asarray(estimate_polyspectrum(sums, normalization="power", **options))

    def close(x, y):
        np.testing.assert_allclose(x, y, rtol=1e-12, equal_nan=True)

    close(normalized(power), _ratio(power))
    close(normalized(bi), _ratio(bi))
    reached = np.asarray(tri.n_quadrilaterals) > 0  # |K| bins a configuration cannot reach: nan
    close(normalized(tri, connected=False)[reached], _ratio(tri)[reached])
    expected = np.asarray(multi.cross) / np.sqrt(float(multi.self_1 * multi.self_2))
    close(normalized(multi), expected)
    # the shell correlations are the same numbers where they exist
    close(normalized(power), correlate_shells(power))
    close(normalized(tri, connected=False), correlate_shells(tri))


def test_bicoherence_is_bounded_and_scale_invariant():
    shape = (16, 16, 16)
    a, b = (jnp.fft.rfftn(x) for x in _maps(shape, 2))
    estimator = BinnedBispectrum(cryospectra.FrequencyGrid(shape), [1, 2, 2], [2, 2, 3], [2, 3, 4])
    one = np.asarray(estimate_polyspectrum(estimator(a, a, a), normalization="power"))
    assert np.all(np.abs(one) <= 1 + 1e-12)  # Cauchy-Schwarz: the pair map against the field
    cross = np.asarray(estimate_polyspectrum(estimator(a, a, b), normalization="power"))
    scaled = np.asarray(
        estimate_polyspectrum(estimator(3 * a, 3 * a, 0.5 * b), normalization="power")
    )
    np.testing.assert_allclose(scaled, cross, rtol=1e-10)


def test_correlate_shells_keeps_to_shell_correlations():
    shape = (16, 16, 16)
    a, b = (jnp.fft.rfftn(x) for x in _maps(shape, 2))
    grid = cryospectra.FrequencyGrid(shape)
    multi = MultipoleTrispectrum(grid, 1, 2, basis=HarmonicBasis(max_l=1))(a, b)
    np.testing.assert_allclose(  # the monopole only
        correlate_shells(multi),
        np.asarray(estimate_polyspectrum(multi, normalization="power", connected=False))[..., 0],
        rtol=1e-12,
    )
    with pytest.raises(TypeError, match="no shell correlation"):
        correlate_shells(BinnedBispectrum(grid, 1, 2, 2)(a, a, b))
    with pytest.raises(ValueError, match="only on the diagonal"):
        correlate_shells(BinnedTrispectrum(grid, 1, 2, 2, 3)(a, b))
    with pytest.raises(ValueError, match="`normalization` is"):
        estimate_polyspectrum(multi, normalization="counts")  # type: ignore[arg-type]


def test_connected_power_normalization_is_nan_where_the_connected_share_is_small():
    """Dividing by a connected self sum near zero (here, Gaussian maps) is not meaningful:
    such bins are nan, as in correlate_shells; with the threshold at 0 every value is kept."""
    rng = np.random.default_rng(7)
    grid = cryospectra.FrequencyGrid((24, 24, 24))
    a, b = (jnp.fft.rfftn(jnp.asarray(rng.standard_normal((24, 24, 24)))) for _ in range(2))
    sums = cryospectra.BinnedTrispectrum(grid, 3, 4, 3, 5)(a, b)
    share = np.asarray(cryospectra.connected_fraction(sums))
    guarded = np.asarray(cryospectra.estimate_polyspectrum(sums, normalization="power"))
    everything = np.asarray(
        cryospectra.estimate_polyspectrum(sums, normalization="power", minimum_connected_fraction=0)
    )
    small = np.any(share < 0.2, axis=-1)
    assert np.all(np.isnan(guarded[small]))
    np.testing.assert_allclose(guarded[~small], everything[~small], rtol=1e-12, equal_nan=True)


def test_three_shell_connected_power_normalization_is_refused():
    grid = cryospectra.FrequencyGrid((24, 24, 24))
    r = jnp.fft.rfftn(jnp.asarray(np.random.default_rng(8).standard_normal((24, 24, 24))))
    sums = cryospectra.MultipoleTrispectrum(
        grid, 2, 3, 2, basis=cryospectra.HarmonicBasis(max_l=1)
    )(r, r)
    with pytest.raises(ValueError, match="three-shell form"):
        cryospectra.estimate_polyspectrum(sums, normalization="power")
    assert np.all(
        np.isfinite(
            np.asarray(
                cryospectra.estimate_polyspectrum(sums, normalization="power", connected=False)
            )[..., 0]
        )
    )
