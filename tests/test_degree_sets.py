"""Degree sets: `HarmonicBasis(l=..., L=...)` computes exactly the requested multipoles, equal to
the same multipoles of the full basis, with the engines building only the requested degrees."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    HarmonicBasis,
    MultipoleBispectrum,
    MultipolePowerspectrum,
    MultipoleTrispectrum,
)
from test_anisotropic_bispectrum import _brute_force as _bispectrum_brute_force
from test_anisotropic_trispectrum import _brute_force as _trispectrum_brute_force


def _maps(shape, seed):
    rng = np.random.default_rng(seed)
    blob = np.zeros(shape)
    blob[(slice(1, 5),) * len(shape)] = 1.0
    x1 = blob + 0.3 * rng.standard_normal(shape) ** 2
    return x1, x1 + 0.3 * rng.standard_normal(shape)


CASES = [
    ((16, 16, 16), (1, 2), HarmonicBasis(l=(0, 2), L=(0, 2)), HarmonicBasis(max_l=2, max_L=2)),
    ((32, 32), (2, 3), HarmonicBasis(l=(0, 2), L=(0, 2, 4)), HarmonicBasis(max_l=2, max_L=4)),
]


@pytest.mark.parametrize("shape, pair, subset, full", CASES)
def test_a_set_gives_the_same_multipoles_as_the_full_basis(shape, pair, subset, full):
    x1, x2 = _maps(shape, 0)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    grid = cryospectra.FrequencyGrid(shape)
    power_subset, power_full = (
        HarmonicBasis(l=(0, 2, 3), L=(0, 2, 3)),
        HarmonicBasis(max_l=3, max_L=3),
    )
    pairs = (
        (
            MultipolePowerspectrum(grid, power_subset),
            MultipolePowerspectrum(grid, power_full),
            ("cross", "self_1"),
        ),
        (
            MultipoleBispectrum(grid, *pair, basis=subset),
            MultipoleBispectrum(grid, *pair, basis=full),
            ("cross",),
        ),
        (
            MultipoleTrispectrum(grid, *pair, basis=subset),
            MultipoleTrispectrum(grid, *pair, basis=full),
            ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2"),
        ),
    )
    for small, large, fields in pairs:
        index = [large.multipole_names.index(name) for name in small.multipole_names]
        assert len(index) < len(large.multipole_names)  # a real subset
        call = (
            (lambda e: e(r1, r1, r2))
            if isinstance(small, MultipoleBispectrum)
            else (lambda e: e(r1, r2))
        )
        a, b = call(small), call(large)
        for field in fields:
            expected = np.asarray(getattr(b, field))[..., index]
            np.testing.assert_allclose(
                getattr(a, field), expected, rtol=1e-10, atol=1e-12 * np.abs(expected).max(),
                err_msg=f"{type(small).__name__}.{field}",
            )  # fmt: skip


@pytest.mark.parametrize(
    "shape, pair, basis",
    [
        pytest.param(
            (12, 12, 12), (1, 2), HarmonicBasis(l=(0, 2), L=(0, 2)), marks=pytest.mark.gpu
        ),
        ((24, 24), (2, 3), HarmonicBasis(l=(0, 2), L=(0, 2, 4))),
    ],
)
def test_sets_against_the_brute_force(shape, pair, basis):
    x1, x2 = _maps(shape, 1)
    grid = cryospectra.FrequencyGrid(shape)
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    bi = MultipoleBispectrum(grid, *pair, basis=basis)(r1, r1, r2)
    expected = _bispectrum_brute_force(x1, x2, pair, basis)
    np.testing.assert_allclose(
        np.prod(shape) * np.asarray(bi.cross),
        expected,
        rtol=1e-9,
        atol=1e-9 * np.abs(expected).max(),
    )
    tri = MultipoleTrispectrum(grid, *pair, basis=basis)(r1, r2)
    total, disconnected = _trispectrum_brute_force(
        np.fft.fftn(x1), np.fft.fftn(x2), pair, pair, basis, shape
    )
    n2 = np.prod(shape) ** 2
    np.testing.assert_allclose(
        n2 * np.asarray(tri.cross), total, rtol=1e-9, atol=1e-9 * np.abs(total).max()
    )
    np.testing.assert_allclose(
        n2 * np.asarray(tri.disconnected_cross),
        disconnected,
        rtol=1e-9,
        atol=1e-9 * np.abs(total).max(),
    )


def test_arguments():
    assert HarmonicBasis(max_l=2, max_L=2)._labels(3, 3) == HarmonicBasis(
        l=(0, 1, 2), L=(0, 1, 2)
    )._labels(3, 3)
    assert HarmonicBasis(l=(2, 0, 2)).l == (0, 2) and HarmonicBasis(l=(0, 2)).max_l == 2
    assert HarmonicBasis(L=0).L == (0,)
    for kwargs, match in (
        (dict(l=(1, 2)), "must include 0"),
        (dict(L=(2,)), "must include 0"),
        (dict(max_l=2, l=(0, 2)), "not both"),
        (dict(max_L=1, L=(0, 1)), "not both"),
        (dict(l=()), "non-negative integer"),
        (dict(l=(0, -1)), "non-negative integer"),
        (dict(l=True), "non-negative integer"),
    ):
        with pytest.raises(ValueError, match=match):
            HarmonicBasis(**kwargs)
    with pytest.raises(ValueError, match="cannot be formed"):
        HarmonicBasis(l=(0, 2), L=(0, 1))._labels(2, 2)  # 2D orders 0 and +-2 sum to even totals
    assert len(HarmonicBasis(l=(0, 2), L=(0, 1))._labels(3, 2)) == 5  # 3D: (2, 2) -> 1 exists
    with pytest.raises(ValueError, match="must be equal"):
        HarmonicBasis(l=(0, 2), L=(0, 1))._labels(3, 1)
