"""Every shell correlation is an inner product (bounded by 1), symmetric in the two maps,
unchanged when either map is scaled, and 1 for identical maps: the FSC, and the TSC with
both pairings, binned and in multipoles, full and connected."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BinnedTrispectrum, HarmonicBasis, MultipoleTrispectrum, correlate_shells


SHAPE = (20, 20, 20)
GRID = cryospectra.FrequencyGrid(SHAPE)
SHELLS = (np.array([1, 2, 2]), np.array([2, 3, 4]))  # three configurations, distinct shells
VARIANTS = [
    dict(pairing=pairing, basis=basis, connected=connected)
    for pairing in ("self", "cross")
    for basis in (None, HarmonicBasis(max_l=1, max_L=1))
    for connected in (False, True)
]


def _maps():
    rng = np.random.default_rng(3)
    pts = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1).astype(float)
    centres = rng.uniform(6, 14, (12, 3))
    blobs = lambda c: sum(np.exp(-np.sum((pts - x) ** 2, -1) / 3.0) for x in c)  # noqa: E731
    moved = centres.copy()
    moved[:4] += [1.5, 0.0, 0.0]
    return jnp.fft.rfftn(blobs(centres)), jnp.fft.rfftn(blobs(moved))


A, B = _maps()


def _tsc(a, b, variant):
    """The TSC; with a basis, `correlate_shells` gives the multipole sums' monopole: the shell
    correlation (the other multipoles are coefficients, read with `estimate_polyspectrum`)."""
    pairing, basis = variant["pairing"], variant["basis"]
    connected = variant.get("connected", False)
    if basis is None:
        return np.asarray(
            cryospectra.tsc(a, b, GRID, *SHELLS, pairing=pairing, connected=connected)
        )
    sums = MultipoleTrispectrum(GRID, *SHELLS, basis=basis)(
        *((a, b, b, a) if pairing == "cross" else (a, b))
    )
    return np.asarray(correlate_shells(sums, connected=connected))


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_identical_maps_give_one(variant):
    values = _tsc(A, A, variant)
    np.testing.assert_allclose(values[np.isfinite(values)], 1.0, atol=1e-9)


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_symmetric_in_the_maps(variant):
    np.testing.assert_allclose(_tsc(A, B, variant), _tsc(B, A, variant), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("variant", VARIANTS, ids=str)
def test_unchanged_by_scaling(variant):
    np.testing.assert_allclose(
        _tsc(3.0 * A, 0.25 * B, variant), _tsc(A, B, variant), rtol=1e-9, atol=1e-12
    )


@pytest.mark.parametrize("variant", [v for v in VARIANTS if not v["connected"]], ids=str)
def test_bounded_by_one(variant):
    values = _tsc(A, B, variant)
    assert np.all(np.abs(values[np.isfinite(values)]) <= 1 + 1e-9)


def test_fsc_has_the_same_properties():
    fsc = lambda a, b: np.asarray(cryospectra.fsc(a, b, GRID))  # noqa: E731
    finite = np.isfinite(fsc(A, B))
    np.testing.assert_allclose(fsc(A, A)[finite], 1.0, atol=1e-9)
    np.testing.assert_allclose(fsc(A, B), fsc(B, A), rtol=1e-12)
    np.testing.assert_allclose(fsc(3.0 * A, 0.25 * B), fsc(A, B), rtol=1e-9)


def test_cross_pairing_is_the_four_input_sums():
    sums = BinnedTrispectrum(GRID, *SHELLS)(A, B, B, A)
    variant = dict(pairing="cross", basis=None)
    np.testing.assert_allclose(_tsc(A, B, variant), np.asarray(correlate_shells(sums)), rtol=1e-12)


def test_cross_pairing_is_nan_for_equal_shells():
    values = np.asarray(
        cryospectra.tsc(A, B, GRID, np.array([2, 2]), np.array([2, 3]), pairing="cross")
    )
    assert np.all(np.isnan(values[0])) and np.any(np.isfinite(values[1]))


def test_cross_pairing_with_pairs():
    stack = jnp.stack([A, B])
    pairs = (np.array([0]), np.array([1]))
    one = cryospectra.tsc(stack, None, GRID, *SHELLS, pairs=pairs, pairing="cross")
    variant = dict(pairing="cross", basis=None)
    np.testing.assert_allclose(np.asarray(one)[0], _tsc(A, B, variant), rtol=1e-9)


def test_unknown_pairings_are_rejected():
    with pytest.raises(ValueError, match="`pairing` is"):
        cryospectra.tsc(A, B, GRID, 1, 2, pairing="mixed")  # type: ignore[arg-type]
