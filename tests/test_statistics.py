"""Statistics read off trispectrum sums, in |K| bins and in multipoles, and their validation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import _legacy as legacy
import cryospectra


SHAPE = (16, 16, 16)


@pytest.fixture(scope="module")
def results():
    rng = np.random.default_rng(0)
    volumes = [rng.standard_normal(SHAPE) for _ in range(2)]
    f1, f2 = (jnp.fft.rfftn(v) for v in volumes)
    radial = legacy.make_radial_frequencies(SHAPE)
    frequencies = legacy.make_frequencies(SHAPE)
    shells_1, shells_2 = legacy.make_valid_shell_pairs(f1.shape, first_shell=1)
    k1, k2 = int(shells_1[-1]), int(shells_2[-1])  # a pair this box allows
    four_fsc = legacy.compute_4fsc(f1, f2, radial, k1, k2, real_shape=SHAPE)
    multipoles = legacy.compute_4fsc_multipoles(f1, f2, frequencies, k1, k2, real_shape=SHAPE)
    return four_fsc, multipoles


def test_each_kind_has_its_own_type(results):
    from cryospectra._statistics import _connected_parts

    binned, multipoles = results
    assert isinstance(binned, cryospectra.BinnedTrispectrumSums)
    assert isinstance(multipoles, cryospectra.MultipoleTrispectrumSums)
    for sums in results:
        cross, _, self_2 = _connected_parts(sums)
        np.testing.assert_allclose(cross, sums.cross - sums.disconnected_cross)
        np.testing.assert_allclose(self_2, sums.self_2 - sums.disconnected_2)
        fraction = cryospectra.connected_fraction(sums)
        assert fraction.shape == (*sums.self_1.shape, 2)
    assert binned.wavevector_axis is not None
    assert multipoles.multipole_axis == multipoles.cross.ndim - 1


def test_the_two_kinds_agree_on_the_monopole(results):
    # the (0, 0, 0) multipole weights every quadrilateral equally: its sums are the |K|-binned
    # sums added over every bin (compared as sums, since these noise fields have no
    # connected structure to normalize by)
    from cryospectra._statistics import _connected_parts

    binned, multipoles = results
    total, _, _ = _connected_parts(binned.sum_wavevector_bins())
    monopole, _, _ = _connected_parts(multipoles)  # the monopole comes first
    np.testing.assert_allclose(monopole[..., 0], total, rtol=1e-6)


def test_results_are_validated_on_construction(results):
    binned, multipoles = results
    fields = dict(
        cross=binned.cross,
        self_1=binned.self_1,
        self_2=binned.self_2,
        disconnected_cross=binned.disconnected_cross,
        disconnected_1=binned.disconnected_1,
        disconnected_2=binned.disconnected_2,
        n_quadrilaterals=binned.n_quadrilaterals,
        n_disconnected=binned.n_disconnected,
        wavevector_bins=binned.wavevector_bins,
        shell_1=binned.shell_1,
        shell_2=binned.shell_2,
    )
    with pytest.raises(ValueError, match="share one shape"):
        cryospectra.BinnedTrispectrumSums(**(fields | dict(self_1=binned.self_1[..., :-1])))
    with pytest.raises(ValueError, match="multipoles"):
        cryospectra.MultipoleTrispectrumSums(
            cross=multipoles.cross[..., :-1],
            self_1=multipoles.self_1[..., :-1],
            self_2=multipoles.self_2[..., :-1],
            disconnected_cross=multipoles.disconnected_cross[..., :-1],
            disconnected_1=multipoles.disconnected_1[..., :-1],
            disconnected_2=multipoles.disconnected_2[..., :-1],
            basis=multipoles.basis,
            real_shape=multipoles.real_shape,
        )


def test_functions_work_under_jit(results):
    binned, multipoles = results
    eager = cryospectra.correlate_shells(binned, connected=True)
    jitted = jax.jit(lambda s: cryospectra.correlate_shells(s, connected=True))(binned)
    np.testing.assert_allclose(jitted, eager, equal_nan=True)
    np.testing.assert_allclose(
        jax.jit(cryospectra.connected_fraction)(multipoles),
        cryospectra.connected_fraction(multipoles),
    )
