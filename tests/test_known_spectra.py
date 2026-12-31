"""Validation against fields whose polyspectra are known analytically."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import (
    BinnedBispectrum,
    BinnedPowerspectrum,
    BinnedTrispectrum,
    estimate_polyspectrum,
)
from fields import (
    gaussian_field,
    gnl_theory,
    local_fnl,
    local_gnl,
    parity_odd_field,
    parity_theory,
    smooth_power,
    z_scores,
)


pytestmark = pytest.mark.validation


def _fit(samples, theory):
    """The amplitude of `theory` in `samples`, with an error that includes correlations
    between bins: each realization is projected on the theory curve (inverse-variance
    weights), and the projections' mean and standard error are returned. Treating bins as
    independent instead underestimates the error by about half."""
    samples = np.asarray(samples)
    keep = np.isfinite(theory) & np.all(np.isfinite(samples), axis=0)
    t, x = theory[keep], samples[:, keep]
    weights = 1 / np.maximum(x.var(axis=0, ddof=1), np.finfo(float).tiny)
    projections = (x * weights) @ t / np.sum(weights * t * t)
    return projections.mean(), projections.std(ddof=1) / np.sqrt(projections.size)


def _check(z, limit=4.5):
    z = np.asarray(z)[np.isfinite(z)]
    assert z.size > 0
    assert np.abs(z).max() < limit, np.round(z, 2)
    assert abs(z.mean()) < 4 / np.sqrt(z.size) + 0.5, z.mean()


@pytest.mark.parametrize("shape", [(16, 16, 16), (32, 32)])
def test_poisson_counts_have_flat_spectra(shape):
    # every cumulant of a Poisson count is its mean: P = B = T_connected = nbar, flat
    nbar, n_real = 2.0, 40
    rng = np.random.default_rng(61)
    grid = cryospectra.FrequencyGrid(shape)
    triplets = np.stack(grid.valid_shell_triplets(1))[:, ::3][:, :20]
    quads = np.stack(grid.valid_shell_quadruplets(1))[:, ::7][:, :12]
    diagonal = BinnedTrispectrum(grid, quads[0], quads[1])
    general = BinnedTrispectrum(grid, *quads)
    p_s, b_s, t_d, t_g = [], [], [], []
    for _ in range(n_real):
        r = jnp.fft.rfftn(rng.poisson(nbar, shape) - nbar)
        p_s.append(np.asarray(estimate_polyspectrum(BinnedPowerspectrum(grid)(r, r)))[1:])
        b_s.append(np.asarray(estimate_polyspectrum(BinnedBispectrum(grid, *triplets)(r, r, r))))
        sums_d, sums_g = diagonal(r, r), general(r, r)
        t_d.append(np.asarray(estimate_polyspectrum(sums_d)))
        t_g.append(np.asarray(estimate_polyspectrum(sums_g)))
    _check(z_scores(p_s, nbar))
    _check(z_scores(b_s, nbar))
    # the connected estimator subtracts each map's own disconnected terms, removing the
    # connected part of the disconnected quadrilaterals too: nbar (1 - N_disconnected / N_quad)
    for sums, t in ((sums_d, t_d), (sums_g, t_g)):
        n_quad, n_coll = np.asarray(sums.n_quadrilaterals), np.asarray(sums.n_disconnected)
        # bins made only of disconnected quadrilaterals have nothing left: excluded
        informative = n_quad > n_coll
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = nbar * (1 - np.where(informative, n_coll / n_quad, np.nan))
        _check(z_scores(t, expected))


def test_local_fnl_bispectrum_matches_theory():
    # Fields built with +f_NL and -f_NL from the same Gaussian realization: half their
    # difference cancels every even order in f_NL, the Gaussian part included, leaving the
    # linear response with little noise
    shape, f_nl, n_real = (24, 24, 24), 1.0, 30
    power = smooth_power(0.12)
    grid = cryospectra.FrequencyGrid(shape)
    triplets = np.stack(grid.valid_shell_triplets(1))
    triplets = triplets[:, triplets[2] <= 5][:, ::2]
    estimator = BinnedBispectrum(grid, *triplets)
    # exact binned theory: feed P itself through the estimator, over the same triangles
    p_rfft = jnp.asarray(power(np.sqrt(np.sum(np.asarray(grid.frequencies) ** 2, -1))))
    ones = jnp.ones_like(p_rfft)
    n = np.prod(shape)
    theory = (
        2
        * f_nl
        * n
        * sum(
            np.asarray(estimate_polyspectrum(estimator(*legs)))
            for legs in ((p_rfft, p_rfft, ones), (p_rfft, ones, p_rfft), (ones, p_rfft, p_rfft))
        )
    )
    rng = np.random.default_rng(62)
    measured = []
    for _ in range(n_real):
        g = gaussian_field(shape, power, rng)
        plus, minus = (jnp.fft.rfftn(local_fnl(g, sign * f_nl)) for sign in (1, -1))
        measured.append(
            (
                np.asarray(estimate_polyspectrum(estimator(plus, plus, plus)))
                - np.asarray(estimate_polyspectrum(estimator(minus, minus, minus)))
            )
            / 2
        )
    _check(z_scores(measured, theory))
    amplitude, error = _fit(measured, theory)
    assert abs(amplitude - 1) < 4 * error + 0.03, (amplitude, error)


def test_local_gnl_trispectrum_matches_theory():
    # As for f_NL, with g_NL sigma^2 = 0.04 (perturbative). The theory drops the disconnected
    # quadrilaterals, whose connected part the estimator subtracts with the disconnected one.
    shape, n_real = (20, 20, 20), 50
    power = smooth_power(0.1)
    grid = cryospectra.FrequencyGrid(shape)
    rng = np.random.default_rng(70)
    variance = np.mean([np.var(gaussian_field(shape, power, rng)) for _ in range(20)])
    g_nl = 0.04 / variance
    configurations = [(1, 2, 1, 2), (2, 3, 2, 3), (1, 3, 1, 3), (1, 2, 2, 1), (1, 3, 2, 2)]
    estimators = [BinnedTrispectrum(grid, *c) for c in configurations]
    measured = [[] for _ in configurations]
    rng = np.random.default_rng(71)
    for _ in range(n_real):
        g = gaussian_field(shape, power, rng)
        plus, minus = (jnp.fft.rfftn(local_gnl(g, sign * g_nl, variance)) for sign in (1, -1))
        for i, estimator in enumerate(estimators):
            measured[i].append(
                (
                    np.asarray(estimate_polyspectrum(estimator(plus, plus)))
                    - np.asarray(estimate_polyspectrum(estimator(minus, minus)))
                )
                / 2
            )
    all_z, all_theory, all_samples = [], [], []
    for configuration, estimator, values in zip(configurations, estimators, measured, strict=True):
        sums = estimator(plus, plus)
        n_quad, n_coll = np.asarray(sums.n_quadrilaterals), np.asarray(sums.n_disconnected)
        theory = gnl_theory(shape, power, configuration, n_quad.size, n_quad, g_nl)
        theory = np.where(n_quad > n_coll, theory, np.nan)
        all_z.append(z_scores(values, theory))
        all_theory.append(theory)
        all_samples.append(np.asarray(values))
    _check(np.concatenate(all_z))
    amplitude, error = _fit(np.concatenate(all_samples, axis=1), np.concatenate(all_theory))
    assert abs(amplitude - 1) < 4 * error + 0.05, (amplitude, error)


def test_injected_parity_violation_appears_only_in_the_odd_trispectrum():
    # g + p_NL eps_ijk (d_i g1)(d_j g2)(d_k g3), as in Coulton, Philcox and Villaescusa-Navarro
    # (2024), with g1, g2, g3 band-passed to shells 1, 2 and 3. With smooth filters the
    # parity-odd trispectrum nearly cancels between legs of similar length; band-passed
    # filters leave one assignment of legs, with an exact expectation.
    shape, n_real, scale, width = (32, 32, 32), 40, 0.1, 2 / 32
    power = smooth_power(scale)
    grid = cryospectra.FrequencyGrid(shape, shell_width=width)
    edges = np.concatenate([[0.0], np.asarray(grid.shell_bins)])

    def band(s):
        return lambda k: ((k > edges[s]) & (k <= edges[s + 1])).astype(float)

    filters = (band(1), band(2), band(3))
    forward, swapped = (
        BinnedTrispectrum(grid, *c, parity="both") for c in ((1, 2, 3, 0), (2, 1, 3, 0))
    )
    rng = np.random.default_rng(73)
    g0 = gaussian_field(shape, power, rng)
    p_nl = 0.1 * np.std(g0) / np.std(parity_odd_field(g0, 1.0, filters)[1])
    odd, half, odd_swapped, even = [], [], [], []
    for _ in range(n_real):
        g = gaussian_field(shape, power, rng)
        for strength, store in ((1.0, odd), (0.5, half)):
            plus, minus = (
                jnp.fft.rfftn(parity_odd_field(g, sign * strength * p_nl, filters)[0])
                for sign in (1, -1)
            )
            a, b = forward(plus, plus), forward(minus, minus)
            store.append(
                (
                    np.asarray(estimate_polyspectrum(a, parity="odd"))
                    - np.asarray(estimate_polyspectrum(b, parity="odd"))
                )
                / 2
            )
            if strength == 1.0:
                even.append(
                    (np.asarray(estimate_polyspectrum(a)) - np.asarray(estimate_polyspectrum(b)))
                    / 2
                )
                c, d = swapped(plus, plus), swapped(minus, minus)
                odd_swapped.append(
                    (
                        np.asarray(estimate_polyspectrum(c, parity="odd"))
                        - np.asarray(estimate_polyspectrum(d, parity="odd"))
                    )
                    / 2
                )
    n_quad = np.asarray(a.n_quadrilaterals)
    theory = parity_theory(shape, power, width, (1, 2, 3, 0), n_quad, p_nl)
    # 1. the amplitude matches the exact expectation, sign and handedness included
    amplitude, error = _fit(odd, theory)
    assert abs(amplitude - 1) < 4 * error + 0.05, (amplitude, error)
    # 2. far from zero
    assert amplitude / error > 4, (amplitude, error)
    # 3. linear: half the injection, half the response
    keep = np.isfinite(theory)
    ratio, ratio_error = _fit(half, np.mean(odd, 0))
    assert abs(ratio - 0.5) < 4 * ratio_error + 0.02, (ratio, ratio_error)
    # 4. swapping map 1's shells reverses it exactly
    np.testing.assert_allclose(
        np.asarray(odd_swapped)[:, keep], -np.asarray(odd)[:, keep], rtol=1e-8, atol=1e-14
    )
    # 5. no linear response in the parity-even trispectrum
    _check(z_scores(np.asarray(even)[:, keep], 0.0))


# Derivatives. For phi(t) = g + t h, every estimator is a polynomial in t, so its derivative
# at t = 0 is exactly the linear response, whose expectation over Gaussian g is exactly the
# analytic spectrum: a test of autodiff through FFTs, engines and statistics, with no
# higher-order bias (unlike the +/- differences above).


def _derivative(estimator_fn, field_fn, g):
    """d/dt of `estimator_fn(rfft(field_fn(g, t)))` at t = 0, by forward-mode autodiff."""
    import jax

    def at(t):
        return estimator_fn(jnp.fft.rfftn(field_fn(jnp.asarray(g), t)))

    return np.asarray(jax.jvp(at, (0.0,), (1.0,))[1])


def test_bispectrum_derivative_in_f_nl_matches_theory():
    shape, n_real = (24, 24, 24), 30
    power = smooth_power(0.12)
    grid = cryospectra.FrequencyGrid(shape)
    triplets = np.stack(grid.valid_shell_triplets(1))
    triplets = triplets[:, triplets[2] <= 5][:, ::2]
    estimator = BinnedBispectrum(grid, *triplets)
    p_rfft = jnp.asarray(power(np.sqrt(np.sum(np.asarray(grid.frequencies) ** 2, -1))))
    ones = jnp.ones_like(p_rfft)
    theory = (
        2
        * np.prod(shape)
        * sum(
            np.asarray(estimate_polyspectrum(estimator(*legs)))
            for legs in ((p_rfft, p_rfft, ones), (p_rfft, ones, p_rfft), (ones, p_rfft, p_rfft))
        )
    )
    rng = np.random.default_rng(162)
    samples = [
        _derivative(
            lambda r: estimate_polyspectrum(estimator(r, r, r)),
            lambda g, t: g + t * (g**2 - jnp.mean(g**2)),
            gaussian_field(shape, power, rng),
        )
        for _ in range(n_real)
    ]
    _check(z_scores(samples, theory))
    amplitude, error = _fit(samples, theory)
    assert abs(amplitude - 1) < 4 * error, (amplitude, error)


def test_trispectrum_derivative_in_g_nl_matches_theory():
    shape, n_real = (20, 20, 20), 50
    power = smooth_power(0.1)
    grid = cryospectra.FrequencyGrid(shape)
    rng = np.random.default_rng(170)
    variance = np.mean([np.var(gaussian_field(shape, power, rng)) for _ in range(20)])
    configurations = [(1, 2, 1, 2), (2, 3, 2, 3), (1, 3, 1, 3), (1, 2, 2, 1), (1, 3, 2, 2)]
    estimators = [BinnedTrispectrum(grid, *c) for c in configurations]
    rng = np.random.default_rng(171)
    samples = [[] for _ in configurations]
    for _ in range(n_real):
        g = gaussian_field(shape, power, rng)
        for i, estimator in enumerate(estimators):
            samples[i].append(
                _derivative(
                    lambda r, e=estimator: estimate_polyspectrum(e(r, r)),
                    lambda g, t: g + t * (g**3 - 3 * variance * g),
                    g,
                )
            )
    all_z, all_theory, all_samples = [], [], []
    for configuration, estimator, values in zip(configurations, estimators, samples, strict=True):
        sums = estimator(jnp.fft.rfftn(g), jnp.fft.rfftn(g))
        n_quad, n_coll = np.asarray(sums.n_quadrilaterals), np.asarray(sums.n_disconnected)
        theory = gnl_theory(shape, power, configuration, n_quad.size, n_quad, 1.0)
        theory = np.where(n_quad > n_coll, theory, np.nan)
        all_z.append(z_scores(values, theory))
        all_theory.append(theory)
        all_samples.append(np.asarray(values))
    _check(np.concatenate(all_z))
    amplitude, error = _fit(np.concatenate(all_samples, axis=1), np.concatenate(all_theory))
    assert abs(amplitude - 1) < 4 * error, (amplitude, error)


def test_odd_trispectrum_derivative_in_p_nl_matches_theory():
    shape, n_real, scale, width = (32, 32, 32), 40, 0.1, 2 / 32
    power = smooth_power(scale)
    grid = cryospectra.FrequencyGrid(shape, shell_width=width)
    edges = np.concatenate([[0.0], np.asarray(grid.shell_bins)])

    def band(s):
        return lambda k: ((k > edges[s]) & (k <= edges[s + 1])).astype(float)

    filters = (band(1), band(2), band(3))
    estimator = BinnedTrispectrum(grid, 1, 2, 3, 0, parity="both")
    rng = np.random.default_rng(173)
    samples = []
    for _ in range(n_real):
        g = gaussian_field(shape, power, rng)
        _, injected = parity_odd_field(g, 1.0, filters)  # linear in g's three filtered copies
        injected = jnp.asarray(injected)
        samples.append(
            _derivative(
                lambda r: estimate_polyspectrum(estimator(r, r), parity="odd"),
                lambda g, t, injected=injected: g + t * injected,
                g,
            )
        )
    n_quad = np.asarray(estimator(jnp.fft.rfftn(g), jnp.fft.rfftn(g)).n_quadrilaterals)
    theory = parity_theory(shape, power, width, (1, 2, 3, 0), n_quad, 1.0)
    amplitude, error = _fit(samples, theory)
    assert abs(amplitude - 1) < 4 * error, (amplitude, error)
    assert amplitude / error > 4, (amplitude, error)
