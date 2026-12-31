"""Random fields with known polyspectra, for validation.

Conventions: unit voxels, unnormalized DFTs, and a field `g` with
`<|G(p)|^2> = N P(|p|)`, so that the estimators' binned power spectrum is `P`.
"""

import numpy as np

from reference_multipoles import full_grid_shells


def frequency_norms(shape):
    return np.sqrt(
        sum(f**2 for f in np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij"))
    )


def gaussian_field(shape, power, rng):
    """A real Gaussian field with power spectrum `power(|p|)` (per voxel)."""
    white = np.fft.fftn(rng.standard_normal(shape))
    return np.fft.ifftn(np.sqrt(power(frequency_norms(shape))) * white).real


def smooth_power(scale):
    return lambda k: np.exp(-0.5 * (k / scale) ** 2)


def local_fnl(g, f_nl):
    """g + f_NL (g^2 - <g^2>): bispectrum 2 f_NL (P1 P2 + P1 P3 + P2 P3)."""
    return g + f_nl * (g**2 - np.mean(g**2))


def local_gnl(g, g_nl, variance):
    """g + g_NL (g^3 - 3 sigma^2 g): connected trispectrum 6 g_NL (P1 P2 P3 + 3 perms)."""
    return g + g_nl * (g**3 - 3 * variance * g)


def pair_sum(a, b, shape):
    """sum_{p + q = K} a(p) b(q) on the full grid (a circular convolution)."""
    n = np.prod(shape)
    return n * np.fft.fftn(np.fft.ifftn(a) * np.fft.ifftn(b))


def gnl_theory(shape, power, configuration, n_bins, n_quadrilaterals, g_nl):
    """The binned connected trispectrum of `local_gnl`, averaged over exactly the
    quadrilaterals of each |K| bin: 6 g_NL <P1 P2 (P3 + P4) + (P1 + P2) P3 P4>."""
    shell, _ = full_grid_shells(shape)
    p = power(frequency_norms(shape))
    k1, k2, k3, k4 = configuration
    on = [(shell == k).astype(float) for k in configuration]
    a = pair_sum(p * on[0], p * on[1], shape)  # sum P1 P2
    b = pair_sum(p * on[2], on[3], shape) + pair_sum(on[2], p * on[3], shape)  # sum (P3 + P4)
    c = pair_sum(p * on[0], on[1], shape) + pair_sum(on[0], p * on[1], shape)  # sum (P1 + P2)
    d = pair_sum(p * on[2], p * on[3], shape)  # sum P3 P4
    per_k = (a * b + c * d).real
    # the estimator subtracts each map's own disconnected terms, which carry the connected
    # trispectrum of the disconnected quadrilaterals (p3 = p1, p4 = p2, or swapped), where it is
    # 2 P1 P2 (P1 + P2): those quadrilaterals drop out of the sum (but not of the count)
    pairings = int((k3, k4) == (k1, k2)) + int((k3, k4) == (k2, k1) and k1 != k2)
    if pairings:
        disconnected_parts = pair_sum(p**2 * on[0], p * on[1], shape) + pair_sum(
            p * on[0], p**2 * on[1], shape
        )
        per_k = per_k - 2 * pairings * disconnected_parts.real
    total = np.array([per_k[shell == bin_].sum() for bin_ in range(n_bins)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return 6 * g_nl * np.where(n_quadrilaterals > 0, total / n_quadrilaterals, np.nan)


def z_scores(samples, expected):
    """Per-entry z-scores of the sample mean against `expected`."""
    samples = np.asarray(samples)
    mean, error = samples.mean(0), samples.std(0, ddof=1) / np.sqrt(samples.shape[0])
    return (mean - expected) / error


def parity_odd_field(g, p_nl, filters):
    """g + p_NL eps_ijk (d_i g1)(d_j g2)(d_k g3), with g_a = g filtered by `filters[a](|p|)`:
    a parity-odd trispectrum (Coulton, Philcox and Villaescusa-Navarro 2024). Components are
    taken in x, y, z order, with x the last array axis."""
    shape = g.shape
    freqs = np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij")[::-1]  # x, y, z
    k = frequency_norms(shape)
    spectrum = np.fft.fftn(g)
    grads = [[np.fft.ifftn(2j * np.pi * f * h(k) * spectrum).real for f in freqs] for h in filters]
    a, b, c = grads
    triple = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    return g + p_nl * triple, triple


def parity_theory(shape, power, shell_width, configuration, n_quadrilaterals, p_nl):
    """The binned parity-odd trispectrum of `parity_odd_field` with band-pass filters on
    shells (k1, k2, k3), for the configuration (k1, k2, k3, k4) with k4 different: only the
    term with the injected field on leg 4 survives, giving
    -p_NL (2 pi)^3 < P1 P2 P3 (p1 . p2 x p3)^2 / (|p1| |p2| |p3|) > over the quadrilaterals,
    computed as pair maps of the tensors (p1 x p2)_a (p1 x p2)_b and p3_a p3_b."""
    shell, k = full_grid_shells(shape, shell_width)
    norm = np.linalg.norm(k, axis=-1)
    p = power(norm) / np.where(norm > 0, norm, 1.0)
    n = np.prod(shape)
    k1, k2, k3, k4 = configuration
    f1, f2, f3 = (p * (shell == s) for s in (k1, k2, k3))
    leg4 = (shell == k4).astype(float)
    comps = [k[..., i] for i in range(3)]
    u = np.array([[np.fft.ifftn(f1 * comps[i] * comps[j]) for j in range(3)] for i in range(3)])
    v = np.array([[np.fft.ifftn(f2 * comps[i] * comps[j]) for j in range(3)] for i in range(3)])
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    # (p1 x p2)_a (p1 x p2)_b = eps_aij eps_bkl p1_i p1_k p2_j p2_l
    cross = np.einsum("aij,bkl,ik...,jl...->ab...", eps, eps, u, v)
    big_v = n * np.fft.fftn(cross, axes=(-3, -2, -1))
    w = np.array([[np.fft.ifftn(f3 * comps[a] * comps[b]) for b in range(3)] for a in range(3)])
    big_w = n * np.fft.fftn(w * np.fft.ifftn(leg4)[None, None], axes=(-3, -2, -1))
    per_k = np.einsum("ab...,ab...->...", big_v, np.conj(big_w)).real
    total = np.array([per_k[shell == b].sum() for b in range(n_quadrilaterals.size)])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (
            -p_nl
            * (2 * np.pi) ** 3
            * np.where(n_quadrilaterals > 0, total / n_quadrilaterals, np.nan)
        )
