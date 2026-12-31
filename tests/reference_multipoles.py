"""
Brute-force reference for the isotropic-basis coefficients of the 4FSC: direct sums
over quadrilaterals on the full `fftn` grid. Slow; for tiny grids in tests only.

For shells k1 and k2 and a multipole (l1, l2, l3), the cross coefficient is

    zeta_12 = sum over quadrilaterals of F1(p1) F1(p2) F2*(p3) F2*(p4) P(p1^, p2^, p3^)

with p1, p3 on shell k1, p2, p4 on shell k2, and p1 + p2 = p3 + p4 summed over every
K. Self coefficients use one volume for both pairs. Disconnected coefficients keep only
p3 = p1 and p4 = p2. Works for 2D images and 3D volumes. In 3D, for real volumes, even
multipoles are real and odd multipoles imaginary; both are returned as real numbers (the
real or imaginary part). In 2D every multipole is real.
"""

import numpy as np

from cryospectra._engines.internal import make_shell_bins
from cryospectra._isotropic_basis import (
    _evaluate_basis_function,
    _evaluate_basis_function_2d,
    is_parity_odd,
)


def full_grid_shells(shape, shell_width=None):
    bins = np.asarray(make_shell_bins((*shape[:-1], shape[-1] // 2 + 1), shell_width=shell_width))
    # (z, y, x) array axes; direction components ordered (x, y, z), as in cryojax
    k = np.stack(np.meshgrid(*[np.fft.fftfreq(n) for n in shape], indexing="ij"), -1)[..., ::-1]
    shell = np.digitize(np.linalg.norm(k, axis=-1), bins, right=True)
    shell[(0,) * len(shape)] = -1
    return shell, k


def brute_force_multipoles(x1, x2, shell_pair, multipole_list, shell_width=None):
    """Returns {multipole: array([cross, self_1, self_2, disconnected_cross,
    disconnected_1, disconnected_2])}."""
    shape = x1.shape
    shell, k = full_grid_shells(shape, shell_width)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    k1, k2 = shell_pair
    first = np.argwhere(shell == k1)
    second = np.argwhere(shell == k2)
    to_index = lambda v: tuple(int(round(c * n)) % n for c, n in zip(v[::-1], shape, strict=True))
    routes = {}
    for a in first:
        for b in second:
            routes.setdefault(to_index(k[tuple(a)] + k[tuple(b)]), []).append((tuple(a), tuple(b)))
    unit = lambda idx: k[idx] / np.linalg.norm(k[idx])
    out = {ch: np.zeros(6, complex) for ch in multipole_list}
    for _, paths in routes.items():
        p1 = np.array([unit(a) for a, _ in paths])
        p2 = np.array([unit(b) for _, b in paths])
        prod1 = np.array([f1[a] * f1[b] for a, b in paths])
        prod2 = np.array([f2[a] * f2[b] for a, b in paths])
        cross_c = np.array([f1[a] * np.conj(f2[a]) * f1[b] * np.conj(f2[b]) for a, b in paths])
        n = len(paths)
        # route r for the first pair (p1, p2), route s for the second (p3, p4)
        d = p1.shape[-1]  # 2 or 3 components
        A = np.broadcast_to(p1[:, None], (n, n, d))
        B = np.broadcast_to(p2[:, None], (n, n, d))
        C = np.broadcast_to(p1[None, :], (n, n, d))
        for ch in multipole_list:
            evaluate = _evaluate_basis_function_2d if len(ch) == 4 else _evaluate_basis_function
            P = evaluate(ch, A, B, C)
            diag = np.diagonal(P)
            out[ch] += [
                np.sum(prod1[:, None] * np.conj(prod2)[None, :] * P),
                np.sum(prod1[:, None] * np.conj(prod1)[None, :] * P),
                np.sum(prod2[:, None] * np.conj(prod2)[None, :] * P),
                np.sum(cross_c * diag),
                np.sum(np.abs(prod1) ** 2 * diag),
                np.sum(np.abs(prod2) ** 2 * diag),
            ]
    # 3D: parity-odd multipoles are imaginary. 2D: flipping every leg is a rotation by
    # 180 degrees, which leaves every multipole unchanged, so all coefficients are real.
    part = lambda ch, v: v.imag if (len(ch) == 3 and is_parity_odd(ch)) else v.real
    return {ch: part(ch, v) for ch, v in out.items()}, out


def _routes(shell, k, shape, s, t):
    """K -> every (p, q) with p on shell s and q on shell t and p + q = K, K != 0. A shell
    `t` of "all" means every nonzero frequency (an unbinned leg)."""
    to_index = lambda v: tuple(int(round(c * n)) % n for c, n in zip(v[::-1], shape, strict=True))
    zero = (0,) * len(shape)
    routes = {}
    second = np.argwhere(shell >= 0) if t == "all" else np.argwhere(shell == t)
    for a in map(tuple, np.argwhere(shell == s)):
        for b in map(tuple, second):
            K = to_index(k[a] + k[b])
            if K != zero:
                routes.setdefault(K, []).append((a, b))
    return routes


def _pair_sums(fa, fb, routes_a, routes_b, k, multipole_list):
    """S and its disconnected part D for map a's pair against map b's pair, per multipole:
    every quadrilateral with K != 0, and those whose legs pair up either way, once."""
    unit = lambda idx: k[idx] / np.linalg.norm(k[idx])
    out = {ch: np.zeros(2, complex) for ch in multipole_list}
    for K, first in routes_a.items():
        second = routes_b.get(K)
        if not second:
            continue
        p1 = np.array([unit(a) for a, _ in first])
        p2 = np.array([unit(b) for _, b in first])
        p3 = np.array([unit(a) for a, _ in second])
        prod_a = np.array([fa[a] * fa[b] for a, b in first])
        prod_b = np.array([fb[a] * fb[b] for a, b in second])
        match = np.array(
            [[(c, d) == (a, b) or (c, d) == (b, a) for c, d in second] for a, b in first]
        )
        n, m, dim = len(first), len(second), p1.shape[-1]
        A = np.broadcast_to(p1[:, None], (n, m, dim))
        B = np.broadcast_to(p2[:, None], (n, m, dim))
        C = np.broadcast_to(p3[None, :], (n, m, dim))
        terms = prod_a[:, None] * np.conj(prod_b)[None, :]
        for ch in multipole_list:
            evaluate = _evaluate_basis_function_2d if len(ch) == 4 else _evaluate_basis_function
            P = evaluate(ch, A, B, C)
            out[ch] += [np.sum(terms * P), np.sum(terms * P * match)]
    return out


def brute_force_multipoles_general(x1, x2, configuration, multipole_list, shell_width=None):
    """Any configuration (k1, k2, k3, k4): map 1's legs p1, p2 on k1, k2 and map 2's legs
    p3, p4 on k3, k4, across the same K != 0. Returns {multipole: array([cross, self_1, self_2,
    disconnected_cross, disconnected_1, disconnected_2])}, real or imaginary part as above."""
    shape = x1.shape
    shell, k = full_grid_shells(shape, shell_width)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    k1, k2, k3, k4 = configuration
    r12_1 = _routes(shell, k, shape, k1, k2)
    r34 = _routes(shell, k, shape, k3, k4)
    cross = _pair_sums(f1, f2, r12_1, r34, k, multipole_list)
    self_1 = _pair_sums(f1, f1, r12_1, r12_1, k, multipole_list)
    self_2 = _pair_sums(f2, f2, r34, r34, k, multipole_list)
    out = {
        ch: np.array(
            [cross[ch][0], self_1[ch][0], self_2[ch][0], cross[ch][1], self_1[ch][1], self_2[ch][1]]
        )
        for ch in multipole_list
    }
    part = lambda ch, v: v.imag if (len(ch) == 3 and is_parity_odd(ch)) else v.real
    return {ch: part(ch, v) for ch, v in out.items()}


def brute_force_three_shell(x1, x2, k1, k2, k3, multipole_list, shell_width=None):
    """The three-shell form: map 1's legs on (k1, k2), map 2's p3 on k3 and p4 on any
    nonzero frequency. Cross and disconnected-cross sums for every multipole; each map's
    monopole self sums, each over every K its own pair map reaches."""
    shape = x1.shape
    shell, k = full_grid_shells(shape, shell_width)
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    r12 = _routes(shell, k, shape, k1, k2)
    r34 = _routes(shell, k, shape, k3, "all")
    r34_reached = {K: v for K, v in r34.items() if K in r12}
    cross = _pair_sums(f1, f2, r12, r34_reached, k, multipole_list)
    monopole = (0, 0, 0, "cos") if len(shape) == 2 else (0, 0, 0)
    self_1 = _pair_sums(f1, f1, r12, r12, k, [monopole])[monopole]
    self_2 = _pair_sums(f2, f2, r34, r34, k, [monopole])[monopole]  # over every K it reaches
    # parity-odd sums are imaginary in 3D; in 2D, reversing every leg is a rotation: real
    part = lambda ch, v: v.imag if (len(ch) == 3 and is_parity_odd(ch)) else v.real
    return (
        {ch: np.array([part(ch, cross[ch][0]), part(ch, cross[ch][1])]) for ch in multipole_list},
        np.array([self_1[0].real, self_2[0].real, self_1[1].real, self_2[1].real]),
    )
