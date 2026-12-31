"""Brute-force sums over triangles, for tests."""

import itertools
import math

import jax
import numpy as np


jax.config.update("jax_enable_x64", True)


def full_shell_indices(grid):
    """Shell of every full-grid mode, from the rfft half-grid by Hermitian symmetry."""
    shape = grid.real_shape
    idx = np.asarray(grid.shell_indices)
    out = np.empty(shape, int)
    for k in itertools.product(*[range(n) for n in shape]):
        if k[-1] <= shape[-1] // 2:
            out[k] = idx[k]
        else:
            out[k] = idx[tuple((-kk) % n for kk, n in zip(k, shape, strict=True))]
    return out


def multipole_value(p1, p2, multipole, n_dims):
    u1, u2 = p1 / np.linalg.norm(p1), p2 / np.linalg.norm(p2)
    if n_dims == 3:
        c = float(u1 @ u2)
        l = multipole
        P = [1.0, c, 0.5 * (3 * c * c - 1)][l]
        return math.sqrt(2 * l + 1) * P
    l, kind = multipole
    d = math.atan2(u1[1], u1[0]) - math.atan2(u2[1], u2[0])
    return 1.0 if l == 0 else math.sqrt(2) * (math.cos(l * d) if kind == "cos" else math.sin(l * d))


def brute(fields, grid, a, b, c=None, multipole=None):
    shape = grid.real_shape
    n_dims = len(shape)
    F = [np.fft.fftn(f) for f in fields]
    shells = full_shell_indices(grid)
    freq = np.stack(
        np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij"), -1
    )  # integer frequencies
    # components ordered (x, y, z) in cryospectra: reverse the array axes
    modes = lambda s: [tuple(k) for k in np.argwhere(shells == s)]
    total, count = 0.0, 0
    for k1 in modes(a):
        for k2 in modes(b):
            v1, v2 = freq[k1], freq[k2]
            kk = tuple(int(x) % n for x, n in zip(v1 + v2, shape, strict=True))
            if c is not None and shells[kk] != c:
                continue
            if c is None and shells[kk] >= grid.n_shells:
                continue  # every K inside the shells
            w = 1.0 if multipole is None else multipole_value(v1[::-1], v2[::-1], multipole, n_dims)
            total += w * (F[0][k1] * F[1][k2] * np.conj(F[2][kk])).real
            count += 1
    return total, count
