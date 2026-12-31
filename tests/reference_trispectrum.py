"""Brute-force sums over quadrilaterals for general configurations, for tests."""

import itertools

import numpy as np


def full_shells(grid):
    shape, half = grid.real_shape, np.asarray(grid.shell_indices)
    out = np.empty(shape, int)
    for k in itertools.product(*[range(n) for n in shape]):
        source = (
            k if k[-1] <= shape[-1] // 2 else tuple((-x) % n for x, n in zip(k, shape, strict=True))
        )
        out[k] = half[source]
    return out


def brute(x1, x2, grid, a, b, c, d):
    """Sum over quadrilaterals p1 + p2 = p3 + p4 = K of F1(p1) F1(p2) F2*(p3) F2*(p4),
    per |K| bin, and their number."""
    shape = grid.real_shape
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    shells = full_shells(grid)
    freq = np.stack(np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij"), -1)
    q = [np.zeros(shape, complex) for _ in range(2)]
    paths = [np.zeros(shape) for _ in range(2)]
    for slot, (f, s, t) in enumerate(((f1, a, b), (f2, c, d))):
        for k1 in map(tuple, np.argwhere(shells == s)):
            for k2 in map(tuple, np.argwhere(shells == t)):
                kk = tuple(int(v) % n for v, n in zip(freq[k1] + freq[k2], shape, strict=True))
                q[slot][kk] += f[k1] * f[k2]
                paths[slot][kk] += 1
    out = np.zeros(grid.n_shells)
    counts = np.zeros(grid.n_shells)
    for kk in np.ndindex(*shape):
        if shells[kk] < grid.n_shells:
            out[shells[kk]] += (q[0][kk] * np.conj(q[1][kk])).real
            counts[shells[kk]] += paths[0][kk] * paths[1][kk]
    return out, counts


def brute_disconnected(x1, x2, grid, a, b, c, d):
    """The disconnected part of `brute`: quadrilaterals whose legs pair up, either
    (p3, p4) = (p1, p2) or (p3, p4) = (p2, p1), each counted once, per |K| bin."""
    shape = grid.real_shape
    f1, f2 = np.fft.fftn(x1), np.fft.fftn(x2)
    shells = full_shells(grid)
    freq = np.stack(np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij"), -1)
    paths = [{}, {}]  # K -> set of (p, q) index tuples
    for slot, (s, t) in enumerate(((a, b), (c, d))):
        for k1 in map(tuple, np.argwhere(shells == s)):
            for k2 in map(tuple, np.argwhere(shells == t)):
                kk = tuple(int(v) % n for v, n in zip(freq[k1] + freq[k2], shape, strict=True))
                paths[slot].setdefault(kk, set()).add((k1, k2))
    out = np.zeros(grid.n_shells)
    counts = np.zeros(grid.n_shells)
    for kk, first in paths[0].items():
        if shells[kk] >= grid.n_shells:
            continue
        second = paths[1].get(kk, set())
        for p1, p2 in first:
            for p3, p4 in {(p1, p2), (p2, p1)}:
                if (p3, p4) in second:
                    out[shells[kk]] += (f1[p1] * f1[p2] * np.conj(f2[p3]) * np.conj(f2[p4])).real
                    counts[shells[kk]] += 1
    return out, counts


def _pair_sums(fields, grid, slots):
    """For each slot, a pair of shells (s, t): the grid points of every pair, by their sum."""
    shape = grid.real_shape
    shells = full_shells(grid)
    freq = np.stack(np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij"), -1)
    out = []
    for s, t in slots:
        paths = {}
        for k1 in map(tuple, np.argwhere(shells == s)):
            for k2 in map(tuple, np.argwhere(shells == t)):
                kk = tuple(int(v) % n for v, n in zip(freq[k1] + freq[k2], shape, strict=True))
                paths.setdefault(kk, []).append((k1, k2))
        out.append(paths)
    return shells, out


def brute_four(xs, grid, a, b, c, d):
    """With one map per leg: the sum over quadrilaterals of F1(p1) F2(p2) F3*(p3) F4*(p4)
    per |K| bin, and the same over the disconnected quadrilaterals only (legs 3 and 4
    equal to legs 1 and 2 as grid points, in either order, each counted once)."""
    f = [np.fft.fftn(x) for x in xs]
    shells, (first, second) = _pair_sums(f, grid, [(a, b), (c, d)])
    total, disconnected = np.zeros(grid.n_shells), np.zeros(grid.n_shells)
    for kk, left in first.items():
        if shells[kk] >= grid.n_shells:
            continue
        right = second.get(kk, [])
        q12 = sum(f[0][p1] * f[1][p2] for p1, p2 in left)
        q34 = sum(f[2][p3] * f[3][p4] for p3, p4 in right)
        total[shells[kk]] += (q12 * np.conj(q34)).real
        right_set = set(right)
        for p1, p2 in left:
            for p3, p4 in {(p1, p2), (p2, p1)}:
                if (p3, p4) in right_set:
                    value = f[0][p1] * f[1][p2] * np.conj(f[2][p3]) * np.conj(f[3][p4])
                    disconnected[shells[kk]] += value.real
    return total, disconnected
