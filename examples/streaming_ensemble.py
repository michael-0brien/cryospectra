"""An ensemble too large to hold in memory: load blocks from disk, compare every pair of
maps once, join the results, and read correlations between maps.

cryospectra does not load files or chunk: each call computes exactly what it is given. Loading,
blocking and scheduling are the caller's, as here.
"""

import itertools
import pathlib
import tempfile

import jax.numpy as jnp
import numpy as np

import cryospectra
from cryospectra import BinnedTrispectrum, concatenate_sums


SHAPE, BLOCK = (32, 32, 32), 4


def write_ensemble(folder: pathlib.Path, n_maps: int = 12) -> list[pathlib.Path]:
    """Synthetic maps of two kinds (blobs, with and without an extra lobe), saved as .npy."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in SHAPE], indexing="ij"), -1)
    centres = rng.uniform(10, 22, (30, 3))
    lobe = rng.uniform(3, 8, (8, 3)) + np.array([0.0, 12.0, 12.0])
    paths = []
    for k in range(n_maps):
        moved = centres + rng.normal(0, 0.25, centres.shape)  # small variations within a kind
        extra = list(lobe) if k % 2 else []  # a second component, bound to half of the maps
        density = sum(np.exp(-np.sum((grid - c) ** 2, -1) / 4.0) for c in [*moved, *extra])
        path = folder / f"map_{k:03d}.npy"
        np.save(path, (density + 0.02 * rng.standard_normal(SHAPE)).astype(np.float32))
        paths.append(path)
    return paths


def load(paths: list[pathlib.Path]) -> jnp.ndarray:
    return jnp.stack([jnp.fft.rfftn(jnp.asarray(np.load(p))) for p in paths])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_ensemble(pathlib.Path(tmp))
        grid = cryospectra.FrequencyGrid(SHAPE, grid_spacing=1.5)
        shell_1, shell_2 = grid.valid_shell_pairs(first_shell=1)
        estimator = BinnedTrispectrum(
            grid, shell_1, shell_2
        )  # configured once, reused for every block

        blocks = [list(range(i, min(i + BLOCK, len(paths)))) for i in range(0, len(paths), BLOCK)]
        results = []
        for a, b in itertools.combinations_with_replacement(range(len(blocks)), 2):
            ids_a, ids_b = np.asarray(blocks[a]), np.asarray(blocks[b])
            stack_a = load([paths[i] for i in ids_a])
            if a == b:  # pairs within a block, each once
                pairs = np.triu_indices(len(ids_a), 1)
                results.append(estimator(stack_a, None, pairs=pairs, ids=(ids_a, ids_a)))
            else:  # every pair between two blocks
                stack_b = load([paths[i] for i in ids_b])
                i, j = np.meshgrid(np.arange(len(ids_a)), np.arange(len(ids_b)), indexing="ij")
                results.append(
                    estimator(stack_a, stack_b, pairs=(i.ravel(), j.ravel()), ids=(ids_a, ids_b))
                )
        sums = concatenate_sums(results)
        print(
            f"{len(sums.pair_1)} pairs of {len(paths)} maps, from {len(results)} block computations"
        )

        # one set of sums, many tables of correlations: each weight is a cheap reweighting
        def correlations(weight=None):
            rho = cryospectra.pool_correlation(sums, weight)
            return cryospectra.pair_matrix(rho, sums, diagonal=1.0)

        uniform, coarse = correlations(), correlations(lambda k: k <= 0.06)
        # the two kinds of map (odd ids carry an extra lobe): more alike within a kind than across
        kind = np.arange(len(coarse)) % 2
        same = (kind[:, None] == kind[None, :]) & ~np.eye(len(kind), dtype=bool)
        across = kind[:, None] != kind[None, :]
        for name, c in (("uniform", uniform), ("coarse", coarse)):
            c = np.asarray(c)
            print(
                f"{name:8s} weights: mean correlation within a kind {np.nanmean(c[same]):.3f}, "
                f"across kinds {np.nanmean(c[across]):.3f}"
            )


if __name__ == "__main__":
    main()
