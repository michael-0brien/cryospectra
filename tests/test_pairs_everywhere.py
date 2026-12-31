"""`pairs` works the same way on every estimator and front end: pairs give the sums of single
calls, `BatchSizes.pair` changes nothing, and blocks joined with `concatenate_sums` give the
sums of the whole stack."""

import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import BatchSizes, ExecutionOptions


SHAPE = (16, 16, 16)
BASIS = cryospectra.HarmonicBasis(max_l=2, max_L=2)
PAIRS = (np.array([0, 0, 1, 2, 3]), np.array([1, 3, 2, 2, 0]))  # with a repeat and (2, 2)
OPTIONS = [
    ExecutionOptions(),
    ExecutionOptions(batch_sizes=BatchSizes(pair=2)),
    ExecutionOptions(batch_sizes=BatchSizes(pair=64)),
]


def _stack(n=4, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(SHAPE)
    maps = [base + 0.7 * rng.standard_normal(SHAPE) for _ in range(n)]
    return jnp.fft.rfftn(jnp.asarray(maps), axes=(1, 2, 3))


def _close(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = np.nanmax(np.abs(expected)) if np.isfinite(expected).any() else 1.0
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12 * scale, equal_nan=True)


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize(
    "make",
    [
        lambda grid, options: cryospectra.BinnedPowerspectrum(grid, execution=options),
        lambda grid, options: cryospectra.MultipolePowerspectrum(grid, BASIS, execution=options),
    ],
    ids=["binned", "multipole"],
)
def test_power_pairs_are_single_calls(make, options):
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack()
    other = _stack(seed=1)
    estimator = make(grid, options)
    within = estimator(stack, None, pairs=PAIRS)
    between = estimator(stack, other, pairs=PAIRS, ids=(np.arange(10, 14), np.arange(20, 24)))
    for k, (i, j) in enumerate(zip(*PAIRS, strict=True)):
        one, two = estimator(stack[i], stack[j]), estimator(stack[i], other[j])
        for name in ("cross", "self_1", "self_2"):
            _close(getattr(within, name)[k], getattr(one, name))
            _close(getattr(between, name)[k], getattr(two, name))
    np.testing.assert_array_equal(np.asarray(between.pair_1), 10 + PAIRS[0])
    np.testing.assert_array_equal(np.asarray(between.pair_2), 20 + PAIRS[1])


@pytest.mark.parametrize(
    "make",
    [
        lambda grid, options: cryospectra.BinnedFSC(grid, execution=options),
        lambda grid, options: cryospectra.BinnedTSC(
            grid, maximum_frequency=0.25, execution=options
        ),
        lambda grid, options: cryospectra.MultipoleFSC(grid, BASIS, execution=options),
    ],
    ids=["fsc", "tsc", "multipole-fsc"],
)
def test_front_ends_take_pairs_and_join_blocks(make):
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack(n=5)
    estimator = make(grid, ExecutionOptions(batch_sizes=BatchSizes(pair=2)))
    whole = estimator(stack)  # every pair of the stack, in triu order
    first, second = np.triu_indices(5, 1)
    # the same pairs, from two blocks: within block A, within block B, and between them
    a, b = np.arange(3), np.arange(3, 5)
    within_a = estimator(stack[a], pairs=np.triu_indices(3, 1), ids=(a, a))
    within_b = estimator(stack[b], pairs=np.triu_indices(2, 1), ids=(b, b))
    i, j = (x.ravel() for x in np.meshgrid(np.arange(3), np.arange(2), indexing="ij"))
    between = estimator(stack[a], stack[b], pairs=(i, j), ids=(a, b))
    joined = cryospectra.concatenate_sums([within_a, within_b, between])
    order = {
        (int(p), int(q)): k
        for k, (p, q) in enumerate(zip(joined.pair_1, joined.pair_2, strict=True))
    }
    index = np.asarray([order[(int(p), int(q))] for p, q in zip(first, second, strict=True)])
    for name in ("cross", "self_1", "self_2"):
        _close(np.asarray(getattr(joined, name))[index], getattr(whole, name))
    # two maps, as before
    for name in ("cross", "self_1", "self_2"):
        _close(getattr(estimator(stack[0], stack[1]), name), getattr(whole, name)[0])


def test_ids_need_pairs():
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack(n=2)
    with pytest.raises(ValueError, match="`ids`"):
        cryospectra.BinnedFSC(grid)(stack[0], stack[1], ids=(np.arange(1), np.arange(1)))


SIX = ("cross", "self_1", "self_2", "disconnected_cross", "disconnected_1", "disconnected_2")


@pytest.mark.parametrize("options", OPTIONS[:2])
def test_multipole_trispectrum_pairs_are_single_calls(options):
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack()
    basis = cryospectra.HarmonicBasis(max_l=1)
    estimator = cryospectra.MultipoleTrispectrum(
        grid, [1, 2, 2], [2, 2, 3], basis=basis, execution=options
    )
    sums = estimator(stack, None, pairs=PAIRS)
    assert sums.pair_axes == (0,) and sums.shell_pair_axes == (1,)
    singles = [estimator(stack[i], stack[j]) for i, j in zip(*PAIRS, strict=True)]
    for k, single in enumerate(singles):
        for name in SIX:
            _close(getattr(sums, name)[k], getattr(single, name))
    # regrouping keeps the pair axis: per pair, the regrouped single call
    grouped, total = sums.sum_shell_pairs(np.array([0, 1, 1])), sums.sum_shell_pairs()
    for k, single in enumerate(singles):
        for name in SIX:
            _close(getattr(grouped, name)[k], getattr(single.sum_shell_pairs([0, 1, 1]), name))
            _close(getattr(total, name)[k], getattr(single.sum_shell_pairs(), name))
    estimates = cryospectra.estimate_polyspectrum(sums, normalization="power")
    for k, single in enumerate(singles):
        _close(estimates[k], cryospectra.estimate_polyspectrum(single, normalization="power"))


def test_multipole_trispectrum_diagonal_keeps_pairs_and_blocks_join():
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack()
    basis = cryospectra.HarmonicBasis(max_l=1)
    estimator = cryospectra.MultipoleTrispectrum(
        grid, [1, 1, 2], [2, 2, 2], [1, 2, 2], [2, 1, 2], basis=basis
    )
    sums = estimator(stack, None, pairs=PAIRS)
    diagonal = sums.diagonal()
    for k, (i, j) in enumerate(zip(*PAIRS, strict=True)):
        single = estimator(stack[i], stack[j]).diagonal()
        for name in SIX:
            _close(getattr(diagonal, name)[k], getattr(single, name))
    halves = [
        estimator(stack, None, pairs=(PAIRS[0][:2], PAIRS[1][:2])),
        estimator(stack, None, pairs=(PAIRS[0][2:], PAIRS[1][2:])),
    ]
    joined = cryospectra.concatenate_sums(halves)
    for name in SIX:
        _close(getattr(joined, name), getattr(sums, name))
    np.testing.assert_array_equal(np.asarray(joined.pair_1), PAIRS[0])


BATCHED = ExecutionOptions(batch_sizes=BatchSizes(shell=2, pair=2, harmonic=2))


def test_one_shot_functions_take_execution():
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack()
    basis = cryospectra.HarmonicBasis(max_l=1)
    calls = [
        lambda e: cryospectra.powerspectrum(stack, grid, execution=e),
        lambda e: cryospectra.powerspectrum(stack, grid, basis=BASIS, execution=e),
        lambda e: cryospectra.bispectrum(stack, grid, 2, 2, 3, execution=e),
        lambda e: cryospectra.bispectrum(stack, grid, [1, 2], [2, 2], basis=basis, execution=e),
        lambda e: cryospectra.trispectrum(stack, grid, [1, 2], [2, 2], execution=e),
        lambda e: cryospectra.trispectrum(stack, grid, [1, 2], [2, 2], basis=basis, execution=e),
        lambda e: cryospectra.fsc(stack, None, grid, pairs=PAIRS, execution=e),
        lambda e: cryospectra.tsc(stack, None, grid, [1, 2], [2, 3], pairs=PAIRS, execution=e),
        lambda e: cryospectra.tsc(
            stack, None, grid, [1, 2], [2, 3], pairs=PAIRS, pairing="cross", execution=e
        ),
    ]
    for call in calls:
        _close(call(BATCHED), call(None))


def test_stacks_and_pairs_are_single_calls_in_the_functions():
    grid, stack = cryospectra.FrequencyGrid(SHAPE), _stack()
    basis = cryospectra.HarmonicBasis(max_l=1)
    stacked = cryospectra.trispectrum(stack, grid, [1, 2], [2, 2], basis=basis)
    for n, r in enumerate(stack):
        _close(stacked[n], cryospectra.trispectrum(r, grid, [1, 2], [2, 2], basis=basis))
    cross = cryospectra.tsc(stack, None, grid, [1, 2], [2, 3], pairs=PAIRS, pairing="cross")
    for k, (i, j) in enumerate(zip(*PAIRS, strict=True)):
        _close(
            cross[k],
            cryospectra.tsc(stack[i], stack[j], grid, [1, 2], [2, 3], pairing="cross"),
        )


@pytest.mark.parametrize("options", OPTIONS[:2])
@pytest.mark.parametrize(
    "make",
    [
        lambda grid, e: cryospectra.BinnedBispectrum(grid, [1, 2], [2, 2], [2, 3], execution=e),
        lambda grid, e: cryospectra.MultipoleBispectrum(
            grid, [1, 2], [2, 2], basis=BASIS, execution=e
        ),
    ],
    ids=["binned", "multipole"],
)
def test_bispectrum_pairs_are_single_calls(make, options):
    """Partner lists of different lengths, padded to one: (0: 1, 3), (1: 2), (2: 2), (3: 0)."""
    grid, stack, other = cryospectra.FrequencyGrid(SHAPE), _stack(), _stack(seed=1)
    estimator = make(grid, options)
    within, between = estimator(stack, None, pairs=PAIRS), estimator(stack, other, pairs=PAIRS)
    for k, (i, j) in enumerate(zip(*PAIRS, strict=True)):
        one, two = estimator(stack[i], stack[i], stack[j]), estimator(stack[i], stack[i], other[j])
        for name in ("cross", "self_1", "self_2"):
            _close(getattr(within, name)[k], getattr(one, name))
            _close(getattr(between, name)[k], getattr(two, name))
