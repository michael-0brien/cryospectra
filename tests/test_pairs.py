"""Many pairs of inputs in one call, stored shells, axis properties, and grouping."""

import jax.numpy as jnp
import numpy as np
import pytest

import _legacy as legacy


SHAPE = (16, 16, 16)
FIELDS = (
    "cross",
    "self_1",
    "self_2",
    "disconnected_cross",
    "disconnected_1",
    "disconnected_2",
    "n_quadrilaterals",
    "n_disconnected",
)


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    stack = jnp.stack([jnp.fft.rfftn(rng.standard_normal(SHAPE)) for _ in range(4)])
    other = jnp.stack([jnp.fft.rfftn(rng.standard_normal(SHAPE)) for _ in range(2)])
    radial = legacy.make_radial_frequencies(SHAPE)
    s1, s2 = legacy.make_valid_shell_pairs(stack.shape[1:], first_shell=1)
    return stack, other, radial, s1, s2


def _assert_matches_single_pairs(result, pairs, stack_1, stack_2, radial, s1, s2):
    for k, (i, j) in enumerate(zip(*pairs, strict=True)):
        single = legacy.compute_4fsc(stack_1[i], stack_2[j], radial, s1, s2, 1.5, real_shape=SHAPE)
        for name in FIELDS:
            np.testing.assert_allclose(
                getattr(result, name)[k], getattr(single, name), rtol=1e-9, atol=1e-12
            )


def test_pairs_within_one_stack_match_single_pairs(setup):
    stack, _, radial, s1, s2 = setup
    pairs = np.triu_indices(4, 1)  # every pair once, no diagonal
    result = legacy.compute_4fsc(stack, None, radial, s1, s2, 1.5, real_shape=SHAPE, pairs=pairs)
    assert result.cross.shape == (6, len(s1), result.wavevector_bins.size)
    _assert_matches_single_pairs(result, pairs, stack, stack, radial, s1, s2)
    np.testing.assert_array_equal(result.pair_1, pairs[0])


def test_pairs_across_two_stacks_and_their_identifiers(setup):
    stack, other, radial, s1, s2 = setup
    pairs = (np.array([0, 3, 1]), np.array([1, 0, 1]))
    result = legacy.compute_4fsc(
        stack,
        other,
        radial,
        s1,
        s2,
        1.5,
        real_shape=SHAPE,
        pairs=pairs,
        ids=(np.arange(10, 14), np.arange(20, 22)),
    )
    _assert_matches_single_pairs(result, pairs, stack, other, radial, s1, s2)
    assert result.pair_1.tolist() == [10, 13, 11] and result.pair_2.tolist() == [21, 20, 21]


def test_axis_properties(setup):
    stack, _, radial, s1, s2 = setup
    single = legacy.compute_4fsc(stack[0], stack[1], radial, s1, s2, real_shape=SHAPE)
    assert (single.pair_axes, single.shell_pair_axes, single.wavevector_axis) == (
        (),
        (0,),
        1,
    )
    many = legacy.compute_4fsc(
        stack, None, radial, s1, s2, real_shape=SHAPE, pairs=np.triu_indices(4, 1)
    )
    assert (many.pair_axes, many.shell_pair_axes, many.wavevector_axis) == ((0,), (1,), 2)
    summed = many.sum_shell_pairs().sum_wavevector_bins()
    assert (summed.pair_axes, summed.shell_pair_axes, summed.wavevector_axis) == (
        (0,),
        (),
        None,
    )


def test_grouping_both_axes(setup):
    stack, _, radial, s1, s2 = setup
    result = legacy.compute_4fsc(
        stack, None, radial, s1, s2, real_shape=SHAPE, pairs=np.triu_indices(4, 1)
    )
    n_pairs, n_bins = len(s1), result.wavevector_bins.size
    reachable = np.asarray(result.n_quadrilaterals) > 0
    cross = np.where(reachable, np.asarray(result.cross), 0.0)
    shells = result.sum_shell_pairs(np.where(np.arange(n_pairs) == 0, 0, 1))
    np.testing.assert_allclose(shells.cross[:, 1], cross[:, 1:].sum(1))
    np.testing.assert_allclose(shells.shell_1[1], np.mean(np.asarray(result.shell_1)[1:]))
    left_out = result.sum_shell_pairs(np.where(np.arange(n_pairs) == 0, 0, -1))
    np.testing.assert_allclose(left_out.cross[:, 0], cross[:, 0])
    bins = result.sum_wavevector_bins(np.arange(n_bins) % 2)
    np.testing.assert_allclose(bins.cross[..., 0], cross[..., 0::2].sum(-1))
    np.testing.assert_allclose(result.sum_wavevector_bins().cross, cross.sum(-1))


def test_clear_errors(setup):
    stack, _, radial, s1, s2 = setup
    # one input fills all four legs: the same as passing it twice
    one = legacy.compute_4fsc(stack[0], None, radial, s1, s2, real_shape=SHAPE)
    twice = legacy.compute_4fsc(stack[0], stack[0], radial, s1, s2, real_shape=SHAPE)
    np.testing.assert_allclose(one.cross, twice.cross, rtol=1e-12)
    with pytest.raises(NotImplementedError, match="leg_angle_order"):
        legacy.compute_4fsc(
            stack,
            None,
            radial,
            s1,
            s2,
            real_shape=SHAPE,
            pairs=np.triu_indices(4, 1),
            frequencies=legacy.make_frequencies(SHAPE),
            leg_angle_order=2,
        )
    summed = legacy.compute_4fsc(
        stack[0], stack[1], radial, s1, s2, real_shape=SHAPE
    ).sum_wavevector_bins()
    with pytest.raises(ValueError, match="already been summed"):
        summed.sum_wavevector_bins()
