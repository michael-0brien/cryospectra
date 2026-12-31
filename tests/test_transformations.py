"""cryospectra under the JAX transformations a user applies downstream: jit, vmap, grad and
sharding."""

import os
import subprocess
import sys
import textwrap

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import cryospectra
from cryospectra import HarmonicBasis


DEGREE_1 = HarmonicBasis(max_l=1)
DEGREE_2 = HarmonicBasis(max_l=2)


SHAPE = (16, 16, 16)


@pytest.fixture(scope="module")
def setting():
    from test_invariances import _blobs

    # a structured, protein-like map: a substantial connected part, as the TSC expects
    rng = np.random.default_rng(121)
    x1 = _blobs(SHAPE, 121) + 0.05 * rng.standard_normal(SHAPE)
    x2 = x1 + 0.05 * rng.standard_normal(SHAPE)
    grid = cryospectra.FrequencyGrid(SHAPE)
    estimators = {
        "fsc": (cryospectra.BinnedPowerspectrum(grid), {}),
        "bispectrum": (cryospectra.BinnedBispectrum(grid, [1, 2], [2, 2], [2, 3]), {}),
        "bispectrum multipoles": (cryospectra.MultipoleBispectrum(grid, [1, 2], [2, 3]), {}),
        "tsc": (cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3], parity="both"), {}),
        "tsc connected": (cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3]), {"connected": True}),
        "tsc odd": (
            cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3], parity="both"),
            {"parity": "odd"},
        ),
        "trispectrum general": (cryospectra.BinnedTrispectrum(grid, 1, 2, 2, 3), {}),
        "tsc multipoles": (
            cryospectra.MultipoleTrispectrum(grid, [1, 2], [2, 3], basis=DEGREE_1),
            {},
        ),
        "trispectrum three-shell": (
            cryospectra.MultipoleTrispectrum(grid, 1, 1, 1, basis=DEGREE_1),
            {},
        ),
    }
    return grid, x1, x2, estimators


def _apply(estimator, a, b):
    if isinstance(estimator, (cryospectra.BinnedBispectrum, cryospectra.MultipoleBispectrum)):
        return estimator(a, a, b)
    return estimator(a, b)


def _normalized(sums, connected=False, parity="even"):
    """The polyspectrum normalized by power: multipole coefficients, the parity-odd trispectrum."""
    return cryospectra.estimate_polyspectrum(
        sums, normalization="power", connected=connected, parity=parity
    )


def _is_diagonal(estimator):
    if getattr(estimator, "shell_3", None) is None:
        return True
    same = np.asarray(estimator.shell_3) == np.asarray(estimator.shell_1)
    return bool(np.all(same & (np.asarray(estimator.shell_4) == np.asarray(estimator.shell_2))))


def _reader(estimator, options):
    """Shell correlations where they exist; otherwise the polyspectrum normalized by power
    (bispectra, multipoles, the parity-odd trispectrum, and trispectra off the diagonal)."""
    parity = options.get("parity", "even")
    strict = (
        isinstance(estimator, (cryospectra.BinnedPowerspectrum, cryospectra.BinnedTrispectrum))
        and _is_diagonal(estimator)
        and parity == "even"
    )
    if strict:
        return lambda sums: cryospectra.correlate_shells(
            sums, **{k: v for k, v in options.items() if k != "parity"}
        )
    if isinstance(estimator, cryospectra.BinnedTrispectrum):
        return lambda sums: _normalized(sums, options.get("connected", False), parity)
    return lambda sums: _normalized(sums, options.get("connected", False))


def _pipeline(estimator, options):
    reader = _reader(estimator, options)

    def run(x1, x2):
        return reader(_apply(estimator, jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)))

    return run


def test_jit(setting):
    _, x1, x2, estimators = setting
    for name, (estimator, options) in estimators.items():
        run = _pipeline(estimator, options)
        np.testing.assert_allclose(
            jax.jit(run)(x1, x2),
            expected := run(x1, x2),
            rtol=1e-10,
            atol=1e-10 * float(np.nanmax(np.abs(expected))),  # spectra: entries near zero
            equal_nan=True,
            err_msg=name,
        )


def test_estimators_can_be_passed_to_filter_jit(setting):
    _, x1, x2, estimators = setting

    @eqx.filter_jit
    def run(estimator, options, a, b):
        return _reader(estimator, options)(_apply(estimator, jnp.fft.rfftn(a), jnp.fft.rfftn(b)))

    for name, (estimator, options) in estimators.items():
        np.testing.assert_allclose(
            run(estimator, options, x1, x2),
            expected := _pipeline(estimator, options)(x1, x2),
            rtol=1e-10,
            atol=1e-10 * float(np.nanmax(np.abs(expected))),  # spectra: entries near zero
            equal_nan=True,
            err_msg=name,
        )


def test_vmap(setting):
    _, x1, x2, estimators = setting
    rng = np.random.default_rng(122)
    batch_1 = jnp.stack([x1, x1 + 0.1 * rng.standard_normal(SHAPE), x2])
    batch_2 = jnp.stack([x2, x1, x1 + 0.2 * rng.standard_normal(SHAPE)])
    for name, (estimator, options) in estimators.items():
        run = _pipeline(estimator, options)
        mapped = jax.vmap(run)(batch_1, batch_2)
        looped = jnp.stack([run(a, b) for a, b in zip(batch_1, batch_2, strict=True)])
        scale = float(jnp.nanmax(jnp.abs(looped)))
        np.testing.assert_allclose(
            mapped, looped, rtol=1e-9, atol=1e-12 * scale, equal_nan=True, err_msg=name
        )


def test_grad_is_finite_and_matches_finite_differences(setting):
    _, x1, x2, estimators = setting
    rng = np.random.default_rng(123)
    direction = rng.standard_normal(SHAPE)
    for name, (estimator, options) in estimators.items():
        run = _pipeline(estimator, options)

        def loss(x, run=run):
            values = run(x, x2)
            return jnp.sum(jnp.where(jnp.isfinite(values), values, 0.0))  # masked entries: nan

        gradient = jax.grad(loss)(jnp.asarray(x1))
        assert np.all(np.isfinite(np.asarray(gradient))), name
        h = 1e-5
        numeric = (loss(x1 + h * direction) - loss(x1 - h * direction)) / (2 * h)
        analytic = float(jnp.sum(gradient * direction))
        np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-8, err_msg=name)


def test_sharded_stacks():
    # four simulated devices: a stack of maps sharded along its first axis, through pairs
    # and through vmap, gives the same values as on one device
    script = textwrap.dedent(
        """
        import jax, jax.numpy as jnp, numpy as np, cryospectra
        from jax.sharding import Mesh, NamedSharding, PartitionSpec
        import cryospectra as est

        assert len(jax.devices()) == 4
        rng = np.random.default_rng(124)
        maps = jnp.asarray(rng.standard_normal((8, 16, 16, 16)), jnp.float32)
        mesh = Mesh(np.array(jax.devices()), ("maps",))
        sharded = jax.device_put(maps, NamedSharding(mesh, PartitionSpec("maps")))
        grid = cryospectra.FrequencyGrid((16, 16, 16))
        estimator = cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3], parity="both")
        i, j = np.triu_indices(8, 1)
        def pairs(m):
            r = jnp.fft.rfftn(m, axes=(1, 2, 3))
            return cryospectra.correlate_shells(estimator(r, None, pairs=(i, j)))
        def mapped(m):
            def odd(a, b):
                sums = estimator(jnp.fft.rfftn(a), jnp.fft.rfftn(b))
                return cryospectra.estimate_polyspectrum(
                    sums, normalization="power", connected=False, parity="odd"
                )
            return jax.vmap(odd)(m[:-1], m[1:])
        for fn in (pairs, mapped):
            a, b = jax.jit(fn)(sharded), fn(maps)
            np.testing.assert_allclose(
                np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-6, equal_nan=True
            )
        print("ok")
        """
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",  # the forced devices are CPU devices, even beside a GPU
        XLA_FLAGS="--xla_force_host_platform_device_count=4",
        JAX_ENABLE_X64="0",
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=280
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-3000:]


def test_grad_stays_finite_where_entries_are_masked_or_degenerate(setting):
    # undefined entries (unreachable bins, masked connected bins, bins of disconnected
    # quadrilaterals only, an identically zero odd part) must not poison gradients
    grid, x1, x2, _ = setting
    cases = [
        (cryospectra.BinnedTrispectrum(grid, 1, 3, 2, 2), {}),
        (cryospectra.BinnedTrispectrum(grid, [1, 2, 1], [2, 3, 1]), {"connected": True}),
        (
            cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3]),
            {"connected": True, "minimum_connected_fraction": 0.9},
        ),
        (
            cryospectra.BinnedTrispectrum(grid, 1, 1, 1, 1),
            {"connected": True, "minimum_connected_fraction": 0.0},
        ),
        (cryospectra.BinnedTrispectrum(grid, 1, 1, parity="both"), {"parity": "odd"}),
    ]
    for estimator, options in cases:
        run = _pipeline(estimator, options)
        assert not np.all(np.isfinite(np.asarray(run(x1, x2))))  # some entries are undefined

        def loss(x, run=run):
            values = run(x, x2)
            return jnp.sum(jnp.where(jnp.isfinite(values), values, 0.0))

        assert np.all(np.isfinite(np.asarray(jax.grad(loss)(jnp.asarray(x1))))), options


def test_top_level_functions_under_transformations(setting):
    grid, x1, x2, _ = setting
    r2 = jnp.fft.rfftn(x2)
    k1, k2 = np.array([1, 2]), np.array([2, 3])
    functions = {
        "fsc": lambda r: cryospectra.fsc(r, r2, grid),
        "powerspectrum": lambda r: cryospectra.powerspectrum(r, grid),
        "bispectrum multipoles": lambda r: cryospectra.bispectrum(r, grid, k1, k2, basis=DEGREE_2),
        "bispectrum": lambda r: cryospectra.bispectrum(r, grid, k1, k2, [2, 3]),
        "tsc": lambda r: cryospectra.tsc(r, r2, grid, k1, k2, connected=True),
        "tsc odd": lambda r: _normalized(
            cryospectra.BinnedTrispectrum(grid, k1, k2, parity="both")(r, r2), parity="odd"
        ),
        "tsc cross": lambda r: cryospectra.tsc(r, r2, grid, k1, k2, pairing="cross"),
        "trispectrum general": lambda r: cryospectra.trispectrum(r, grid, 1, 2, 2, 3),
        "tsc multipoles": lambda r: _normalized(
            cryospectra.MultipoleTrispectrum(grid, k1, k2, basis=DEGREE_1)(r, r2)
        ),
        "trispectrum": lambda r: cryospectra.trispectrum(r, grid, k1, k2),
    }
    stack = jnp.stack([jnp.asarray(x1), jnp.asarray(x2)])
    for name, fn in functions.items():

        def run(x, fn=fn):
            return fn(jnp.fft.rfftn(x))

        eager = run(jnp.asarray(x1))
        floor = 1e-10 * float(jnp.nanmax(jnp.abs(eager)))  # rounding, against the scale
        np.testing.assert_allclose(
            jax.jit(run)(x1), eager, rtol=1e-9, atol=floor, equal_nan=True, err_msg=name
        )
        mapped = jax.vmap(run)(stack)
        np.testing.assert_allclose(
            mapped[0], eager, rtol=1e-9, atol=floor, equal_nan=True, err_msg=name
        )

        def loss(x, run=run):
            values = run(x)
            return jnp.sum(jnp.where(jnp.isfinite(values), values, 0.0))

        assert np.all(np.isfinite(np.asarray(jax.grad(loss)(jnp.asarray(x1))))), name
    # equinox.filter_jit: Python ints and tuples are static
    tsc = eqx.filter_jit(cryospectra.tsc)
    np.testing.assert_allclose(
        tsc(jnp.fft.rfftn(x1), r2, grid, (1, 2), (2, 3)),
        cryospectra.tsc(jnp.fft.rfftn(x1), r2, grid, k1, k2),
        rtol=1e-10,
        equal_nan=True,
    )


def test_traced_shells_and_pairs_raise_a_clear_error(setting):
    grid, x1, x2, _ = setting
    r1, r2 = jnp.fft.rfftn(x1), jnp.fft.rfftn(x2)
    with pytest.raises(TypeError, match="must be concrete"):
        jax.jit(lambda a, b, k: cryospectra.tsc(a, b, grid, k, k + 1))(r1, r2, np.array([1, 2]))
    with pytest.raises(TypeError, match="must be concrete"):
        eqx.filter_jit(cryospectra.bispectrum)(
            r1, grid, np.array([1]), np.array([2]), np.array([2])
        )
    estimator = cryospectra.BinnedTrispectrum(grid, 1, 2)
    with pytest.raises(TypeError, match="must be concrete"):
        jax.jit(lambda s, i, j: estimator(s, None, pairs=(i, j)))(
            jnp.stack([r1, r2]), np.array([0]), np.array([1])
        )


def test_no_grid_sized_constants_are_captured():
    # Grid arrays are generated in the program from index ranges, never captured, so even with
    # every captured array embedded (JAX's behaviour before 0.12.1, forced here) a compiled
    # pipeline stays small. The control captures one grid-sized array and must not.
    script = textwrap.dedent(
        """
        import jax, jax.numpy as jnp, numpy as np, cryospectra
        try:  # embed every captured array; JAX before 0.12.1 already does, without this option
            jax.config.update("jax_embedded_constants_max_bytes", 10**12)
        except (AttributeError, ValueError):
            pass
        import cryospectra as est
        from cryospectra import HarmonicBasis
        DEGREE_1 = HarmonicBasis(max_l=1)

        shape = (64, 64, 64)
        grid = cryospectra.FrequencyGrid(shape)
        x = jax.ShapeDtypeStruct(shape, jnp.float32)
        pipelines = {
            "fsc": lambda a: cryospectra.fsc(jnp.fft.rfftn(a), jnp.fft.rfftn(a), grid),
            "tsc": lambda a: cryospectra.tsc(
                jnp.fft.rfftn(a), jnp.fft.rfftn(a), grid, [2, 3], [3, 4], connected=True
            ),
            "tsc odd": lambda a: cryospectra.estimate_polyspectrum(
                cryospectra.BinnedTrispectrum(grid, 2, 3, parity="both")(
                    jnp.fft.rfftn(a), jnp.fft.rfftn(a)
                ), normalization="power", connected=False, parity="odd"
            ),
            "bispectrum": lambda a: cryospectra.bispectrum(jnp.fft.rfftn(a), grid, 2, 3, 4),
            "multipoles": lambda a: cryospectra.estimate_polyspectrum(
                cryospectra.MultipoleTrispectrum(grid, 2, 3, basis=DEGREE_1)(
                    jnp.fft.rfftn(a), jnp.fft.rfftn(a)
                ), normalization="power", connected=False
            ),
            "three-shell": lambda a: cryospectra.estimate_polyspectrum(
                cryospectra.MultipoleTrispectrum(grid, 2, 3, 2, basis=DEGREE_1)(
                    jnp.fft.rfftn(a), jnp.fft.rfftn(a)
                )
            ),
        }
        sizes = {name: len(jax.jit(f).lower(x).as_text()) for name, f in pipelines.items()}
        captured = np.asarray(grid.shell_indices)
        control = len(jax.jit(lambda a: a.sum() + jnp.sum(captured)).lower(x).as_text())
        print(sizes, control)
        assert control > 1_000_000, control
        assert all(size < 1_000_000 for size in sizes.values()), sizes
        print("ok")
        """
    )
    env = dict(os.environ, JAX_ENABLE_X64="0")
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=280
    )
    assert result.returncode == 0 and "ok" in result.stdout, (
        result.stdout[-2000:],
        result.stderr[-3000:],
    )


def _equations(jaxpr):
    """Every equation of a jaxpr, those of nested programs (loops, calls) included."""
    for eqn in jaxpr.eqns:
        yield eqn
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else [value]:
                inner = getattr(sub, "jaxpr", sub)
                if hasattr(inner, "eqns"):
                    yield from _equations(inner)


def test_grid_arrays_are_not_batched_under_vmap():
    # under vmap, values that do not depend on the mapped inputs stay unbatched: the grid is
    # generated once per program and broadcast, never once per map. Broadcasting the one grid
    # against batched data (`broadcast_in_dim`, fused by XLA into its use) is that sharing;
    # any other operation producing a batched grid-shaped value would be per-map work.
    grid = cryospectra.FrequencyGrid(SHAPE)
    rfftn_shape = grid.rfftn_shape
    batch = 5

    def pipeline(a, b):
        r1, r2 = jnp.fft.rfftn(a), jnp.fft.rfftn(b)
        tri = cryospectra.BinnedTrispectrum(grid, [1, 2], [2, 3], parity="both")
        return (
            cryospectra.correlate_shells(tri(r1, r2), connected=True),
            _normalized(tri(r1, r2), parity="odd"),
            cryospectra.bispectrum(r1, grid, 1, 2, 2),
            _normalized(cryospectra.MultipoleTrispectrum(grid, 1, 2, basis=DEGREE_1)(r1, r2)),
        )

    maps = jax.ShapeDtypeStruct((batch, *SHAPE), jnp.float64)
    jaxpr = jax.make_jaxpr(jax.vmap(pipeline))(maps, maps).jaxpr
    batched_grid = [
        (eqn.primitive.name, tuple(v.aval.shape))
        for eqn in _equations(jaxpr)
        for v in eqn.outvars
        if eqn.primitive.name != "broadcast_in_dim"
        and hasattr(v.aval, "shape")
        and tuple(v.aval.shape[:1]) == (batch,)
        and (
            (tuple(v.aval.shape[1:]) == rfftn_shape and v.aval.dtype.kind in "iub")  # index, mask
            or tuple(v.aval.shape[1:]) == (*rfftn_shape, len(SHAPE))  # frequencies
        )
    ]
    assert not batched_grid, batched_grid[:5]
