"""ExecutionOptions: validated, keyword-only, hashable configuration (static under jit)."""

import pytest

import cryospectra
from cryospectra import BatchSizes, ExecutionOptions, XLAKernels


def test_defaults_run_sequentially_with_every_harmonic_at_once():
    options = ExecutionOptions()
    assert options.batch_sizes == BatchSizes()
    assert (options.batch_sizes.shell, options.batch_sizes.pair) == (None, None)
    assert options.batch_sizes.harmonic is None
    assert options.kernels == XLAKernels()
    assert options.kernels.max_contraction_elements == 2**24
    assert options.kernels.precision == "highest"


def test_batch_sizes_are_read_as_fields():
    sizes = ExecutionOptions(batch_sizes=BatchSizes(shell=16, pair=8)).batch_sizes
    assert (sizes.shell, sizes.pair, sizes.harmonic) == (16, 8, None)


@pytest.mark.parametrize("loop", ["shell", "pair", "harmonic"])
@pytest.mark.parametrize("value", [0, -1, 2.0, True, "8"])
def test_sizes_are_positive_integers(loop, value):
    with pytest.raises(ValueError, match=loop):
        BatchSizes(**{loop: value})


def test_unknown_loops_are_rejected():
    with pytest.raises(TypeError):
        BatchSizes(shells=8)  # type: ignore[call-arg]


def test_batch_sizes_must_be_batch_sizes():
    with pytest.raises(TypeError, match="BatchSizes"):
        ExecutionOptions(batch_sizes={"shell": 8})  # type: ignore[arg-type]


@pytest.mark.parametrize("precision", ["highest", "tf32x3", "tf32"])
def test_precisions(precision):
    assert XLAKernels(precision=precision).precision == precision


@pytest.mark.parametrize("precision", ["HIGHEST", "exact", None, "bf16"])
def test_unknown_precision_is_rejected(precision):
    with pytest.raises(ValueError, match="precision"):
        XLAKernels(precision=precision)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, 1.5, None])
def test_contraction_limit_is_a_positive_integer(value):
    with pytest.raises(ValueError, match="max_contraction_elements"):
        XLAKernels(max_contraction_elements=value)  # type: ignore[arg-type]


def test_kernels_must_be_kernels():
    with pytest.raises(TypeError, match="XLAKernels"):
        ExecutionOptions(kernels={"max_contraction_elements": 8})  # type: ignore[arg-type]


def test_arguments_are_keyword_only():
    with pytest.raises(TypeError):
        ExecutionOptions(8)  # type: ignore[misc]
    with pytest.raises(TypeError):
        XLAKernels(8)  # type: ignore[misc]
    with pytest.raises(TypeError):
        BatchSizes(8)  # type: ignore[misc]


def test_equal_options_are_equal_and_hash_alike():
    """Estimators hold the options as a static field: jit caches compile by its hash."""
    a = ExecutionOptions(
        batch_sizes=BatchSizes(shell=8), kernels=XLAKernels(max_contraction_elements=1024)
    )
    b = ExecutionOptions(
        batch_sizes=BatchSizes(shell=8), kernels=XLAKernels(max_contraction_elements=1024)
    )
    assert a == b and hash(a) == hash(b)
    assert a != ExecutionOptions(batch_sizes=BatchSizes(shell=4))
    assert a != ExecutionOptions(batch_sizes=BatchSizes(shell=8))  # other kernels
    c = ExecutionOptions(batch_sizes=BatchSizes(shell=8, pair=None))  # an explicit None is unset
    assert c == ExecutionOptions(batch_sizes=BatchSizes(shell=8))
    assert hash(c) == hash(ExecutionOptions(batch_sizes=BatchSizes(shell=8)))
    assert XLAKernels(precision="tf32x3") != XLAKernels()


def test_exported():
    assert cryospectra.ExecutionOptions is ExecutionOptions
    assert cryospectra.XLAKernels is XLAKernels
    assert cryospectra.BatchSizes is BatchSizes


def test_triton_kernels_name_their_extra(monkeypatch):
    """Without jax-triton, `TritonKernels()` says how to install it."""
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "jax_triton" else find_spec(name)
    )
    with pytest.raises(ImportError, match=r"cryospectra\[triton-kernels\]"):
        cryospectra.TritonKernels()
