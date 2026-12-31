"""How estimators schedule their work: memory against speed, never the results."""

import importlib.util
from typing import Literal

import equinox as eqx


_PRECISIONS = ("highest", "tf32x3", "tf32")


def _check_precision(precision: str) -> None:
    if precision not in _PRECISIONS:
        raise ValueError(
            f"`precision` is one of {', '.join(map(repr, _PRECISIONS))}, got {precision!r}."
        )


def _check_positive(name: str, value: int | None, *, optional: bool = True) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        kind = "a positive integer or None" if optional else "a positive integer"
        raise ValueError(f"`{name}` is {kind}, got {value!r}.")


class BatchSizes(eqx.Module, strict=True):
    """How many items of each of an estimator's loops are computed at once, with `jax.vmap`.

    A loop left at `None` (the default) runs its items one after another, with the least memory,
    which is also the fastest on a CPU. On a GPU, values such as 8 to 32 are usually much faster,
    at proportionally more memory. Where loops nest (shells within pairs of inputs), memory grows
    with the product of their batch sizes.

        cryospectra.BatchSizes(shell=16, pair=8)

    **Arguments:**

    - `shell`: shells, pairs of shells or configurations of shells. Read by the bispectrum and
      trispectrum estimators (and `BinnedTSC`).
    - `pair`: pairs of inputs (and the inputs' own sums), when an estimator is called with
      `pairs` (or `BinnedTSC` on a stack).
    - `harmonic`: harmonics of each leg, in `MultipoleBispectrum` and `MultipoleTrispectrum`.
      Their maps are then built a batch of harmonics at a time: memory falls in proportion, and
      the number of inverse FFTs grows about `(n / harmonic)**2` times, for `n` harmonics per
      leg.
    """

    shell: int | None = eqx.field(static=True)
    pair: int | None = eqx.field(static=True)
    harmonic: int | None = eqx.field(static=True)

    def __init__(
        self, *, shell: int | None = None, pair: int | None = None, harmonic: int | None = None
    ):
        _check_positive("shell", shell)
        _check_positive("pair", pair)
        _check_positive("harmonic", harmonic)
        self.shell = shell
        self.pair = pair
        self.harmonic = harmonic


class XLAKernels(eqx.Module, strict=True):
    """Run every computation with JAX's own (XLA) operations, on any device: the default.

    The settings apply to the multipole contraction, the step that sums, over the grid, products
    of three legs' maps: in `MultipoleTrispectrum`, and in `MultipoleBispectrum` for multipoles
    that depend on orientation (`max_L > 0`).

    **Arguments:**

    - `max_contraction_elements`: the contraction forms the products of two legs a block of
      grid points at a time, with at most this many elements in the block: 2**24 (the default)
      is 64 MB in float32 and 128 MB in float64. Smaller saves memory at some speed.
    - `precision`: the precision of the contraction's float32 matrix products on a GPU.
      `"highest"` (the default) is full float32, as everywhere else in the library. `"tf32x3"`
      computes each product as three TensorFloat-32 products on the tensor cores: about 1.5
      times faster on a GPU that has them, and as accurate in practice (relative errors about
      1e-6). `"tf32"` uses one, faster still but accurate to only about 1e-4. On a CPU, and in
      float64, the contraction is always in full precision.
    """

    max_contraction_elements: int = eqx.field(static=True)
    precision: Literal["highest", "tf32x3", "tf32"] = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_contraction_elements: int = 2**24,
        precision: Literal["highest", "tf32x3", "tf32"] = "highest",
    ):
        _check_positive("max_contraction_elements", max_contraction_elements, optional=False)
        _check_precision(precision)
        self.max_contraction_elements = max_contraction_elements
        self.precision = precision


class TritonKernels(eqx.Module, strict=True):
    """Run the multipole contraction as fused Triton kernels, on CUDA GPUs.

    Requires `pip install cryospectra[triton-kernels]`. The multipole contraction (as for
    `XLAKernels`) then forms the products of two legs in registers instead of memory, and so do
    its derivatives under `jax.grad`, `jax.jvp` and `jax.vmap`. For `MultipoleTrispectrum` on
    volumes this is typically faster than `XLAKernels()` and uses less memory; on images it uses
    less memory but is slightly slower. For `MultipoleBispectrum`, gradients are faster and the
    forward pass about as fast.

    On a CPU, and in float64, the XLA implementation runs instead, so the same options work
    anywhere. Every other computation uses XLA.

    **Arguments:**

    - `precision`: the precision of the kernels' float32 products, as for `XLAKernels`:
      `"highest"` (the default), `"tf32x3"` or `"tf32"`. Here `"highest"` is already about as
      fast as XLA's `"tf32x3"`, so `"tf32x3"` gains nothing.
    - `max_contraction_elements`: as for `XLAKernels`, where the XLA implementation runs.
    """

    precision: Literal["highest", "tf32x3", "tf32"] = eqx.field(static=True)
    max_contraction_elements: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        precision: Literal["highest", "tf32x3", "tf32"] = "highest",
        max_contraction_elements: int = 2**24,
    ):
        if importlib.util.find_spec("jax_triton") is None:
            raise ImportError(
                "`TritonKernels` needs jax-triton: `pip install cryospectra[triton-kernels]`."
            )
        _check_precision(precision)
        _check_positive("max_contraction_elements", max_contraction_elements, optional=False)
        self.precision = precision
        self.max_contraction_elements = max_contraction_elements


class ExecutionOptions(eqx.Module, strict=True):
    """How an estimator schedules its work, trading memory against speed; the results are the
    same up to rounding.

    Every estimator and one-shot function accepts one as `execution=` and reads the settings
    that apply to it, so one set of options can be passed everywhere.

        gpu = cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(shell=16, pair=8))
        sums = cryospectra.BinnedTrispectrum(grid, k1, k2, execution=gpu)(rfft_1, rfft_2)

    **Arguments:**

    - `batch_sizes`: how many items of each loop are computed at once: `BatchSizes()` (the
      default) runs every loop one item at a time.
    - `kernels`: which implementation runs the computations, with its settings: `XLAKernels()`
      (the default) or `TritonKernels()`.
    """

    batch_sizes: BatchSizes = eqx.field(static=True)
    kernels: XLAKernels | TritonKernels = eqx.field(static=True)

    def __init__(
        self,
        *,
        batch_sizes: BatchSizes | None = None,
        kernels: XLAKernels | TritonKernels | None = None,
    ):
        if batch_sizes is not None and not isinstance(batch_sizes, BatchSizes):
            raise TypeError(f"`batch_sizes` is a `BatchSizes`, got {type(batch_sizes).__name__}.")
        if kernels is not None and not isinstance(kernels, (XLAKernels, TritonKernels)):
            raise TypeError(
                f"`kernels` is an `XLAKernels` or a `TritonKernels`, got {type(kernels).__name__}."
            )
        self.batch_sizes = BatchSizes() if batch_sizes is None else batch_sizes
        self.kernels = XLAKernels() if kernels is None else kernels


def resolve_execution(execution: ExecutionOptions | None) -> ExecutionOptions:
    """An estimator's `execution` argument: the defaults for `None`, checked otherwise."""
    if execution is None:
        return ExecutionOptions()
    if not isinstance(execution, ExecutionOptions):
        raise TypeError(f"`execution` is an `ExecutionOptions`, got {type(execution).__name__}.")
    return execution
