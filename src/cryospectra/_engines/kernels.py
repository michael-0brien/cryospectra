"""The engines' two hot operations, each defined in one place so that a backend can replace it.

- `contract_legs`: the multipole contraction, a sum over the grid of products of three legs'
  maps: most of the time of `MultipoleTrispectrum`, and of `MultipoleBispectrum` for multipoles
  that depend on orientation.
- `binned_sum`: sums of per-mode values in shells, the last step of every binned estimator and
  every streamed configuration.

Both are implemented in XLA with bounded memory, for any device. `contract_legs` dispatches on
the kernels' settings (`ExecutionOptions.kernels`): `TritonKernels` runs it as Triton kernels on
CUDA GPUs (`triton_kernels`, imported only then). `binned_sum` always runs in XLA.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int

from .._execution import TritonKernels, XLAKernels
from .._internal import EXACT


def contract_legs(
    a: Array, b: Array, c: Array, n_points: float | None, kernels: XLAKernels | TritonKernels
) -> Array:
    """The table `sum_x a_i(x) b_j(x) c_k(x)`, shape `(n_a, n_b, n_c)`, less its K = 0 term.

    `a`, `b`, `c` are each leg's maps, `(n_components, *grid)`. The K = 0 term is
    `(sum_x a_i b_j)(sum_x c_k) / n_points`; with `n_points=None` it is kept. The products
    `a_i b_j` are formed a chunk of the grid at a time, so memory is bounded by
    `kernels.max_contraction_elements` however large the grid, and are recomputed under
    `jax.grad` rather than stored.
    """
    match kernels:
        case XLAKernels():
            return contract_legs_xla(
                a, b, c, n_points, kernels.max_contraction_elements, kernels.precision
            )
        case TritonKernels():
            from . import triton_kernels

            return triton_kernels.contract_legs(
                a,
                b,
                c,
                n_points,
                precision=kernels.precision,
                max_elements=kernels.max_contraction_elements,
            )
        case _:
            raise TypeError(f"Unknown kernels: {type(kernels).__name__}.")


# The TensorFloat-32 algorithms of `XLAKernels.precision`, for float32 on CUDA GPUs only: XLA's
# CPU rejects them, and float64 has no TensorFloat-32 path.
_TF32 = {
    "tf32x3": jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3,
    "tf32": jax.lax.DotAlgorithmPreset.TF32_TF32_F32,
}


def real_matmul(x: Array, y: Array, precision: str) -> Array:
    """`x @ y` for real `x` and `y`, at `precision` (`XLAKernels.precision`)."""
    if precision == "highest" or jnp.result_type(x, y) != jnp.float32:
        return jnp.matmul(x, y, precision=EXACT)
    algorithm = _TF32[precision]
    return jax.lax.platform_dependent(
        x,
        y,
        cuda=lambda x, y: jnp.matmul(x, y, precision=algorithm),
        default=lambda x, y: jnp.matmul(x, y, precision=EXACT),
    )


def complex_matmul(x: Array, y: Array, precision: str) -> Array:
    """`x @ y` for complex `x` and `y`, as one real product of their parts stacked: (rows of
    `x.real`, `x.imag`) times (columns of `y.real`, `y.imag`). Faster on a GPU than XLA's complex
    product, and the only way to use the TensorFloat-32 algorithms, which XLA gets wrong on
    complex products."""
    n, m = x.shape[0], y.shape[1]
    parts = real_matmul(
        jnp.concatenate([x.real, x.imag], axis=0),
        jnp.concatenate([y.real, y.imag], axis=1),
        precision,
    )
    real = parts[:n, :m] - parts[n:, m:]
    imag = parts[:n, m:] + parts[n:, :m]
    return jax.lax.complex(real, imag)


def contract_legs_xla(
    a: Array, b: Array, c: Array, n_points: float | None, max_elements: int, precision: str
) -> Array:
    """`contract_legs` in XLA: products formed `max_elements` at a time, each chunk sliced from
    the legs in place (no padded or transposed copy): whole chunks in a loop, then the shorter
    remainder."""
    a, b, c = (x.reshape(x.shape[0], -1) for x in (a, b, c))
    n_a, n_b, n_c, size = a.shape[0], b.shape[0], c.shape[0], a.shape[1]
    chunk = max(1, min(size, max_elements // (n_a * n_b)))
    n_full = size // chunk
    is_complex = jnp.issubdtype(jnp.result_type(a, b, c), jnp.complexfloating)
    product = complex_matmul if is_complex else real_matmul

    def contract(x, y, z):  # one chunk's (table, sum_x a_i b_j, sum_x c_k)
        ab = (x[:, None] * y[None]).reshape(n_a * n_b, -1)
        if is_complex:
            ab, z = ab.astype(jnp.result_type(ab, z)), z.astype(jnp.result_type(ab, z))
        return product(ab, z.T, precision), ab.sum(-1), z.sum(-1)

    @jax.checkpoint
    def accumulate(t, totals):
        legs = (jax.lax.dynamic_slice_in_dim(x, t * chunk, chunk, axis=1) for x in (a, b, c))
        return jax.tree.map(jnp.add, totals, contract(*legs))

    dtype = jnp.result_type(a, b, c)
    totals = (
        jnp.zeros((n_a * n_b, n_c), dtype),
        jnp.zeros(n_a * n_b, dtype),
        jnp.zeros(n_c, dtype),
    )
    totals = jax.lax.fori_loop(0, n_full, accumulate, totals)
    if n_full * chunk < size:
        start = n_full * chunk
        rest = jax.checkpoint(contract)(a[:, start:], b[:, start:], c[:, start:])
        totals = jax.tree.map(jnp.add, totals, rest)
    table, sum_ab, sum_c = totals
    if n_points is not None:
        table = table - jnp.outer(sum_ab, sum_c) / n_points
    return table.reshape(n_a, n_b, n_c)


def binned_sum(index: Int[Array, " n"], values: Array, n_bins: int) -> Array:
    """Sums of `values` (one row per mode, any trailing axes) in each bin of `index`; indices
    of `n_bins` or more are dropped.

    The bins are copied across interleaved lanes and the copies summed after, as
    `cryojax.ndimage` does: a single copy serializes every GPU thread on a few bins, and one
    float32 sum per bin loses precision as it fills. As many lanes as modes per bin, up to 1024.
    """
    n = index.shape[0]
    lanes = max(1, min(1024, n // max(n_bins, 1)))
    lane = jnp.arange(n, dtype=index.dtype) % lanes
    slot = jnp.where(index < n_bins, lane * n_bins + index, lanes * n_bins)
    sums = jax.ops.segment_sum(values, slot, num_segments=lanes * n_bins + 1)[:-1]
    return sums.reshape(lanes, n_bins, *values.shape[1:]).sum(axis=0)
