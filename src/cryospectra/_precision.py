"""Matrix products at full precision.

On a GPU, JAX's default precision lets float32 (and complex64) matrix products run in TF32, with a
10-bit mantissa: relative errors near 1e-3 instead of 1e-7. Every matrix product in the library
(`jnp.matmul`, `jnp.einsum`, `jnp.tensordot`; never a bare `@` on JAX arrays) passes
`precision=EXACT`. `tests/test_precision.py` checks the traced programs, so a new product without it
fails on any backend.
"""

import jax


EXACT = jax.lax.Precision.HIGHEST
