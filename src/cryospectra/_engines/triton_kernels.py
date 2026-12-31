"""The multipole contraction as Triton kernels, for `TritonKernels` on CUDA GPUs (install
`cryospectra[triton-kernels]`). Imported only when those kernels are used.

Two JAX primitives, each linear in every argument, so that every transform runs in Triton:

- `_contract_p(a, b, c)`: R[i, j, k] = sum_x a[i, x] b[j, x] c[k, x].
- `_expand_p(g, u, v)`: out[i, x] = sum_jk g[i, j, k] u[j, x] v[k, x], the transpose of
  `contract` in any one leg.

Each kernel forms the products of two legs in registers, a block of grid points at a time,
never in memory. The rules close over the pair:

- JVP: one term per nonzero tangent, the same primitive with that argument replaced.
- Transpose: `contract` in a leg is `expand` of the cotangent with the other two legs; `expand`
  in `g` is `contract`, and in `u` or `v` is `expand`. Derivatives of any order are these again.
- Batching: a batch on one argument folds into its rows (for `expand`'s legs, its points);
  batches on several arguments are mapped one entry at a time.
- Lowering: Triton for float32 and complex64 on CUDA; XLA for float64 and on other platforms.

`ones=True` gives the last leg (c, or v) an implicit last row of ones, so that
`contract(a, b, c, ones=True)[..., -1]` is sum_x a_i b_j, the K = 0 term's sums, from the same
pass. The primitives are then affine in that leg, and its JVP drops the ones.
"""

import functools

import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from .kernels import complex_matmul, contract_legs_xla, real_matmul


# ---------------------------------------------------------------- the kernels


@triton.jit
def _contract_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    P: tl.constexpr,
    NA: tl.constexpr,
    NB: tl.constexpr,
    NC: tl.constexpr,
    ROWS: tl.constexpr,
    NC_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
    INNER: tl.constexpr,
    COMPLEX: tl.constexpr,
    PRECISION: tl.constexpr,
    ONES: tl.constexpr,
):
    """Partial sums of R[i, j, k] = sum_x a_i(x) b_j(x) c_k(x), one per program.

    Grid: (programs over the points, blocks of ROWS products a_i b_j). Each program walks blocks
    of BLOCK points, forms the products in registers and multiplies them against every c_k.
    INNER blocks are summed in one accumulator before joining the program's total, so float32
    rounding grows with INNER + n / INNER additions rather than n."""
    pid = tl.program_id(0)
    stride = tl.num_programs(0) * BLOCK
    r = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    n_rows = tl.num_programs(1) * ROWS
    i, j = r // NB, r % NB
    row_ok = r < NA * NB
    k = tl.arange(0, NC_PAD)
    col_ok = k < NC
    ones_k = (k == NC) & ONES
    total_re = tl.zeros((ROWS, NC_PAD), tl.float32)
    total_im = tl.zeros((ROWS, NC_PAD), tl.float32)
    n_steps = tl.cdiv(P - pid * BLOCK, stride)
    for outer in range(0, n_steps, INNER):
        acc_re = tl.zeros((ROWS, NC_PAD), tl.float32)
        acc_im = tl.zeros((ROWS, NC_PAD), tl.float32)
        for step in range(outer, tl.minimum(outer + INNER, n_steps)):
            x = pid * BLOCK + step * stride + tl.arange(0, BLOCK)
            in_grid = x < P
            m_ab = row_ok[:, None] & in_grid[None, :]
            m_c = col_ok[:, None] & in_grid[None, :]
            one_c = ones_k[:, None] & in_grid[None, :]
            if COMPLEX:  # the real parts, then the imaginary parts (planes of float32)
                ia = i[:, None] * P + x[None, :]
                ib = j[:, None] * P + x[None, :]
                ic = k[:, None] * P + x[None, :]
                ar = tl.load(a_ptr + ia, mask=m_ab, other=0.0)
                ai = tl.load(a_ptr + NA * P + ia, mask=m_ab, other=0.0)
                br = tl.load(b_ptr + ib, mask=m_ab, other=0.0)
                bi = tl.load(b_ptr + NB * P + ib, mask=m_ab, other=0.0)
                cr = tl.where(one_c, 1.0, tl.load(c_ptr + ic, mask=m_c, other=0.0))
                ci = tl.load(c_ptr + NC * P + ic, mask=m_c, other=0.0)
                cr, ci = tl.trans(cr), tl.trans(ci)
                ab_re = ar * br - ai * bi
                ab_im = ar * bi + ai * br
                acc_re = tl.dot(ab_re, cr, acc_re, input_precision=PRECISION)
                acc_re = tl.dot(-ab_im, ci, acc_re, input_precision=PRECISION)
                acc_im = tl.dot(ab_re, ci, acc_im, input_precision=PRECISION)
                acc_im = tl.dot(ab_im, cr, acc_im, input_precision=PRECISION)
            else:
                av = tl.load(a_ptr + i[:, None] * P + x[None, :], mask=m_ab, other=0.0)
                bv = tl.load(b_ptr + j[:, None] * P + x[None, :], mask=m_ab, other=0.0)
                cv = tl.load(c_ptr + k[:, None] * P + x[None, :], mask=m_c, other=0.0)
                cv = tl.where(one_c, 1.0, cv)
                acc_re = tl.dot(av * bv, tl.trans(cv), acc_re, input_precision=PRECISION)
        total_re += acc_re
        total_im += acc_im
    offsets = (pid * n_rows + r[:, None]) * NC_PAD + k[None, :]
    if COMPLEX:
        plane = tl.num_programs(0) * n_rows * NC_PAD
        tl.store(out_ptr + offsets, total_re)
        tl.store(out_ptr + plane + offsets, total_im)
    else:
        tl.store(out_ptr + offsets, total_re)


@triton.jit
def _expand_kernel(
    g_ptr,
    u_ptr,
    v_ptr,
    out_ptr,
    P: tl.constexpr,
    NA: tl.constexpr,
    NU: tl.constexpr,
    NV: tl.constexpr,
    NA_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPLEX: tl.constexpr,
    PRECISION: tl.constexpr,
    ONES: tl.constexpr,
):
    """out[i, x] = sum_jk g[i, j, k] u_j(x) v_k(x), one block of BLOCK points per program.

    The products u_j v_k are formed ROWS at a time in registers and multiplied by the matching
    columns of g."""
    NVE: tl.constexpr = NV + ONES  # g's columns: v's rows, then the ones row
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_grid = x < P
    ii = tl.arange(0, NA_PAD)
    i_ok = ii < NA
    acc_re = tl.zeros((NA_PAD, BLOCK), tl.float32)
    acc_im = tl.zeros((NA_PAD, BLOCK), tl.float32)
    acc_3 = tl.zeros((NA_PAD, BLOCK), tl.float32)
    for r0 in range(0, NU * NVE, ROWS):
        r = r0 + tl.arange(0, ROWS)
        r_ok = r < NU * NVE
        j, k = r // NVE, r % NVE
        m = r_ok[:, None] & in_grid[None, :]
        m_v = m & (k < NV)[:, None]
        one_v = m & (k == NV)[:, None]
        m_g = i_ok[:, None] & r_ok[None, :]
        ig = ii[:, None] * (NU * NVE) + r[None, :]
        if COMPLEX:  # planes of real and imaginary parts; Gauss's three products
            iu = j[:, None] * P + x[None, :]
            iv = k[:, None] * P + x[None, :]
            ur = tl.load(u_ptr + iu, mask=m, other=0.0)
            ui = tl.load(u_ptr + NU * P + iu, mask=m, other=0.0)
            vr = tl.where(one_v, 1.0, tl.load(v_ptr + iv, mask=m_v, other=0.0))
            vi = tl.load(v_ptr + NV * P + iv, mask=m_v, other=0.0)
            gr = tl.load(g_ptr + ig, mask=m_g, other=0.0)
            gi = tl.load(g_ptr + NA * NU * NVE + ig, mask=m_g, other=0.0)
            uv_re = ur * vr - ui * vi
            uv_im = ur * vi + ui * vr
            acc_re = tl.dot(gr, uv_re + uv_im, acc_re, input_precision=PRECISION)  # T1
            acc_im = tl.dot(gi - gr, uv_re, acc_im, input_precision=PRECISION)  # T2
            acc_3 = tl.dot(gr + gi, uv_im, acc_3, input_precision=PRECISION)  # T3
        else:
            uv = tl.load(u_ptr + j[:, None] * P + x[None, :], mask=m, other=0.0)
            vv = tl.load(v_ptr + k[:, None] * P + x[None, :], mask=m_v, other=0.0)
            uv *= tl.where(one_v, 1.0, vv)
            g = tl.load(g_ptr + ig, mask=m_g, other=0.0)
            acc_re = tl.dot(g, uv, acc_re, input_precision=PRECISION)
    m_out = i_ok[:, None] & in_grid[None, :]
    offsets = ii[:, None] * P + x[None, :]
    if COMPLEX:  # (g_r + i g_i)(w_r + i w_i): re = T1 - T3, im = T1 + T2
        tl.store(out_ptr + offsets, acc_re - acc_3, mask=m_out)
        tl.store(out_ptr + NA * P + offsets, acc_re + acc_im, mask=m_out)
    else:
        tl.store(out_ptr + offsets, acc_re, mask=m_out)


# Triton's names for `TritonKernels.precision`.
_PRECISION = {"highest": "ieee", "tf32x3": "tf32x3", "tf32": "tf32"}


def _as_float32(x):
    """complex64 as two planes of float32, `(2, ...)`: the real parts, then the imaginary
    parts, each read contiguously (a copy: JAX cannot bitcast complex)."""
    if x.dtype == jnp.complex64:
        return jnp.stack([x.real, x.imag])
    return x


def _from_float32(x, is_complex):
    return jax.lax.complex(x[0], x[1]) if is_complex else x


def _contract_triton(a, b, c, *, ones, precision):
    is_complex = a.dtype == jnp.complex64
    n_a, n_b, n_c, size = a.shape[0], b.shape[0], c.shape[0], a.shape[1]
    block, rows, inner = 16, 32, 4
    nc_pad = max(16, triton.next_power_of_2(n_c + ones))
    row_blocks = -(-(n_a * n_b) // rows)
    programs = min(1024, -(-size // block))
    shape = ((2,) if is_complex else ()) + (programs, row_blocks * rows, nc_pad)
    partial = jt.triton_call(
        *(_as_float32(x) for x in (a, b, c)),
        kernel=_contract_kernel,
        out_type=jax.ShapeDtypeStruct(shape, jnp.float32),
        grid=(programs, row_blocks),
        num_warps=4 if is_complex else 8,
        num_stages=1,
        P=size,
        NA=n_a,
        NB=n_b,
        NC=n_c,
        ROWS=rows,
        NC_PAD=nc_pad,
        BLOCK=block,
        INNER=inner,
        COMPLEX=is_complex,
        PRECISION=_PRECISION[precision],
        ONES=bool(ones),
    )
    total = _from_float32(partial.sum(-3), is_complex)
    return total[: n_a * n_b, : n_c + ones].reshape(n_a, n_b, n_c + ones)


def _expand_triton(g, u, v, *, ones, precision):
    is_complex = g.dtype == jnp.complex64
    n_a, n_u, n_v, size = g.shape[0], u.shape[0], v.shape[0], u.shape[1]
    block = 32 if is_complex else 128  # larger complex blocks spill registers
    out = jt.triton_call(
        *(_as_float32(x) for x in (g.reshape(n_a, -1), u, v)),
        kernel=_expand_kernel,
        out_type=jax.ShapeDtypeStruct(((2,) if is_complex else ()) + (n_a, size), jnp.float32),
        grid=(-(-size // block),),
        num_warps=4,
        num_stages=1,
        P=size,
        NA=n_a,
        NU=n_u,
        NV=n_v,
        NA_PAD=max(16, triton.next_power_of_2(n_a)),
        ROWS=32,
        BLOCK=block,
        COMPLEX=is_complex,
        PRECISION=_PRECISION[precision],
        ONES=bool(ones),
    )
    return _from_float32(out, is_complex)


# ---------------------------------------------------------------- XLA, for everything else


def _with_ones(x):
    return jnp.concatenate([x, jnp.ones((1, x.shape[1]), x.dtype)], axis=0)


def _contract_xla(a, b, c, *, ones, max_elements, precision):
    return contract_legs_xla(a, b, _with_ones(c) if ones else c, None, max_elements, precision)


def _expand_xla(g, u, v, *, ones, max_elements, precision):
    """`expand` in XLA, the products u_j v_k formed `max_elements` at a time."""
    v = _with_ones(v) if ones else v
    n_a, n_u, n_v, size = g.shape[0], u.shape[0], v.shape[0], u.shape[1]
    chunk = max(1, min(size, max_elements // (n_u * n_v)))
    n_full = size // chunk
    product = complex_matmul if jnp.issubdtype(g.dtype, jnp.complexfloating) else real_matmul
    flat_g = g.reshape(n_a, n_u * n_v)

    def block(x, y):
        return product(flat_g, (x[:, None] * y[None]).reshape(n_u * n_v, -1), precision)

    def step(t, out):
        x, y = (jax.lax.dynamic_slice_in_dim(w, t * chunk, chunk, axis=1) for w in (u, v))
        return jax.lax.dynamic_update_slice_in_dim(out, block(x, y), t * chunk, axis=1)

    out = jax.lax.fori_loop(0, n_full, step, jnp.zeros((n_a, size), g.dtype))
    if n_full * chunk < size:
        start = n_full * chunk
        out = out.at[:, start:].set(block(u[:, start:], v[:, start:]))
    return out


def _on_triton(x):
    return x.dtype in (jnp.float32, jnp.complex64)


def _contract_cuda(a, b, c, *, ones, max_elements, precision):
    if not _on_triton(a):
        return _contract_xla(a, b, c, ones=ones, max_elements=max_elements, precision=precision)
    return _contract_triton(a, b, c, ones=ones, precision=precision)


def _expand_cuda(g, u, v, *, ones, max_elements, precision):
    if not _on_triton(g):
        return _expand_xla(g, u, v, ones=ones, max_elements=max_elements, precision=precision)
    return _expand_triton(g, u, v, ones=ones, precision=precision)


# ---------------------------------------------------------------- the primitives

_contract_p = Primitive("cryospectra_contract")
_expand_p = Primitive("cryospectra_expand")

for _p, _xla, _cuda in (
    (_contract_p, _contract_xla, _contract_cuda),
    (_expand_p, _expand_xla, _expand_cuda),
):
    mlir.register_lowering(_p, mlir.lower_fun(_xla, multiple_results=False))
    mlir.register_lowering(_p, mlir.lower_fun(_cuda, multiple_results=False), platform="cuda")
    _p.def_impl(lambda *args, _p=_p, **params: jax.jit(functools.partial(_p.bind, **params))(*args))

_contract_p.def_abstract_eval(
    lambda a, b, c, *, ones, **_: ShapedArray((a.shape[0], b.shape[0], c.shape[0] + ones), a.dtype)
)
_expand_p.def_abstract_eval(lambda g, u, v, **_: ShapedArray((g.shape[0], u.shape[1]), g.dtype))


def _total(terms, like):
    return sum(terms[1:], terms[0]) if terms else jnp.zeros_like(like)


def _contract_jvp(primals, tangents, **params):
    out = _contract_p.bind(*primals, **params)
    terms = []
    for slot, tangent in enumerate(tangents):
        if type(tangent) is ad.Zero:
            continue
        args = list(primals)
        args[slot] = tangent
        if slot < 2:
            terms.append(_contract_p.bind(*args, **params))
            continue
        term = _contract_p.bind(*args, **{**params, "ones": False})  # the ones column is constant
        if params["ones"]:
            term = jnp.concatenate([term, jnp.zeros((*term.shape[:2], 1), term.dtype)], axis=-1)
        terms.append(term)
    return out, _total(terms, out)


def _expand_jvp(primals, tangents, **params):
    g, u, _ = primals
    out = _expand_p.bind(*primals, **params)
    terms = []
    for slot, tangent in enumerate(tangents):
        if type(tangent) is ad.Zero:
            continue
        if slot < 2:
            args = list(primals)
            args[slot] = tangent
            terms.append(_expand_p.bind(*args, **params))
        else:  # the ones row of v is constant
            g_v = g[..., :-1] if params["ones"] else g
            terms.append(_expand_p.bind(g_v, u, tangent, **{**params, "ones": False}))
    return out, _total(terms, out)


def _linear_slot(args):
    slots = [i for i, x in enumerate(args) if ad.is_undefined_primal(x)]
    assert len(slots) == 1, "linear in one argument at a time"
    return slots[0]


def _contract_transpose(ct, a, b, c, **params):
    if type(ct) is ad.Zero:
        return None, None, None
    slot = _linear_slot((a, b, c))
    if slot == 0:
        return _expand_p.bind(ct, b, c, **params), None, None
    if slot == 1:
        return None, _expand_p.bind(ct.transpose(1, 0, 2), a, c, **params), None
    assert not params["ones"], "affine in c: its JVP has ones=False"
    return None, None, _expand_p.bind(ct.transpose(2, 0, 1), a, b, **params)


def _expand_transpose(ct, g, u, v, **params):
    if type(ct) is ad.Zero:
        return None, None, None
    slot = _linear_slot((g, u, v))
    if slot == 0:
        return _contract_p.bind(ct, u, v, **params), None, None
    if slot == 1:
        return None, _expand_p.bind(g.transpose(1, 0, 2), ct, v, **params), None
    assert not params["ones"], "affine in v: its JVP has ones=False"
    return None, None, _expand_p.bind(g.transpose(2, 0, 1), ct, u, **params)


def _map_batch(p, args, batched, params):
    """Several batched arguments: one call per batch entry."""

    def one(xs):
        full = list(args)
        for slot, x in zip(batched, xs, strict=True):
            full[slot] = x
        return p.bind(*full, **params)

    return jax.lax.map(one, tuple(args[s] for s in batched)), 0


def _batch_first(args, dims):
    args = [x if d is None else jnp.moveaxis(x, d, 0) for x, d in zip(args, dims, strict=True)]
    return args, [s for s, d in enumerate(dims) if d is not None]


def _contract_batch(args, dims, **params):
    args, batched = _batch_first(args, dims)
    if len(batched) > 1 or (batched == [2] and params["ones"]):
        return _map_batch(_contract_p, args, batched, params)
    slot = batched[0]  # the batch folds into that leg's components
    size, n = args[slot].shape[:2]
    args[slot] = args[slot].reshape(size * n, -1)
    out = _contract_p.bind(*args, **params)
    out = out.reshape(out.shape[:slot] + (size, n) + out.shape[slot + 1 :])
    return jnp.moveaxis(out, slot, 0), 0


def _expand_batch(args, dims, **params):
    args, batched = _batch_first(args, dims)
    if len(batched) > 1:
        return _map_batch(_expand_p, args, batched, params)
    slot = batched[0]
    if slot == 0:  # a batch of g: more rows
        g = args[0]
        out = _expand_p.bind(g.reshape(-1, *g.shape[2:]), *args[1:], **params)
        return out.reshape(g.shape[0], g.shape[1], -1), 0
    size, n, points = args[slot].shape  # a batch of one leg: more points, the other repeated
    args[slot] = jnp.moveaxis(args[slot], 0, 1).reshape(n, size * points)
    args[3 - slot] = jnp.tile(args[3 - slot], (1, size))
    out = _expand_p.bind(*args, **params)
    return jnp.moveaxis(out.reshape(-1, size, points), 1, 0), 0


ad.primitive_jvps[_contract_p] = _contract_jvp
ad.primitive_jvps[_expand_p] = _expand_jvp
ad.primitive_transposes[_contract_p] = _contract_transpose
ad.primitive_transposes[_expand_p] = _expand_transpose
batching.primitive_batchers[_contract_p] = _contract_batch
batching.primitive_batchers[_expand_p] = _expand_batch


# ---------------------------------------------------------------- the engines' operation


def contract_legs(a, b, c, n_points, *, precision, max_elements):
    """`kernels.contract_legs` on the primitives: the K = 0 term's sums, sum_x a_i b_j, come from
    the same pass, as the column of c's implicit ones."""
    a, b, c = (x.reshape(x.shape[0], -1) for x in (a, b, c))
    dtype = jnp.result_type(a, b, c)
    a, b, c = (x.astype(dtype) for x in (a, b, c))
    ones = n_points is not None
    table = _contract_p.bind(a, b, c, ones=ones, max_elements=max_elements, precision=precision)
    if ones:
        table = table[..., :-1] - table[..., -1:] * c.sum(-1) / n_points
    return table
