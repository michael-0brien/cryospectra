"""Count the FFTs a JAX program executes (a test helper): walk its jaxpr, multiplying loop
bodies by their trip counts and batched transforms by their batch size."""

import math

import jax
from jax.extend import core


def _sub_jaxprs(eqn):
    for v in eqn.params.values():
        for item in v if isinstance(v, (list, tuple)) else [v]:
            if isinstance(item, core.ClosedJaxpr):
                yield item.jaxpr
            elif isinstance(item, core.Jaxpr):
                yield item


def count(jaxpr):
    total = 0
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "fft":
            shape = eqn.invars[0].aval.shape
            n_axes = len(eqn.params["fft_lengths"])
            total += math.prod(shape[: len(shape) - n_axes]) or 1
            continue
        inner = sum(count(j) for j in _sub_jaxprs(eqn))
        if name == "scan":
            inner *= eqn.params["length"]
        elif name == "while" and inner:
            raise ValueError("A while loop holds FFTs: its trip count is unknown.")
        total += inner
    return total


def fft_count(fn, *args):
    return count(jax.make_jaxpr(fn)(*args).jaxpr)
