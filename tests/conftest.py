import os
import sys

import jax


# Double precision for the comparisons with brute-force references.
jax.config.update("jax_enable_x64", True)

# Lets tests import helpers in this folder, such as the brute-force reference.
sys.path.insert(0, os.path.dirname(__file__))


def pytest_collection_modifyitems(config, items):
    """Tests marked `gpu`, the heaviest, run only where JAX has a GPU: skipped on the CPU."""
    import pytest

    if jax.default_backend() == "gpu":
        return
    skip = pytest.mark.skip(reason="needs a GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
