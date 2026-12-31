# Contributing to cryospectra

Thank you for helping. This page covers the development setup, the checks every change must
pass, building the documentation, and the conventions the code follows.

## Setting up

Clone the repository and install cryospectra in editable mode with its test and development tools.
With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/michael-0brien/cryospectra
cd cryospectra
uv venv
uv pip install -e ".[test,dev]"
```

or with pip, in a virtual environment: `pip install -e ".[test,dev]"`.

This installs JAX for the CPU. To develop and test on an NVIDIA GPU, add the CUDA build of JAX
(see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other
platforms):

```bash
uv pip install -e ".[test,dev]" "jax[cuda13]"
python -c "import jax; print(jax.devices())"   # should list CudaDevice entries
```

## Checks

Continuous integration runs these on every pull request; run them before opening one:

```bash
ruff check src tests scripts docs/_griffe            # lint
ruff format --check src tests scripts docs/_griffe   # formatting (`ruff format` to fix)
pyright src                                          # static types: no errors
pytest                                               # tests
```

If you edit an example, also run `ruff check docs/examples`.

Tests run on whichever backend JAX uses: the GPU when the CUDA build is installed, otherwise the
CPU (CI runs on the CPU). Two markers select parts of the suite:

- `validation`: statistical checks against known polyspectra, invariances and calibration, and
  the slow 3D brute-force comparisons. Run them alone with `pytest -m validation`, or skip them
  while iterating with `pytest -m "not validation"`.
- `gpu`: the heaviest tests, such as the slowest 3D brute-force comparisons. They run only where
  JAX has a GPU and are skipped on the CPU, which keeps CI short; a smaller case of each stays in
  CI.

The tests of `TritonKernels` are skipped unless jax-triton is installed (`uv pip install -e
".[test,dev,triton-kernels]"`). They also run on a CPU, where the kernels lower to XLA.

Two sets of tests compare cryospectra with other codes and are skipped unless those are installed:

- **cryoJAX**, for the FSC's shells and values: `uv pip install cryojax`.
- **PolyBin3D**, for the binned power spectrum and bispectrum: it is not on PyPI, so install it
  from GitHub, with an FFT backend, and build it against your installed NumPy:

  ```bash
  pip install pyfftw tqdm cython
  pip install --no-build-isolation git+https://github.com/oliverphilcox/PolyBin3D
  ```

Run them when you change an engine, shells or normalizations.

## Documentation

The documentation is a [Zensical](https://zensical.org) site: pages in `docs/`, configuration
in `zensical.toml`, and API pages built from docstrings by mkdocstrings. A Griffe extension,
`docs/_griffe/cryospectra_docs.py` (templates in `docs/_griffe/templates/`), adds a `[source]`
link to every API entry and shows an abstract class in annotations as the union of its concrete
subclasses.

The examples are [Jupytext](https://jupytext.readthedocs.io) scripts in percent format,
`docs/examples/*.py`: edit those, not notebooks. `scripts/convert_notebooks.py` executes each
script into a notebook (`name.ipynb`, offered for download) and converts it to a Markdown page
with its figures; both are generated, not committed, and a notebook is executed again only when
it is missing or older than its script. The examples fetch atomic models from the PDB, so
converting them needs network access. Code cells are collapsed behind "Show code" on the page,
except cells tagged `show-code` (`# %% tags=["show-code"]`), for the few lines a reader should
see.

```bash
uv pip install -e ".[docs]"
python scripts/convert_notebooks.py           # every example; or name some: ... parity
zensical serve                                # preview at http://localhost:8000
```

CI checks that the site builds. It is deployed to GitHub Pages when a release is published.

## Conventions

- **Estimators return sums.** Estimators are Equinox modules, configured once and called on
  inputs. They return raw binned sums with their counts of configurations, as data; statistics
  are read from the sums by separate functions (the readers). Sums carry only methods that
  regroup themselves.
- **Sums before ratios.** Sums are added over shells, bins or inputs before any ratio is taken.
- **No hidden work.** The library does not load files or chunk: each call computes exactly what it
  is given. Batching over many inputs uses explicit `pairs`, and per-input work is shared.
- **Types and shapes.** Modules use `strict=True`; arrays are annotated with jaxtyping; `pyright`
  reports no errors on `src`. Compiled internals use `eqx.filter_jit`.
- **Full precision.** Every JAX matrix product (`jnp.matmul`, `jnp.einsum`, `jnp.tensordot`;
  never a bare `@` on JAX arrays) passes `precision=EXACT` from `_internal.py`, so that float32
  on a GPU does not run in TF32. The one exception is the multipole contraction, whose precision
  the user chooses with `XLAKernels(precision=...)`. `tests/test_precision.py` checks the traced
  programs.
- **Transforms.** Everything works under `jax.jit` and `eqx.filter_jit`. Arrays that set shapes
  (shells, pairs, group labels) must be concrete and are read with NumPy; host-side constants are
  built under `jax.ensure_compile_time_eval()`, so they work when first reached inside a trace.
- **Private and shared names.** A module-level name without a leading underscore is imported
  from its module elsewhere: by `cryospectra/__init__.py` (the public API) or by a sibling
  module. A name used only in its own module starts with an underscore. Helpers shared across
  the package live in `_internal.py`, and those shared by the engines in `_engines/internal.py`.
  `tests/test_naming.py` checks this.
- **Names.** Inputs are rfft spectra: `rfft_spectrum_1` and `rfft_spectrum_2` as arguments,
  `rfft_1` and `rfft_2` as local names in examples. "Map" means an image (2D) or a volume (3D).
- **Docstrings** describe arguments and returns, and the conventions a result follows.

## Adding a statistic

1. Write the engine against a **brute-force reference**: a direct sum over the configurations on a
   small grid, in `tests/reference_*.py`. The bispectrum, trispectrum and multipole engines match
   theirs to rounding; the power spectrum's engine is itself a direct sum.
2. Return the sums with their counts, and the literature's normalization, as an Equinox module.
3. Support `pairs`, sharing each input's own work; test that pairs match single calls.
4. Teach the readers in `src/cryospectra/_estimators/statistics.py` to read the new sums, add a
   top-level function in `_functions.py` if it is a common case, and add the API entries.
5. Compare with an established implementation where one exists (as with PolyBin3D).

## Pull requests

Keep changes focused, add tests with them, and describe what changed and why. Changes to the
statistics' definitions or normalizations should cite their source.
