# cryospectra

**Higher-order Fourier statistics for cryo-EM in JAX: polyspectra and shell correlations.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25848094.svg)](https://doi.org/10.5281/zenodo.25848094)

## From the FSC to the TSC

A map's **power spectrum** $P(k)$ averages $|F|^2$ over each resolution shell. The **FSC** between
two maps averages $F_a F_b^*$ over each shell and normalizes it: it is the two maps' *cross* power
spectrum, scaled to lie between $-1$ and $1$. Both multiply *two* Fourier coefficients.
`cryospectra` goes on to products of **three** and **four**:

| Fourier coefficients multiplied | One map: how much signal? | Two maps: how alike? |
| --- | --- | --- |
| 2 | `powerspectrum`: the power spectrum | `fsc`: the FSC (FRC for images) |
| 3 | `bispectrum` | — |
| 4 | `trispectrum` | `tsc`: trispectral shell correlation |

The power spectrum and the FSC compare each Fourier coefficient only with its partner at the same
frequency, so they are blind to how detail at one resolution is arranged relative to detail at
another. Higher-order statistics measure exactly that, and keep the FSC's symmetries: the TSC does
not change when both maps are shifted or rotated together, or when either is rescaled. Its
**connected** version removes what the power spectrum already determines, so independent noise
leaves it unbiased.

These statistics come from cosmology; [The statistics](statistics.md) introduces them, with
references.

## Installation

```bash
pip install cryospectra
```

`cryospectra` runs on [JAX](https://docs.jax.dev), on CPU or GPU; install JAX for your hardware
first, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
On an NVIDIA GPU, `pip install "cryospectra[triton]"` adds optional Triton kernels for
the multipole estimators.

## Quick start

Every function takes each map's Fourier transform as returned by `jnp.fft.rfftn` and a
`FrequencyGrid`, which holds the box, the voxel size and the **resolution shells**: the FSC's
bins, numbered from 0 at low frequency.

```python
import jax.numpy as jnp
import cryospectra

grid = cryospectra.FrequencyGrid(map_1.shape, grid_spacing=voxel_size)
rfft_1, rfft_2 = jnp.fft.rfftn(map_1), jnp.fft.rfftn(map_2)

power = cryospectra.powerspectrum(rfft_1, grid)             # one value per shell
fsc = cryospectra.fsc(rfft_1, rfft_2, grid)                 # one value per shell
bispectrum = cryospectra.bispectrum(rfft_1, grid, 2, 3, 4)  # on shells 2, 3 and 4
tsc = cryospectra.tsc(rfft_1, rfft_2, grid, 2, 3)           # one value per |K| bin
```

Higher-order statistics need room around the structure: pad the maps to about three times its
diameter first (see [Padding](statistics.md#padding)).

## Which statistic?

| You want to know | Use |
| --- | --- |
| how well two maps agree, resolution by resolution | `fsc` |
| how two maps compare across pairs of resolution shells, beyond the FSC | `tsc`, with `connected=True` |
| how strongly a map's detail on two shells combines into a third | `bispectrum` |
| the hand of a map, per resolution | `trispectrum` with `parity="odd"`, on shells $k_1 \ne k_2$ |
| how the arrangement of detail differs in shape, not only in scale | `bispectrum` or `trispectrum` with a `basis` (multipoles) |
| how much signal a map has at each resolution | `powerspectrum` |

## With JAX

`cryospectra` is written in [JAX](https://docs.jax.dev) and composes with it:

- **Transformations:** `jax.jit`, `jax.vmap`, `jax.grad` and `jax.value_and_grad`, and their
  Equinox analogs `equinox.filter_jit`, `equinox.filter_vmap`, `equinox.filter_grad` and
  `equinox.filter_value_and_grad`. Frequency grids and estimators are Equinox modules: close over
  them, or pass them as arguments to the `filter_*` transformations.
- **`vmap`** over batches of maps, and **sharding** of stacks of maps across devices.
- **Gradients** with respect to the maps stay finite where some values are undefined (`nan`, such
  as $|\mathbf K|$ bins that a pair of shells cannot reach).
- **Shells** decide the structure of the computation, so they must be concrete: Python ints or
  tuples (static under `equinox.filter_jit`), or arrays from outside the transformed function.

## Going further

- [The statistics](statistics.md): what each statistic computes, starting from the power spectrum
  and the FSC.
- [Polyspectra and higher-order shell correlations](examples/polyspectra.md): what the FSC leaves
  out, pair maps, the bispectrum and trispectrum, and the TSC.
- [Multipoles: angular decompositions of polyspectra](examples/multipoles.md): the shapes of
  triangles, and anisotropy, from a filament's direction to direction-dependent resolution.
- [Gradients and JAX transformations](examples/gradients.md): aligning two maps, rotation and
  shift, by maximizing their FSC with L-BFGS, with `grad`, `jit` and `vmap`.
- [Organizing an ensemble of maps](examples/ensemble.md): sorting maps by composition and
  conformation, without labels.
- [Parity-odd polyspectra: the hand of a map](examples/parity.md): telling a map from its mirror
  image.

## Citation

If you use `cryospectra`, please cite it:

```bibtex
@software{obrien_cryospectra,
  author    = {O'Brien, Michael},
  title     = {cryospectra: higher-order Fourier statistics for cryo-EM in JAX},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25848094},
  url       = {https://doi.org/10.5281/zenodo.25848094},
}
```

This DOI covers every version; each release also has its own on
[Zenodo](https://doi.org/10.5281/zenodo.25848094).

`cryospectra` adapts statistics and methods from the cosmology literature: the
[references](statistics.md#references) list the works to cite for the parts you use.

## License

`cryospectra` is free software, licensed under the
[GNU AGPL-3.0](https://github.com/michael-0brien/cryospectra/blob/main/LICENSE).
