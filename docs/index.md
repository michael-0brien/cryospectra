# cryospectra

**Higher-order Fourier statistics for cryo-EM in JAX: polyspectra and shell correlations.**

Compare cryo-EM maps, and images, beyond the Fourier shell correlation.

## From the FSC to the TSC

A map's **power spectrum** $P(k)$ averages $|F|^2$ over each resolution shell. The **FSC** between
two maps averages $F_a F_b^*$ over each shell and normalizes it: it is the two maps' *cross* power
spectrum, scaled to lie between $-1$ and $1$. Both multiply *two* Fourier coefficients.
`cryospectra` goes on to products of **three** and **four**:

| Fourier coefficients multiplied | One map: how much signal? | Two maps: how alike? |
| --- | --- | --- |
| 2 | `powerspectrum`: the power spectrum | `fsc`: the FSC (FRC for images) |
| 3 | `bispectrum` | none: three coefficients have no shell correlation; cross-bispectra and the bicoherence instead |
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
On an NVIDIA GPU, `pip install "cryospectra[triton-kernels]"` adds optional Triton kernels for
the multipole estimators.

## Quick start

Start from two aligned maps of the same box size, such as half-maps. `cryospectra`'s functions
take each map's Fourier transform as returned by `rfftn` (its **rfft**) and a `FrequencyGrid`,
which holds the box, the voxel size and the **resolution shells**: the FSC's bins, numbered from
0 at low frequency. Here the maps are read with [mrcfile](https://github.com/ccpem/mrcfile).

```python
import jax.numpy as jnp
import mrcfile
import numpy as np
import cryospectra

with mrcfile.open("half_map_1.mrc") as f:
    map_1, voxel_size = f.data.astype(np.float32), float(f.voxel_size.x)
with mrcfile.open("half_map_2.mrc") as f:
    map_2 = f.data.astype(np.float32)

grid = cryospectra.FrequencyGrid(map_1.shape, grid_spacing=voxel_size)   # voxel size in Å
fsc = cryospectra.fsc(jnp.fft.rfftn(map_1), jnp.fft.rfftn(map_2), grid)  # the usual FSC curve
frequency = grid.shell_centres()   # each shell's spatial frequency, in 1/Å
```

The TSC compares the maps two resolution shells at a time: for shells $(k_1, k_2)$, it is the FSC
between the two maps' **pair maps**, each map band-pass filtered to $k_1$ times the same map
filtered to $k_2$, with one value per scale of comparison $|\mathbf K|$. Higher-order statistics
need room around the structure, so pad the maps first, to about three times its diameter (see
[Padding](statistics.md#padding)), keeping the unpadded box's shells:

```python
box, diameter = map_1.shape[0], 64     # the structure's diameter, in voxels
size = 3 * diameter


def pad(m):
    return np.pad(m, [((size - n) // 2, (size - n + 1) // 2) for n in m.shape])


padded_grid = cryospectra.FrequencyGrid((size,) * 3, grid_spacing=voxel_size, shell_width=1 / box)
rfft_1, rfft_2 = jnp.fft.rfftn(pad(map_1)), jnp.fft.rfftn(pad(map_2))

shell_1, shell_2 = padded_grid.valid_shell_pairs(first_shell=1)   # the pairs this box allows
tsc = cryospectra.tsc(rfft_1, rfft_2, padded_grid, shell_1, shell_2, connected=True)
# one row per pair of shells, one column per bin of |K|; nan where a pair cannot reach a bin
```

## Which statistic?

| You want to know | Use |
| --- | --- |
| how well two maps agree, resolution by resolution | `fsc` |
| whether two maps differ by motion or by added material; how they compare at a chosen length scale | `tsc`, with `connected=True` |
| how strongly a map's detail on two shells combines into a third | `bispectrum` |
| the hand of a map, per resolution | `trispectrum` with `parity="odd"`, on shells $k_1 \ne k_2$ |
| how the arrangement of detail differs in shape, not only in scale | `bispectrum` or `trispectrum` with a `basis` (multipoles) |
| how much signal a map has at each resolution | `powerspectrum` |

## With JAX

`cryospectra` is written in [JAX](https://docs.jax.dev) and composes with it:

- **`jax.jit` and `equinox.filter_jit`:** frequency grids and estimators can be closed over or
  passed as arguments.
- **`jax.vmap`** over batches of maps, and **sharding** of stacks of maps across devices.
- **`jax.grad`** with respect to the maps. Gradients stay finite where some values are undefined
  (`nan`, such as $|\mathbf K|$ bins that a pair of shells cannot reach).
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

## License

`cryospectra` is free software, licensed under the
[GNU AGPL-3.0](https://github.com/michael-0brien/cryospectra/blob/main/LICENSE).
