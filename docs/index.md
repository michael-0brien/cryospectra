# cryospectra

**Higher-order Fourier statistics for cryo-EM in JAX: polyspectra and shell correlations.**

Compare cryo-EM maps, and images, beyond the Fourier shell correlation.

## From the FSC to the TSC

You know two statistics of Fourier coefficients already. A map's **power spectrum** $P(k)$ averages
$|F|^2$ over each resolution shell. The **FSC** between two maps averages the product $F_a F_b^*$
over each shell and normalizes it: it is the two maps' *cross* power spectrum, scaled to lie
between $-1$ and $1$.

Both multiply *two* Fourier coefficients. cryospectra goes further, to products of **three** and
**four**, and offers, for each, the same pair of statistics:

| Fourier coefficients multiplied | One map: how much signal? | Two maps: how alike? |
| --- | --- | --- |
| 2 | `powerspectrum`: the power spectrum | `fsc`: the FSC (FRC for images) |
| 3 | `bispectrum` | none: three coefficients have no shell correlation; cross-bispectra and the bicoherence instead |
| 4 | `trispectrum` | `tsc`: trispectral shell correlation |

Why multiply more coefficients? The power spectrum and the FSC compare each Fourier coefficient
only with its partner at the same frequency, so they are blind to how coefficients at *different*
frequencies relate: how detail at one resolution is arranged relative to detail at another.
Higher-order statistics measure exactly that.

They keep the symmetries that make the FSC useful. Like the FSC, the TSC does not change when both
maps are shifted or rotated together, or when either map is rescaled: it compares structure, not
position, orientation or scale. Its **connected** version removes the part that the power
spectrum already determines (what a phase-randomized map with the same power spectrum would give),
so it reports only what the FSC cannot, and independent noise leaves it unbiased.

The examples show what this makes possible: telling a domain that *moved* from material that was
*added* (two changes that can lower the FSC in the same way), and detecting a map's **hand**, which
the FSC and the power spectrum cannot.

These higher-order statistics come from **cosmology**, where they measure structure in the cosmic
microwave background and the distribution of galaxies. cryospectra adapts them to cryo-EM;
[The statistics](statistics.md) introduces them, with references to the cosmology literature.

## Installation

```bash
pip install cryospectra
```

cryospectra runs on [JAX](https://docs.jax.dev), on CPU or GPU; install JAX for your hardware
first, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).
On an NVIDIA GPU, `pip install "cryospectra[triton-kernels]"` adds optional Triton kernels for
the multipole trispectrum (`TritonKernels`; see [With JAX](#with-jax)).

## Quick start

Start from two aligned maps of the same box size: half-maps, or two reconstructions. cryospectra's
functions take each map's Fourier transform as returned by `rfftn` (the half-transform of a real
map, as in NumPy; its **rfft**) and a `FrequencyGrid`, which holds the box, the voxel size and the
**resolution shells**: the FSC's bins, numbered from 0 at low frequency. Here the maps are read
with [mrcfile](https://github.com/ccpem/mrcfile) (`pip install mrcfile`).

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

The TSC compares the maps two resolution shells at a time. For a pair of shells $(k_1, k_2)$, it
multiplies each map's band-pass filtered versions at $k_1$ and at $k_2$ (its **pair map**) and
computes the FSC between the two maps' pair maps, one value per scale of comparison $|\mathbf K|$
(see [The statistics](statistics.md)). Higher-order statistics need room around the structure, so
pad the maps first, to about three times the structure's diameter (see
[Padding](statistics.md#padding)); zero-padding adds no information. Keep the shells as wide as
the unpadded box's, `1 / box` in cycles per voxel:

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

`connected=True` gives the connected TSC, without the part that the power spectra already fix
(see [The disconnected part](statistics.md#the-disconnected-part)). Every function also accepts
stacks of maps, to compute many at once.

## Functions, estimators and sums

The functions above (`powerspectrum`, `bispectrum`, `trispectrum`, `fsc`, `tsc`) are one-shot
shortcuts. Each is one call to an **estimator**, such as `cryospectra.BinnedTrispectrum`: an
object configured once with a grid and shells, then called on maps. An estimator returns
**sums**, the raw sums over each bin's configurations with their counts, and **readers** turn
sums into statistics: `correlate_shells` (how alike two maps are) and `estimate_polyspectrum`
(how much structure there is). The same TSC as above, in two steps:

```python
estimator = cryospectra.BinnedTrispectrum(padded_grid, shell_1, shell_2)
sums = estimator(rfft_1, rfft_2)
tsc = cryospectra.correlate_shells(sums, connected=True)
trispectrum = cryospectra.estimate_polyspectrum(sums)  # connected trispectrum, in physical units
```

Use the estimators to add sums over shells or $|\mathbf K|$ bins before taking ratios, to read
several statistics from one computation, or to process many maps in blocks from disk (see
[Reading and combining sums](api/readers.md)). Each function's documentation shows which
estimator it calls.

## Which statistic?

| You want to know | Use |
| --- | --- |
| how well two maps agree, resolution by resolution | `fsc` |
| whether two maps differ by motion or by added material; how they compare at a chosen length scale | `tsc`, with `connected=True` |
| whether combining two maps' detail across resolutions agrees, whichever map supplies which | `tsc`, with `pairing="cross"` |
| how strongly a map's detail on two shells combines into a third | `bispectrum` with `normalization="power"`: the bicoherence |
| the hand of a map, per resolution | `trispectrum` with `parity="odd"` and `normalization="power"`, on shells $k_1 \ne k_2$ |
| how the arrangement of detail differs in shape, not only in scale | `bispectrum` or `trispectrum` with a `basis` (multipoles) and `normalization="power"` |
| how much signal a map has at each resolution | `powerspectrum` |

## With JAX

cryospectra is written in [JAX](https://docs.jax.dev) and composes with it:

- **`jax.jit` and `equinox.filter_jit`:** frequency grids and estimators can be closed over or
  passed as arguments.
- **`jax.vmap`** over batches of maps, and **sharding** of stacks of maps across devices.
- **`jax.grad`** with respect to the maps. Gradients stay finite where some values are undefined
  (`nan`, such as $|\mathbf K|$ bins that a pair of shells cannot reach).
- **Shells** (and the `pairs` argument of the estimators) decide the structure of the computation,
  so they must be concrete: Python ints or tuples (static under `equinox.filter_jit`), or arrays
  from outside the transformed function.

**Memory and speed** are set by one `ExecutionOptions`, passed as `execution=` to any estimator
or function (see [Execution options](api/estimators.md#execution-options)); results do not depend
on it, up to rounding. On a CPU, keep the defaults. On a GPU, `BatchSizes` computes several shell
configurations or pairs of maps at once, at more memory:

```python
gpu = cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(shell=16, pair=8))
tsc = cryospectra.tsc(rfft_1, rfft_2, padded_grid, shell_1, shell_2, execution=gpu)
```

The multipole trispectrum is faster on a GPU with
`kernels=cryospectra.XLAKernels(precision="tf32x3")` (tensor cores, as accurate in practice), or,
on volumes, with `kernels=cryospectra.TritonKernels()` (`pip install
"cryospectra[triton-kernels]"`), which also takes less memory. Short of memory at high multipole
degrees, `BatchSizes(harmonic=...)` builds each leg's harmonics a batch at a time.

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

cryospectra is free software, licensed under the
[GNU AGPL-3.0](https://github.com/michael-0brien/cryospectra/blob/main/LICENSE).
