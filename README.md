<h1 align="center">cryospectra</h1>

<p align="center">
  <a href="https://github.com/michael-0brien/cryospectra/actions/workflows/ci.yml"><img src="https://github.com/michael-0brien/cryospectra/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://michael-0brien.github.io/cryospectra/"><img src="https://img.shields.io/badge/docs-cryospectra-blue" alt="Documentation"></a>
</p>

<p align="center"><b>Higher-order Fourier statistics for cryo-EM in JAX: polyspectra and shell correlations.</b></p>

> **Status: experimental.** cryospectra is a research library for using higher-order Fourier
> statistics (polyspectra and their shell correlations) in cryo-EM, built in particular to
> integrate with [cryoJAX](https://github.com/michael-0brien/cryojax). Its API may still change
> between releases.

## Summary

If you know the power spectrum and the FSC, you know where cryospectra starts. The FSC is the cross
power spectrum of two maps, normalized shell by shell: it multiplies two Fourier coefficients.
cryospectra adds the statistics that multiply **three** and **four**: for one map, the
**bispectrum** and **trispectrum**; between two maps, their cross-spectra and the **trispectral
shell correlation** (TSC).

The FSC compares each Fourier coefficient only with its partner at the same frequency, so it is
blind to how coefficients at *different* frequencies relate: how detail at one resolution is
arranged relative to detail at another. These statistics measure that, while keeping the
symmetries that make the FSC useful: like the FSC, the TSC does not change when both maps are
shifted or rotated together, or when either is rescaled. Its connected version removes what the
FSC already measures and is unbiased by independent noise. Applications in the documentation
include telling a domain that *moved* from material that was *added*, and detecting a map's
**hand**.

These statistics come from cosmology, where they measure structure in the cosmic microwave
background and in galaxy surveys. cryospectra computes them with the **fast, FFT-based
estimators** developed there: each polyspectrum is a sum of products of band-pass filtered maps,
so it costs a few FFTs per configuration rather than a sum over every triangle or quadrilateral of
frequencies ([PolyBin3D](https://github.com/oliverphilcox/PolyBin3D), Philcox & Flöss 2024;
[PolySpec](https://github.com/oliverphilcox/PolySpec), Philcox 2023). Multipoles use the same
approach with maps weighted by spherical harmonics (ENCORE, Philcox et al. 2021). cryospectra's
binned polyspectra match PolyBin3D's. See the citations below.

cryospectra is written in [JAX](https://github.com/jax-ml/jax) and runs on CPU or GPU. Its
resolution shells match those of [cryoJAX](https://github.com/michael-0brien/cryojax).

## Documentation

See the [documentation](https://michael-0brien.github.io/cryospectra/) for a step-by-step
introduction, the definitions of the statistics, worked examples, and the API reference.

## Installation

cryospectra needs Python 3.11 or later, and is tested on 3.11 to 3.14. Install JAX first, for
your CPU or GPU, following the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
(for example `pip install -U "jax[cuda13]"` for an NVIDIA GPU). Then:

```bash
pip install cryospectra
```

On an NVIDIA GPU, `pip install "cryospectra[triton-kernels]"` adds optional Triton kernels for
the multipole trispectrum (`TritonKernels`; see below).

For the latest version, install from a clone of this repository:

```bash
git clone https://github.com/michael-0brien/cryospectra
cd cryospectra
pip install -e .
```

## Getting started

Every function takes each map's Fourier transform as returned by `jnp.fft.rfftn` (the
half-transform of a real array; its **rfft**) and a `FrequencyGrid`, which holds the box, the voxel
size and the **resolution shells**: the FSC's bins, numbered from 0 at low frequency. Start from
two aligned maps of the same box, padded to about three times the structure's diameter (see
[Padding](https://michael-0brien.github.io/cryospectra/statistics/#padding)):

```python
import jax.numpy as jnp
import cryospectra

grid = cryospectra.FrequencyGrid(map_1.shape, grid_spacing=voxel_size)
rfft_1, rfft_2 = jnp.fft.rfftn(map_1), jnp.fft.rfftn(map_2)
k1, k2, k3, k4 = 2, 3, 4, 5  # shell indices
```

**Polyspectra:** averages of products of two, three and four Fourier coefficients whose
frequencies lie on the given shells.

```python
power = cryospectra.powerspectrum(rfft_1, grid)                         # one value per shell
bispectrum = cryospectra.bispectrum(rfft_1, grid, k1, k2, k3)
trispectrum = cryospectra.trispectrum(rfft_1, grid, k1, k2, k3, k4)     # one value per |K| bin
```

**Shell correlations:** the FSC correlates two maps shell by shell; the TSC correlates their
**pair maps** (each map band-pass filtered to shell `k1`, times the same map filtered to `k2`),
one value per bin of the scale of comparison $|\mathbf K|$. Both are 1 for identical maps and
unchanged when the maps are swapped or scaled.

```python
fsc = cryospectra.fsc(rfft_1, rfft_2, grid)
tsc = cryospectra.tsc(rfft_1, rfft_2, grid, k1, k2)                     # each map's pair map
tsc_cross = cryospectra.tsc(rfft_1, rfft_2, grid, k1, k2, pairing="cross")  # a leg from each map
```

**Multipoles:** coefficients of an angular decomposition of a binned polyspectrum, by the shape
of its configurations (and, with `HarmonicBasis(max_L=...)`, by orientation); the parity-odd ones
detect a map's hand.

```python
basis = cryospectra.HarmonicBasis(max_l=2)
multipoles = cryospectra.trispectrum(rfft_1, grid, k1, k2, k3, k4, basis=basis)
relative = cryospectra.trispectrum(  # dimensionless: divided by the map's own power
    rfft_1, grid, k1, k2, k3, k4, basis=basis, normalization="power"
)
```

## Many maps, estimators and sums

Every function accepts stacks of maps: one stack for the one-map functions, and two stacks of the
same length (compared element by element), or one stack with `pairs`, for the two-map ones.

```python
import numpy as np

stack = jnp.stack([jnp.fft.rfftn(m) for m in maps])
pairs = np.triu_indices(len(maps), 1)                           # every pair once
tsc = cryospectra.tsc(stack, None, grid, k1, k2, pairs=pairs)   # one row per pair
```

Each function is one call to an **estimator** (`cryospectra.BinnedPowerspectrum`,
`cryospectra.BinnedTrispectrum`, ...), configured once and returning raw binned **sums**, from
which **readers** compute the statistics: `correlate_shells` (how alike two maps are) and
`estimate_polyspectrum` (how much structure there is). Use the estimators directly to add sums
over shells or $|\mathbf K|$ bins before taking ratios, to read several statistics from one
computation, or to turn one set of sums into a table of correlations between maps
(`cryospectra.pool_correlation` with any weight on scale, then `cryospectra.pair_matrix`):

```python
sums = cryospectra.BinnedTrispectrum(grid, k1, k2)(stack, None, pairs=pairs)
tsc = cryospectra.correlate_shells(sums)                       # as cryospectra.tsc above
rho = cryospectra.pool_correlation(sums, lambda k: k <= 0.05)  # one number per pair
table = cryospectra.pair_matrix(rho, sums, diagonal=1.0)       # (n_maps, n_maps)
```

cryospectra never loads files or splits work into chunks: each call computes exactly what it is
given, so memory is yours to control. Results computed block by block are joined with
`cryospectra.concatenate_sums`; see
[`examples/streaming_ensemble.py`](examples/streaming_ensemble.py).

## Gradients and JAX transformations

Estimators and readers are JAX functions: they compile with `jax.jit`, map with `jax.vmap`, and
differentiate with `jax.grad`.

```python
import jax

# `image` and `reference` are 2D arrays with pixel size `pixel_size`
image_grid = cryospectra.FrequencyGrid(image.shape, grid_spacing=pixel_size)
target = jnp.fft.rfft2(reference)
tsc = cryospectra.BinnedTSC(image_grid, maximum_frequency=1 / 15)
similarity = lambda image: cryospectra.pool_correlation(tsc(jnp.fft.rfft2(image), target))
gradient = jax.jit(jax.grad(similarity))(image)  # d(pooled TSC) / d(each pixel)
```

Memory and speed are set by `ExecutionOptions`, passed as `execution=` to any estimator or
function; results do not depend on it, up to rounding. On a GPU, `BatchSizes` computes several
shell configurations or pairs of maps at once, at more memory, and `kernels=TritonKernels()` (or
`XLAKernels(precision="tf32x3")`) speeds up the multipole trispectrum:

```python
gpu = cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(shell=16, pair=8))
tsc = cryospectra.BinnedTSC(image_grid, maximum_frequency=1 / 15, execution=gpu)
```

See the [gradients example](https://michael-0brien.github.io/cryospectra/examples/gradients/).

## Citation

cryospectra's citation, with its Zenodo DOI, will be added here on its first release.

cryospectra adapts statistics and methods from the cosmology literature; please cite the works
you use:

- The isotropic basis: R. N. Cahn and Z. Slepian, "Isotropic N-point basis functions and their
  properties," *J. Phys. A* **56**, 325204 (2023), arXiv:2010.14418; and, in two dimensions,
  O. H. E. Philcox and Z. Slepian, "Efficient computation of N-point correlation functions in D
  dimensions," *PNAS* **119**, e2111366119 (2022), arXiv:2106.10278.
- The estimators: O. H. E. Philcox and T. Flöss, "PolyBin3D: a suite of optimal and efficient
  power spectrum and bispectrum estimators for large-scale structure," arXiv:2404.07249;
  O. H. E. Philcox, "Optimal estimation of the binned mask-free power spectrum, bispectrum, and
  trispectrum on the full sky: scalar edition," arXiv:2303.08828 (2023), the PolySpec code; and
  O. H. E. Philcox, Z. Slepian, J. Hou, C. Warner, R. N. Cahn and D. J. Eisenstein, "ENCORE: an
  $O(N_g^2)$ estimator for galaxy N-point correlation functions," *MNRAS* (2021), arXiv:2105.08722.
- The binned bispectrum: M. Bucher, B. van Tent and C. S. Carvalho, "Detecting bispectral
  acoustic oscillations from inflation using a new flexible estimator," *MNRAS* (2010).
- The parity-odd trispectrum: W. R. Coulton, O. H. E. Philcox and F. Villaescusa-Navarro,
  "Signatures of a parity-violating universe," *Phys. Rev. D* **109**, 023531 (2024),
  arXiv:2306.11782.
- Conventions shared with cryoJAX: M. O'Brien et al., cryoJAX,
  https://github.com/michael-0brien/cryojax.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright © 2026 Michael O'Brien.

cryospectra is free software: you can redistribute it and/or modify it under the terms of the
[GNU Affero General Public License, version 3](LICENSE) (AGPL-3.0). Its shell and frequency
conventions are adapted from [cryoJAX](https://github.com/michael-0brien/cryojax), which is also
licensed under the AGPL-3.0.
