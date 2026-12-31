<h1 align="center">cryospectra</h1>

<p align="center">
  <a href="https://github.com/michael-0brien/cryospectra/actions/workflows/ci.yml"><img src="https://github.com/michael-0brien/cryospectra/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://michael-0brien.github.io/cryospectra/"><img src="https://img.shields.io/badge/docs-cryospectra-blue" alt="Documentation"></a>
  <a href="https://doi.org/10.5281/zenodo.25848094"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25848094.svg" alt="DOI"></a>
</p>

<p align="center"><b>Higher-order Fourier statistics for cryo-EM in JAX: polyspectra and shell correlations.</b></p>

> **Status: experimental.** `cryospectra` is a research library, built in particular to integrate
> with [cryoJAX](https://github.com/michael-0brien/cryojax).

## Summary

The FSC multiplies two Fourier coefficients: it is the cross power spectrum of two maps,
normalized shell by shell. `cryospectra` computes the statistics that multiply **three** and
**four**: for one map, the **bispectrum** and **trispectrum**; between two maps, the
**trispectral shell correlation** (TSC). They measure how detail at one resolution is arranged
relative to detail at another, which the FSC cannot see, and keep its symmetries: the TSC does
not change when both maps are shifted or rotated together, or when either is rescaled.

These statistics, and the fast FFT-based estimators that compute them, come from cosmology (see
the citations below). `cryospectra` runs on CPU or GPU.

## Documentation

See the [documentation](https://michael-0brien.github.io/cryospectra/) for an introduction, the
definitions of the statistics, worked examples, and the API reference.

## Installation

`cryospectra` needs Python 3.11 or later. Install JAX for your CPU or GPU first, following the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html), then:

```bash
pip install cryospectra
```

On an NVIDIA GPU, `pip install "cryospectra[triton]"` adds optional Triton kernels for
the multipole estimators.

## Getting started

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
diameter first (see [Padding](https://michael-0brien.github.io/cryospectra/statistics/#padding)).
Every function works with `jax.jit`, `jax.vmap` and `jax.grad`.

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

`cryospectra` also adapts statistics and methods from the cosmology literature; please cite the
works you use:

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
- The parity-odd trispectrum: W. R. Coulton, O. H. E. Philcox and F. Villaescusa-Navarro,
  "Signatures of a parity-violating universe," *Phys. Rev. D* **109**, 023531 (2024),
  arXiv:2306.11782.
- Conventions shared with cryoJAX: M. O'Brien et al., cryoJAX,
  https://github.com/michael-0brien/cryojax.

## Contributing

Contributions are welcome: see
[CONTRIBUTING.md](https://github.com/michael-0brien/cryospectra/blob/main/CONTRIBUTING.md).

## License

Copyright © 2026 Michael O'Brien.

`cryospectra` is free software: you can redistribute it and/or modify it under the terms of the
[GNU Affero General Public License, version 3](https://github.com/michael-0brien/cryospectra/blob/main/LICENSE)
(AGPL-3.0). Its shell and frequency conventions are adapted from
[cryoJAX](https://github.com/michael-0brien/cryojax), which is also licensed under the AGPL-3.0.
