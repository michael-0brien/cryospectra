# Deconvolution

An estimator averages over the grid's Fourier points, not over the continuum. A resolution
shell's grid points sample directions unevenly, with the lattice's symmetry, so the average
weights some directions more than others: the grid is an **angular window**. Multiplying by a
window mixes coefficients, as multiplying a map by a mask mixes its Fourier coefficients. Each
multipole sum responds a little to every multipole, not only its own: for one shell, or one
configuration of shells,

$$
\langle s_j \rangle = \sum_k R_{jk}\, c_k ,
$$

with $c_k$ the true multipoles and $R$ the **response matrix**, the identity for evenly sampled
directions. Deconvolving applies $R^{-1}$, so that the multipoles describe the continuum.

**Binned estimates respond too.** A binned estimate is the monopole alone, so an anisotropic
signal leaks into it. Power that varies with direction as a degree-4 harmonic, and averages to
zero over every continuum shell, still shifts a $32^3$ grid's binned power spectrum by up to a few
percent on its low shells. One number per bin cannot be unmixed: what leaked in was not measured.
Estimate with a basis that covers the signal's anisotropy, deconvolve, and read the monopole:

```python
basis = cryospectra.HarmonicBasis(max_l=4, max_L=4)
power = cryospectra.powerspectrum(rfft, grid, basis=basis, deconvolution=cryospectra.GridDeconvolution())
binned = power[:, 0]  # the monopole: the binned power spectrum, without the grid's response
```

An isotropic signal has nothing to leak, and its binned estimates need no deconvolution. See
[Deconvolution](../statistics.md#deconvolution) for an example and where it applies.

::: cryospectra.deconvolve

::: cryospectra.GridDeconvolution
