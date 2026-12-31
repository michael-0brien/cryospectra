# Reading and combining sums

Sums from an estimator are read with `correlate_shells` (how alike two inputs are, per
configuration and bin) and `estimate_polyspectrum` (how much structure there is).
`pool_correlation` reduces binned sums to one weighted correlation per pair of inputs; with
`pair_matrix`, a table of correlations between maps:

```python
sums = cryospectra.BinnedTrispectrum(grid, shell_1, shell_2)(rffts, None, pairs=pairs)
rho = cryospectra.pool_correlation(sums, lambda k: k <= 0.05)
correlations = cryospectra.pair_matrix(rho, sums, diagonal=1.0)
```

The same lines work for FSC sums (`BinnedPowerspectrum`).

## Reading sums

::: cryospectra.correlate_shells

::: cryospectra.estimate_polyspectrum

::: cryospectra.connected_fraction

## Pooling

::: cryospectra.pairwise_correlation

::: cryospectra.pool_correlation

## Results over pairs of inputs

::: cryospectra.concatenate_sums

::: cryospectra.pair_matrix

## Deconvolution

Undoing a known mixing of the multipoles, before reading them; see
[Deconvolution](../statistics.md#deconvolution).

::: cryospectra.deconvolve

::: cryospectra.GridDeconvolution
