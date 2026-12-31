# Estimators and sums

An **estimator** is configured once, with a `FrequencyGrid` and the shells to use, and then called
on rfft spectra. It returns **sums**: the raw sums over each bin's configurations (a cross sum
and each input's self sum) with their counts. The readers `correlate_shells` (how alike two
inputs are) and `estimate_polyspectrum` (how much structure there is) turn sums into statistics;
see [Reading and combining sums](readers.md). The [functions](functions.md) are shortcuts for one
estimator call followed by one reader.

Each order has a **binned** estimator and a **multipole** estimator. The multipole estimator
weights configurations by functions of the legs' directions (a `HarmonicBasis`): by shape and,
with rotating multipoles, by orientation. Its monopole is the binned estimator, added over the
length it leaves free (see [One pattern for every
estimator](../statistics.md#rotating-multipoles-resolving-by-orientation)). Given only input 1's
two shells, the trispectrum estimators put input 2 on the same shells, as the TSC does. See
[The statistics](../statistics.md#the-shell-correlation-of-four-coefficients-the-tsc) for what
each computes, and [The polyspectra in full](../statistics.md#the-polyspectra-in-full) for every
configuration.

## Binned estimators

::: cryospectra.BinnedPowerspectrum

::: cryospectra.BinnedBispectrum

::: cryospectra.BinnedTrispectrum

## Multipole estimators

::: cryospectra.MultipolePowerspectrum

::: cryospectra.MultipoleBispectrum

::: cryospectra.MultipoleTrispectrum

## Sums

::: cryospectra.BinnedPowerspectrumSums

::: cryospectra.MultipolePowerspectrumSums

::: cryospectra.BinnedBispectrumSums

::: cryospectra.MultipoleBispectrumSums

::: cryospectra.BinnedTrispectrumSums

::: cryospectra.MultipoleTrispectrumSums

## Shell correlations

Front ends to the estimators above for comparing maps: two maps, or every pair of a stack, with
the shells of a shell correlation chosen for you. They return the same sums.

::: cryospectra.BinnedFSC

::: cryospectra.BinnedTSC

::: cryospectra.MultipoleFSC

## Execution options

How an estimator spends memory and time, never what it computes: every estimator and function
takes one as `execution=`.

```python
gpu = cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(shell=16, pair=8))
sums = cryospectra.BinnedTrispectrum(grid, shell_1, shell_2, execution=gpu)(rfft_1, rfft_2)
```

`TritonKernels` needs the optional extra: `pip install "cryospectra[triton-kernels]"`.

::: cryospectra.ExecutionOptions

::: cryospectra.BatchSizes

::: cryospectra.XLAKernels

::: cryospectra.TritonKernels
