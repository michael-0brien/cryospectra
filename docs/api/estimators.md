# Estimators

An **estimator** is configured once, with a `FrequencyGrid` and the shells to use, and then called
on rfft spectra. It returns [sums](sums.md), which a reader turns into a statistic; the
[functions](functions.md) are shortcuts for one estimator call followed by one reader.

Each order has a **binned** estimator and a **multipole** estimator. The multipole estimator
weights configurations by functions of the legs' directions (a [`HarmonicBasis`](multipoles.md)):
by shape and, with rotating multipoles, by orientation. Its monopole is the binned estimator,
added over the length it leaves free (see [One pattern for every
estimator](../statistics.md#rotating-multipoles-resolving-by-orientation)). Given only input 1's
two shells, the trispectrum estimators put input 2 on the same shells, as the TSC does. See
[The statistics](../statistics.md#the-shell-correlation-of-four-coefficients-the-tsc) for what
each computes, and [The polyspectra in full](../statistics.md#the-polyspectra-in-full) for every
configuration. Every estimator takes `execution=`: see [Execution options](execution.md).

## Binned estimators

::: cryospectra.BinnedPowerspectrum

::: cryospectra.BinnedBispectrum

::: cryospectra.BinnedTrispectrum

## Multipole estimators

::: cryospectra.MultipolePowerspectrum

::: cryospectra.MultipoleBispectrum

::: cryospectra.MultipoleTrispectrum

## Shell correlations

Front ends to the estimators above for comparing maps: two maps, or every pair of a stack, with
the shells of a shell correlation chosen for you. They return the same sums.

::: cryospectra.BinnedFSC

::: cryospectra.BinnedTSC

::: cryospectra.MultipoleFSC
