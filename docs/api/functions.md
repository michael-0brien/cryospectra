# Functions

The statistics as one-shot functions of rfft spectra (`jnp.fft.rfftn` of each map) and a
`FrequencyGrid`. The one-input functions take one input or a stack of them; the two-input
functions (`fsc`, `tsc`) take two inputs, two stacks of the same length, or one stack with
`pairs`. Each returns an array, and is one call to an [estimator](estimators.md) followed by one
[reader](sums.md#reading-sums).

::: cryospectra.powerspectrum

::: cryospectra.bispectrum

::: cryospectra.trispectrum

::: cryospectra.fsc

::: cryospectra.tsc
