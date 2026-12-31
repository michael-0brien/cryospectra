# Execution options

How an estimator spends memory and time, never what it computes: every estimator and function
takes one as `execution=`.

```python
gpu = cryospectra.ExecutionOptions(batch_sizes=cryospectra.BatchSizes(shell=16, pair=8))
sums = cryospectra.BinnedTrispectrum(grid, shell_1, shell_2, execution=gpu)(rfft_1, rfft_2)
```

`TritonKernels` needs the optional extra: `pip install "cryospectra[triton]"`.

::: cryospectra.ExecutionOptions

::: cryospectra.BatchSizes

::: cryospectra.XLAKernels

::: cryospectra.TritonKernels
