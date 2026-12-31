"""
cryospectra: polyspectra and their shell correlations for images and volumes, in JAX.

Inputs are rfft spectra (`jax.numpy.fft.rfftn` of an image or volume), described by a
`FrequencyGrid`. One-shot functions compute a statistic directly:

    grid = cryospectra.FrequencyGrid(real_shape, grid_spacing)
    cryospectra.powerspectrum(rfft, grid)                          # P(k), per shell
    cryospectra.bispectrum(rfft, grid, k1, k2, k3)                 # B(k1, k2, k3)
    cryospectra.trispectrum(rfft, grid, k1, k2)                    # connected T, per |K| bin
    cryospectra.fsc(rfft_1, rfft_2, grid)                          # Fourier shell correlation
    cryospectra.tsc(rfft_1, rfft_2, grid, k1, k2, connected=True)  # trispectral shell correlation

Estimators compute sums once, which can then be read in several ways. To compare a set of maps:

    sums = cryospectra.BinnedTSC(grid, maximum_frequency=1 / 12)(rffts)  # every pair of maps
    cryospectra.correlate_shells(sums, connected=True)  # per pair of shells and |K| bin
    table = cryospectra.pairwise_correlation(sums, connected=True)  # (n, n), pooled

For other configurations, cross-spectra and the parity-odd trispectrum, use the spectrum
estimators (`BinnedPowerspectrum`, `BinnedBispectrum`, `BinnedTrispectrum` and their multipole
forms) directly.
"""

import importlib.metadata

from ._basis import HarmonicBasis as HarmonicBasis
from ._estimators import (
    BinnedBispectrum as BinnedBispectrum,
    BinnedBispectrumSums as BinnedBispectrumSums,
    BinnedFSC as BinnedFSC,
    BinnedPowerspectrum as BinnedPowerspectrum,
    BinnedPowerspectrumSums as BinnedPowerspectrumSums,
    BinnedTrispectrum as BinnedTrispectrum,
    BinnedTrispectrumSums as BinnedTrispectrumSums,
    BinnedTSC as BinnedTSC,
    GridDeconvolution as GridDeconvolution,
    MultipoleBispectrum as MultipoleBispectrum,
    MultipoleBispectrumSums as MultipoleBispectrumSums,
    MultipoleFSC as MultipoleFSC,
    MultipolePowerspectrum as MultipolePowerspectrum,
    MultipolePowerspectrumSums as MultipolePowerspectrumSums,
    MultipoleTrispectrum as MultipoleTrispectrum,
    MultipoleTrispectrumSums as MultipoleTrispectrumSums,
    concatenate_sums as concatenate_sums,
    connected_fraction as connected_fraction,
    correlate_shells as correlate_shells,
    deconvolve as deconvolve,
    estimate_polyspectrum as estimate_polyspectrum,
    pair_matrix as pair_matrix,
    pairwise_correlation as pairwise_correlation,
    pool_correlation as pool_correlation,
)
from ._execution import (
    BatchSizes as BatchSizes,
    ExecutionOptions as ExecutionOptions,
    TritonKernels as TritonKernels,
    XLAKernels as XLAKernels,
)
from ._functions import (
    bispectrum as bispectrum,
    fsc as fsc,
    powerspectrum as powerspectrum,
    trispectrum as trispectrum,
    tsc as tsc,
)
from ._grid import FrequencyGrid as FrequencyGrid
from ._rotate import rotate_multipoles as rotate_multipoles


__version__ = importlib.metadata.version("cryospectra")
