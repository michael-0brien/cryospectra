"""Function-style helpers for the tests (`compute_4fsc(rfft_1, rfft_2, radial, k1, k2, ...)`),
written with the public API (`FrequencyGrid` and the estimators). Leg-angle weighting, which is
not public, calls the internal engine directly."""

import numpy as np

import cryospectra
from cryospectra._engines.shells import make_shell_bins, make_shell_indices  # noqa: F401
from cryospectra._engines.trispectrum import _compute_trispectrum_sums, make_valid_shell_pairs  # noqa: F401
from cryospectra._frequencies import make_frequencies, make_radial_frequencies  # noqa: F401
from cryospectra._fsc import compute_fsc  # noqa: F401


def _grid(rfft_spectrum, real_shape, grid_spacing=1.0, shell_width=None):
    return cryospectra.FrequencyGrid(real_shape, grid_spacing, shell_width=shell_width)


def compute_4fsc(
    rfft_spectrum_1,
    rfft_spectrum_2,
    radial_frequencies,
    shell_1,
    shell_2,
    grid_spacing=1.0,
    *,
    real_shape,
    pairs=None,
    ids=None,
    shell_width=None,
    frequencies=None,
    leg_angle_order=0,
    batch_size=None,
):
    if leg_angle_order != 0:
        return _compute_trispectrum_sums(
            rfft_spectrum_1,
            rfft_spectrum_2,
            radial_frequencies,
            shell_1,
            shell_2,
            grid_spacing,
            real_shape=real_shape,
            pairs=pairs,
            ids=ids,
            shell_width=shell_width,
            frequencies=frequencies,
            leg_angle_order=leg_angle_order,
            shell_batch_size=batch_size,
            input_batch_size=batch_size,
        )
    grid = _grid(rfft_spectrum_1, real_shape, grid_spacing, shell_width)
    np.testing.assert_allclose(np.asarray(radial_frequencies), np.asarray(grid.radial_frequencies))
    execution = cryospectra.ExecutionOptions(
        batch_sizes=cryospectra.BatchSizes(shell=batch_size, pair=batch_size)
    )
    estimator = cryospectra.BinnedTrispectrum(grid, shell_1, shell_2, execution=execution)
    return estimator(rfft_spectrum_1, rfft_spectrum_2, pairs=pairs, ids=ids)


def compute_4fsc_multipoles(
    rfft_spectrum_1,
    rfft_spectrum_2,
    frequencies,
    shell_1,
    shell_2,
    *,
    real_shape,
    basis=None,
    batch_size=None,
    shell_width=None,
):
    grid = _grid(rfft_spectrum_1, real_shape, 1.0, shell_width)
    np.testing.assert_allclose(np.asarray(frequencies), np.asarray(grid.frequencies))
    estimator = cryospectra.MultipoleTrispectrum(
        grid,
        shell_1,
        shell_2,
        basis=basis,
    )
    return estimator(rfft_spectrum_1, rfft_spectrum_2)
