"""The base class of the estimators."""

import equinox as eqx

from .._grid import FrequencyGrid


class AbstractEstimator(eqx.Module, strict=True):
    """Base class of the estimators: configured on a `FrequencyGrid`, then called on the
    inputs' `rfftn` to compute the sums that the readers (`correlate_shells`,
    `estimate_polyspectrum`, `pool_correlation`, ...) turn into statistics.

    The call is not part of this interface, since estimators take different numbers of inputs.
    """

    grid: eqx.AbstractVar[FrequencyGrid]
