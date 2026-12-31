"""The interface the engines need from a basis of multipoles (private)."""

from abc import abstractmethod

import equinox as eqx
from jaxtyping import Array, Float


class AbstractBasis(eqx.Module, strict=True):
    """A basis of multipoles: the functions of the legs' directions that weight configurations.

    A basis evaluates its functions and describes them to the engines: their labels and names,
    their behaviour under p -> -p and under a mirror image, and the blocks a rotation mixes, with
    the matrices that `rotate_multipoles` applies."""

    @abstractmethod
    def __call__(self, *directions: Float[Array, "... d"]) -> Float[Array, "... n_multipoles"]:
        """Every function at the given unit directions, one array per leg."""

    @abstractmethod
    def _labels(self, n_dims: int, n_legs: int) -> tuple:
        """Each function's label, in the order of the results' last axis."""

    @abstractmethod
    def _names(self, n_dims: int, n_legs: int) -> tuple[str, ...]:
        """A readable name for each function."""

    @abstractmethod
    def _parities(self, n_dims: int, n_legs: int) -> tuple[str, ...]:
        """Each function's behaviour under a mirror image: "even", "odd" or "none"."""

    @abstractmethod
    def _inversion_odd(self, n_dims: int, n_legs: int) -> tuple[bool, ...]:
        """Whether each function changes sign under p -> -p (its imaginary part is read)."""

    @abstractmethod
    def _blocks(self, n_dims: int, n_legs: int) -> tuple[tuple[int, int, int], ...]:
        """The functions a rotation mixes together, as (start, size, rotation degree)."""

    @abstractmethod
    def _rotation(self, n_dims: int, n_legs: int, rotation) -> list:
        """The matrix by which `rotation` mixes each block (a basis without one raises)."""
