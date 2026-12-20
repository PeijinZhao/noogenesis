"""Null-model dynamics used to calibrate the perturbational measures.

A complexity measure is only informative if it separates interesting dynamics from simple
ones. These controls have known, simple responses to a perturbation:

* :class:`Frozen` keeps the perturbation exactly where it was applied.
* :class:`Diffusion` spreads it smoothly and isotropically, then lets it fade.
* :class:`Shift` carries it across the grid without changing its shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from noogenesis.substrates.base import Substrate


@dataclass(frozen=True)
class Frozen(Substrate):
    """Identity dynamics: every update returns an unchanged copy of the state."""

    def step(self, state: np.ndarray) -> np.ndarray:
        return np.array(state, copy=True)


@dataclass(frozen=True)
class Diffusion(Substrate):
    """Linear, mass-conserving diffusion: an explicit heat-equation step on a torus.

    Each update adds ``rate`` times the five-point Laplacian along the two grid axes. The
    scheme is stable for ``0 < rate <= 0.25``.
    """

    rate: float = 0.2

    def __post_init__(self) -> None:
        if not 0.0 < self.rate <= 0.25:
            raise ValueError(f"rate must be in (0, 0.25] for a stable scheme, got {self.rate}")

    def step(self, state: np.ndarray) -> np.ndarray:
        a = np.asarray(state, dtype=float)
        laplacian = (
            np.roll(a, 1, axis=0)
            + np.roll(a, -1, axis=0)
            + np.roll(a, 1, axis=1)
            + np.roll(a, -1, axis=1)
            - 4.0 * a
        )
        return a + self.rate * laplacian


@dataclass(frozen=True)
class Shift(Substrate):
    """Rigid translation: every update rolls the state by ``offset`` cells.

    Nothing new is ever generated: the response to a perturbation is the same shape at a
    new place. A measure that scores this control highly is rewarding motion, not
    complexity.
    """

    offset: tuple[int, int] = (1, 0)

    def step(self, state: np.ndarray) -> np.ndarray:
        return np.roll(np.asarray(state), self.offset, axis=(0, 1))
