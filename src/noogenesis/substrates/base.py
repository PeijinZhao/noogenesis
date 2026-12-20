"""Common interface for the dynamical systems in noogenesis."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

StepFn = Callable[[np.ndarray], np.ndarray]
"""A function mapping a state to the next state without modifying its input."""


def simulate(step: StepFn, state: np.ndarray, steps: int, every: int = 1) -> np.ndarray:
    """Iterate ``step`` from ``state`` and return the visited states.

    Returns an array of shape ``(steps // every, *state.shape)`` that holds the states after
    ``every, 2 * every, ...`` updates. The initial state is not included.
    """
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if every < 1:
        raise ValueError(f"every must be at least 1, got {every}")
    current = np.asarray(state)
    frames = []
    for t in range(1, steps + 1):
        current = step(current)
        if t % every == 0:
            frames.append(current)
    if not frames:
        return np.empty((0, *current.shape), dtype=current.dtype)
    return np.stack(frames)


class Substrate(ABC):
    """A discrete-time dynamical system on a two-dimensional toroidal grid.

    States are NumPy arrays whose first two axes index the grid. Any further axis holds
    channels. :meth:`step` must return a new array and leave its input untouched, so that a
    trajectory can be branched into a perturbed and an unperturbed copy.
    """

    @abstractmethod
    def step(self, state: np.ndarray) -> np.ndarray:
        """Return the state after one update."""

    def run(self, state: np.ndarray, steps: int) -> np.ndarray:
        """Return the state after ``steps`` updates."""
        current = np.asarray(state)
        for _ in range(steps):
            current = self.step(current)
        return current

    def trajectory(self, state: np.ndarray, steps: int, every: int = 1) -> np.ndarray:
        """Return the states after ``every, 2 * every, ...`` updates (see :func:`simulate`)."""
        return simulate(self.step, state, steps, every)
