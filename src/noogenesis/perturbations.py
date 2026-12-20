"""Localized perturbations: the simulated counterpart of a TMS pulse.

A perturbation is any callable that maps a state to a new, perturbed state without
modifying its input. Coordinates are ``(row, column)`` and wrap around the torus.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def disk_mask(shape: tuple[int, int], center: tuple[int, int], radius: float) -> np.ndarray:
    """Return a boolean mask of the cells within ``radius`` of ``center`` on a torus."""
    rows, cols = shape
    di = (np.arange(rows) - center[0] + rows // 2) % rows - rows // 2
    dj = (np.arange(cols) - center[1] + cols // 2) % cols - cols // 2
    return di[:, None] ** 2 + dj[None, :] ** 2 <= radius**2


@dataclass(frozen=True)
class Pulse:
    """Add ``amplitude`` to every channel of the cells inside a disk.

    Use it for continuous states (Lenia, Flow-Lenia, the controls). Lenia clips the result
    back into ``[0, 1]`` at its next update; Flow-Lenia gains the added mass.
    """

    center: tuple[int, int]
    radius: float = 3.0
    amplitude: float = 0.5

    def __call__(self, state: np.ndarray) -> np.ndarray:
        out = np.array(state, dtype=float, copy=True)
        out[disk_mask(out.shape[:2], self.center, self.radius)] += self.amplitude
        return out


@dataclass(frozen=True)
class Flip:
    """Invert the binary cells inside a disk: the Game-of-Life counterpart of a pulse."""

    center: tuple[int, int]
    radius: float = 2.0

    def __call__(self, state: np.ndarray) -> np.ndarray:
        out = np.array(state, copy=True)
        mask = disk_mask(out.shape[:2], self.center, self.radius)
        out[mask] = 1 - out[mask]
        return out


def random_sites(
    state: np.ndarray, n: int, seed: int | None = None, min_value: float = 0.0
) -> list[tuple[int, int]]:
    """Pick ``n`` distinct cells whose channel-summed value exceeds ``min_value``.

    Use it to aim perturbations at matter (for example, inside a creature) instead of
    at empty space.
    """
    values = np.asarray(state, dtype=float)
    if values.ndim == 3:
        values = values.sum(axis=-1)
    candidates = np.argwhere(values > min_value)
    if len(candidates) < n:
        raise ValueError(f"only {len(candidates)} cells exceed {min_value}, cannot pick {n}")
    rng = np.random.default_rng(seed)
    chosen = candidates[rng.choice(len(candidates), size=n, replace=False)]
    return [(int(i), int(j)) for i, j in chosen]
