"""Grid helpers shared by the continuous substrates. All grids are tori."""

from __future__ import annotations

import numpy as np


def distance_grid(shape: tuple[int, int]) -> np.ndarray:
    """Return the toroidal distance of every cell from cell ``(0, 0)``.

    Kernels built on this grid are centred on the origin, which is the layout FFT
    convolution expects, so no ``fftshift`` is needed.
    """
    rows = np.fft.fftfreq(shape[0]) * shape[0]
    cols = np.fft.fftfreq(shape[1]) * shape[1]
    return np.hypot(rows[:, None], cols[None, :])


def sobel(field: np.ndarray) -> np.ndarray:
    """Estimate the gradient of ``field`` along its first two axes with a Sobel filter.

    ``field`` has shape ``(H, W, ...)``; the result has shape ``(H, W, 2, ...)``, where
    index 0 of the new axis is the derivative along axis 0 and index 1 along axis 1. The
    filter is not normalised, so a unit-slope ramp has gradient 8. This matches the scale
    the published Flow-Lenia dynamics were tuned with. Boundaries wrap.
    """
    d0 = np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)
    d0 = np.roll(d0, 1, axis=1) + 2.0 * d0 + np.roll(d0, -1, axis=1)
    d1 = np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)
    d1 = np.roll(d1, 1, axis=0) + 2.0 * d1 + np.roll(d1, -1, axis=0)
    return np.stack([d0, d1], axis=2)
