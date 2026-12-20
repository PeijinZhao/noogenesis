"""Lenia (Chan, 2019): a continuous generalisation of the Game of Life."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from noogenesis.substrates._grid import distance_grid
from noogenesis.substrates.base import Substrate


@dataclass(frozen=True)
class Lenia(Substrate):
    """Single-channel Lenia with an exponential kernel core and a Gaussian growth function.

    One update is ``A <- clip(A + G(K * A) / T, 0, 1)``, where ``K`` is a ring kernel of
    radius ``R`` and ``G(u) = 2 exp(-(u - mu)^2 / (2 sigma^2)) - 1``. The defaults are the
    parameters of *Orbium*, the best-known Lenia glider (Chan, 2019).

    Attributes:
        R: kernel radius in cells.
        T: time resolution. Each update applies ``1 / T`` of the growth.
        mu: centre of the growth function.
        sigma: width of the growth function.
        peaks: relative heights of the kernel's concentric rings.
    """

    R: float = 13.0
    T: float = 10.0
    mu: float = 0.15
    sigma: float = 0.015
    peaks: tuple[float, ...] = (1.0,)
    _kernel_fft_cache: dict[tuple[int, int], np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.R <= 0 or self.T <= 0 or self.sigma <= 0:
            raise ValueError("R, T and sigma must be positive")
        if not self.peaks:
            raise ValueError("peaks must contain at least one ring height")

    def kernel(self, shape: tuple[int, int]) -> np.ndarray:
        """Return the normalised kernel on a grid of ``shape``, centred on cell ``(0, 0)``."""
        if min(shape) <= 2 * self.R:
            raise ValueError(f"grid {shape} is too small for a kernel of radius {self.R}")
        d = distance_grid(shape) / self.R
        n_rings = len(self.peaks)
        scaled = d * n_rings
        ring = np.minimum(scaled.astype(int), n_rings - 1)
        frac = scaled - ring
        inside = (d < 1.0) & (frac > 0.0) & (frac < 1.0)
        core = np.zeros(shape)
        f = frac[inside]
        core[inside] = np.exp(4.0 - 1.0 / (f * (1.0 - f)))
        k = np.asarray(self.peaks, dtype=float)[ring] * core
        return k / k.sum()

    def growth(self, u: np.ndarray) -> np.ndarray:
        """Map a potential to a growth rate in ``[-1, 1]``."""
        return 2.0 * np.exp(-0.5 * ((u - self.mu) / self.sigma) ** 2) - 1.0

    def potential(self, state: np.ndarray) -> np.ndarray:
        """Return the convolution ``K * A`` of the state with the kernel."""
        a = np.asarray(state, dtype=float)
        return np.fft.irfft2(np.fft.rfft2(a) * self._kernel_fft(a.shape), s=a.shape)

    def step(self, state: np.ndarray) -> np.ndarray:
        a = np.asarray(state, dtype=float)
        return np.clip(a + self.growth(self.potential(a)) / self.T, 0.0, 1.0)

    def random_state(
        self,
        shape: tuple[int, int] = (128, 128),
        patch: int | None = None,
        seed: int | None = None,
    ) -> np.ndarray:
        """Return uniform noise in a centred square patch (default: half the grid)."""
        rng = np.random.default_rng(seed)
        size = min(shape) // 2 if patch is None else patch
        state = np.zeros(shape)
        i0, j0 = (shape[0] - size) // 2, (shape[1] - size) // 2
        state[i0 : i0 + size, j0 : j0 + size] = rng.random((size, size))
        return state

    def _kernel_fft(self, shape: tuple[int, int]) -> np.ndarray:
        key = (int(shape[0]), int(shape[1]))
        if key not in self._kernel_fft_cache:
            self._kernel_fft_cache[key] = np.fft.rfft2(self.kernel(key))
        return self._kernel_fft_cache[key]
