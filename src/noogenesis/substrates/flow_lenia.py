"""Flow-Lenia: mass-conservative Lenia (Plantec et al., 2023; 2025).

Lenia adds growth to a bounded state. Flow-Lenia instead treats the state as matter and moves
it. Each channel's affinity map is computed like Lenia's growth (Plantec et al., eq. 3).
Matter flows up the affinity gradient where it is sparse and down the total-mass gradient
where it is crowded (eq. 5). It is then transported with reintegration tracking (eq. 6),
which conserves total mass exactly.

This is an independent NumPy implementation written from the equations in the papers.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from functools import cached_property
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from noogenesis.substrates._grid import distance_grid, sobel
from noogenesis.substrates.base import Substrate

KERNEL_CUTOFF = 2.0
"""Kernels are zero beyond this multiple of their radius, which bounds every interaction."""

_PRESETS = "noogenesis.presets"


def _floats(values: Iterable[float]) -> tuple[float, ...]:
    return tuple(float(v) for v in values)


@dataclass(frozen=True)
class KernelSpec:
    """One kernel and growth-function pair of a Flow-Lenia rule.

    Attributes:
        r: kernel radius as a fraction of the rule radius ``R``.
        a: centres of the kernel's rings, in units of the kernel radius.
        b: heights of the rings.
        w: widths of the rings.
        mu: centre of the Gaussian growth function.
        sigma: width of the Gaussian growth function.
        h: weight of this pair in the affinity of its target channel.
        c0: source channel, the one that is convolved.
        c1: target channel, the one whose affinity receives the growth.
    """

    r: float
    a: tuple[float, ...]
    b: tuple[float, ...]
    w: tuple[float, ...]
    mu: float
    sigma: float
    h: float
    c0: int = 0
    c1: int = 0

    def __post_init__(self) -> None:
        if not len(self.a) == len(self.b) == len(self.w) >= 1:
            raise ValueError("a, b and w must be non-empty and of equal length")
        if self.r <= 0 or self.sigma <= 0 or min(self.w) <= 0:
            raise ValueError("r, sigma and every ring width w must be positive")


@dataclass(frozen=True)
class FlowLeniaRule:
    """The update rule of a Flow-Lenia world: a shared radius ``R`` and a set of kernels."""

    R: float
    kernels: tuple[KernelSpec, ...]
    channels: int = 1

    def __post_init__(self) -> None:
        if self.R <= 0:
            raise ValueError(f"R must be positive, got {self.R}")
        if self.channels < 1:
            raise ValueError(f"channels must be at least 1, got {self.channels}")
        if not self.kernels:
            raise ValueError("a rule needs at least one kernel")
        for spec in self.kernels:
            if not (0 <= spec.c0 < self.channels and 0 <= spec.c1 < self.channels):
                raise ValueError(f"kernel channels ({spec.c0}, {spec.c1}) out of range")

    @classmethod
    def sample(
        cls,
        seed: int | None = None,
        n_kernels: int = 10,
        channels: int = 1,
        radius: tuple[float, float] = (10.0, 25.0),
    ) -> FlowLeniaRule:
        """Sample a random rule from the Flow-Lenia parameter space.

        The ranges for ``r, a, b, w, mu, sigma, h`` are those of the reference
        implementation. ``radius`` bounds ``R``. The default keeps every kernel inside a
        128 x 128 world. Kernels are assigned to (source, target) channel pairs in
        round-robin order, so every pair is used when ``n_kernels >= channels ** 2``.
        """
        rng = np.random.default_rng(seed)
        pairs = [(c0, c1) for c0 in range(channels) for c1 in range(channels)]
        big_r = float(rng.uniform(*radius))
        kernels = []
        for i in range(n_kernels):
            c0, c1 = pairs[i % len(pairs)]
            kernels.append(
                KernelSpec(
                    r=float(rng.uniform(0.2, 1.0)),
                    a=_floats(rng.uniform(0.0, 1.0, 3)),
                    b=_floats(rng.uniform(0.001, 1.0, 3)),
                    w=_floats(rng.uniform(0.01, 0.5, 3)),
                    mu=float(rng.uniform(0.05, 0.5)),
                    sigma=float(rng.uniform(0.001, 0.18)),
                    h=float(rng.uniform(0.01, 1.0)),
                    c0=c0,
                    c1=c1,
                )
            )
        return cls(R=big_r, kernels=tuple(kernels), channels=channels)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of the rule."""
        return {
            "R": self.R,
            "channels": self.channels,
            "kernels": [asdict(spec) for spec in self.kernels],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FlowLeniaRule:
        """Rebuild a rule from the output of :meth:`to_dict`."""
        kernels = tuple(
            KernelSpec(
                r=float(k["r"]),
                a=_floats(k["a"]),
                b=_floats(k["b"]),
                w=_floats(k["w"]),
                mu=float(k["mu"]),
                sigma=float(k["sigma"]),
                h=float(k["h"]),
                c0=int(k.get("c0", 0)),
                c1=int(k.get("c1", 0)),
            )
            for k in data["kernels"]
        )
        return cls(R=float(data["R"]), kernels=kernels, channels=int(data.get("channels", 1)))

    def save(self, path: str | Path) -> None:
        """Write the rule to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FlowLeniaRule:
        """Read a rule written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @staticmethod
    def presets() -> list[str]:
        """Names of the rules shipped with the package."""
        names = (p.name for p in resources.files(_PRESETS).iterdir())
        return sorted(name.removesuffix(".json") for name in names if name.endswith(".json"))

    @classmethod
    def preset(cls, name: str) -> FlowLeniaRule:
        """Load a rule shipped with the package. See :meth:`presets` for the names."""
        if name not in cls.presets():
            raise ValueError(f"unknown preset {name!r}; available: {', '.join(cls.presets())}")
        text = (resources.files(_PRESETS) / f"{name}.json").read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text)["rule"])


def reintegrate(
    mass: np.ndarray, flow: np.ndarray, dt: float, dd: int = 5, s: float = 0.65
) -> np.ndarray:
    """Transport ``mass`` along ``flow`` for one time step with reintegration tracking.

    Args:
        mass: non-negative array of shape ``(H, W, C)``.
        flow: velocities of shape ``(H, W, 2, C)``. Index 0 of axis 2 is the velocity along
            grid axis 0, index 1 along grid axis 1.
        dt: time step.
        dd: largest distance, in cells, that matter can travel in one step.
        s: half-width of the square each cell's matter is spread over.

    The matter of every cell is spread uniformly over a square of side ``2 s`` centred on its
    displaced position ``x + dt * F(x)``. Each cell receives the fraction of the square that
    overlaps it. The fractions from one source sum to one, so total mass is conserved.
    """
    if not 0.0 < s < dd:
        raise ValueError(f"need 0 < s < dd, got s={s}, dd={dd}")
    limit = dd - s
    shift = np.clip(dt * flow, -limit, limit)
    shift0, shift1 = shift[:, :, 0], shift[:, :, 1]
    cap = min(1.0, 2.0 * s)
    norm = 1.0 / (2.0 * s) ** 2
    # Only offsets that some displaced square can still overlap contribute.
    reach0 = min(dd, int(np.floor(np.abs(shift0).max(initial=0.0) + 0.5 + s)))
    reach1 = min(dd, int(np.floor(np.abs(shift1).max(initial=0.0) + 0.5 + s)))
    out = np.zeros(mass.shape, dtype=float)
    for o0 in range(-reach0, reach0 + 1):
        # After rolling by o0, position p holds the source located at p - o0.
        overlap0 = np.clip(0.5 + s - np.abs(o0 - np.roll(shift0, o0, axis=0)), 0.0, cap)
        weighted = np.roll(mass, o0, axis=0) * overlap0 * norm
        shift1_rolled = np.roll(shift1, o0, axis=0)
        for o1 in range(-reach1, reach1 + 1):
            overlap1 = np.clip(0.5 + s - np.abs(o1 - np.roll(shift1_rolled, o1, axis=1)), 0.0, cap)
            out += np.roll(weighted, o1, axis=1) * overlap1
    return out


@dataclass(frozen=True)
class FlowLenia(Substrate):
    """A Flow-Lenia world: Lenia affinities drive a mass-conserving flow of matter.

    States have shape ``(H, W, C)`` with non-negative entries. One update:

    1. Affinity (eq. 3): ``U_j = sum_i h_i G_i(K_i * A_{c0_i})`` over kernels with ``c1_i = j``,
       with ``G(u) = 2 exp(-(u - mu)^2 / (2 sigma^2)) - 1``.
    2. Flow (eq. 5): ``F_j = (1 - alpha) grad U_j - alpha grad A_sum`` with
       ``alpha = clip((A_sum / beta_A) ** n, 0, 1)`` and ``A_sum`` the total mass per cell.
    3. Transport (eq. 6): :func:`reintegrate`.

    Attributes:
        rule: kernels and growth functions.
        dt: time step.
        dd: largest distance matter can travel in one step, in cells.
        s: half-width of the transported square. It acts like a temperature.
        n: exponent of the crowding weight ``alpha``.
        beta_A: critical mass at which the outward mass gradient takes over.
    """

    rule: FlowLeniaRule
    dt: float = 0.2
    dd: int = 5
    s: float = 0.65
    n: float = 2.0
    beta_A: float = 1.0
    _kernel_fft_cache: dict[tuple[int, int], np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError(f"dt must be positive, got {self.dt}")
        if not 0.0 < self.s < self.dd:
            raise ValueError(f"need 0 < s < dd, got s={self.s}, dd={self.dd}")
        if self.beta_A <= 0:
            raise ValueError(f"beta_A must be positive, got {self.beta_A}")

    @property
    def channels(self) -> int:
        """Number of matter channels."""
        return self.rule.channels

    def kernels(self, shape: tuple[int, int]) -> np.ndarray:
        """Return the normalised kernels, shape ``(H, W, n_kernels)``, centred on ``(0, 0)``.

        Each kernel is ``sigmoid(10 (1 - D)) * sum_j b_j exp(-(D - a_j)^2 / w_j)`` with
        ``D = |x| / (r R)``. This is the ring profile of the reference implementation (the
        paper writes the denominator as ``2 w^2``). The kernel is set to zero for
        ``D >= 2``, where the soft edge is already below 5e-5.
        """
        dist = distance_grid(shape)
        out = np.empty((*shape, len(self.rule.kernels)))
        for idx, spec in enumerate(self.rule.kernels):
            radius = spec.r * self.rule.R
            if KERNEL_CUTOFF * radius >= min(shape) / 2:
                raise ValueError(
                    f"grid {shape} is too small for kernel {idx} of radius {radius:.1f}; "
                    f"each grid side must exceed {2 * KERNEL_CUTOFF * radius:.0f} cells"
                )
            d = dist / radius
            rings = sum(
                b * np.exp(-((d - a) ** 2) / w)
                for a, b, w in zip(spec.a, spec.b, spec.w, strict=True)
            )
            kernel = rings * 0.5 * (1.0 - np.tanh(5.0 * (d - 1.0)))
            kernel[d >= KERNEL_CUTOFF] = 0.0
            out[..., idx] = kernel / kernel.sum()
        return out

    def affinity(self, state: np.ndarray) -> np.ndarray:
        """Return the affinity map ``U``, shape ``(H, W, C)``."""
        a = self._as_state(state)
        source, mu, sigma, weight, targets = self._pair_arrays
        spectrum = np.fft.rfft2(a, axes=(0, 1))[..., source]
        potential = np.fft.irfft2(
            self._kernel_fft(a.shape[:2]) * spectrum, s=a.shape[:2], axes=(0, 1)
        )
        growth = 2.0 * np.exp(-0.5 * ((potential - mu) / sigma) ** 2) - 1.0
        return (growth * weight) @ targets

    def flow(self, state: np.ndarray) -> np.ndarray:
        """Return the matter velocity field ``F``, shape ``(H, W, 2, C)``."""
        a = self._as_state(state)
        total = a.sum(axis=-1)
        alpha = np.clip((total / self.beta_A) ** self.n, 0.0, 1.0)[:, :, None, None]
        return (1.0 - alpha) * sobel(self.affinity(a)) - alpha * sobel(total[..., None])

    def step(self, state: np.ndarray) -> np.ndarray:
        a = self._as_state(state)
        return reintegrate(a, self.flow(a), self.dt, self.dd, self.s)

    def random_state(
        self, shape: tuple[int, int] = (128, 128), patch: int = 40, seed: int | None = None
    ) -> np.ndarray:
        """Return uniform noise in a centred square patch and zeros elsewhere.

        This is the initialisation used for the random searches of Plantec et al.
        """
        rng = np.random.default_rng(seed)
        state = np.zeros((*shape, self.channels))
        i0, j0 = (shape[0] - patch) // 2, (shape[1] - patch) // 2
        state[i0 : i0 + patch, j0 : j0 + patch] = rng.random((patch, patch, self.channels))
        return state

    @cached_property
    def _pair_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        specs = self.rule.kernels
        source = np.array([k.c0 for k in specs])
        mu = np.array([k.mu for k in specs])
        sigma = np.array([k.sigma for k in specs])
        weight = np.array([k.h for k in specs])
        targets = np.zeros((len(specs), self.channels))
        targets[np.arange(len(specs)), [k.c1 for k in specs]] = 1.0
        return source, mu, sigma, weight, targets

    def _kernel_fft(self, shape: tuple[int, int]) -> np.ndarray:
        key = (int(shape[0]), int(shape[1]))
        if key not in self._kernel_fft_cache:
            self._kernel_fft_cache[key] = np.fft.rfft2(self.kernels(key), axes=(0, 1))
        return self._kernel_fft_cache[key]

    def _as_state(self, state: np.ndarray) -> np.ndarray:
        a = np.asarray(state, dtype=float)
        if a.ndim != 3 or a.shape[2] != self.channels:
            raise ValueError(f"expected a state of shape (H, W, {self.channels}), got {a.shape}")
        return a
