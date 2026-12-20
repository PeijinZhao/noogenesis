"""A PCI-style perturbational complexity index for simulated systems.

The Perturbational Complexity Index (Casali et al., 2013) stimulates the cortex with TMS,
marks which sources respond significantly over time, and compresses that binary
spatiotemporal pattern. In a simulation, even rigid translation can produce a
hard-to-compress pattern in a fixed frame.

The simulated analogue keeps the same pipeline but replaces the measurement steps:

* The stimulus is a :mod:`~noogenesis.perturbations` callable applied to a state.
* The response is the difference between a perturbed run and an unperturbed run from the
  same state. Both runs are deterministic, so the unperturbed run is an exact baseline.
* The statistical binarisation of EEG sources is replaced by a fixed threshold on the
  absolute difference, summed over channels.
* Sources are grid cells. They are sorted by activity and compressed with the same
  column-wise Lempel-Ziv counter and normalisation as PCI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from noogenesis.measures.complexity import lz_complexity_columns, normalized_lz, sort_by_activity
from noogenesis.substrates.base import StepFn, simulate


@dataclass(frozen=True)
class PCIResult:
    """Outcome of one perturbation experiment.

    Attributes:
        pci: normalised Lempel-Ziv complexity of the binarised response.
        lz: raw phrase count of the activity-sorted response matrix.
        active_fraction: fraction of (cell, time) entries that responded.
        response: boolean array of shape ``(steps, H, W)``; ``response[t]`` marks the cells
            whose state differs by more than the threshold after ``t + 1`` updates.
    """

    pci: float
    lz: int
    active_fraction: float
    response: np.ndarray = field(repr=False)

    @property
    def spread(self) -> np.ndarray:
        """Fraction of responding cells at each time step."""
        return self.response.reshape(len(self.response), -1).mean(axis=1)

    @property
    def sources(self) -> np.ndarray:
        """The response as an activity-sorted ``(cells, time)`` matrix, as PCI compresses it."""
        return sort_by_activity(self.response.reshape(len(self.response), -1).T)


def response_matrix(baseline: np.ndarray, perturbed: np.ndarray, threshold: float) -> np.ndarray:
    """Mark where two trajectories of shape ``(T, H, W[, C])`` differ by more than ``threshold``.

    Differences are absolute and summed over channels. Returns a boolean ``(T, H, W)`` array.
    """
    base = np.asarray(baseline, dtype=float)
    pert = np.asarray(perturbed, dtype=float)
    if base.shape != pert.shape:
        raise ValueError(f"trajectory shapes differ: {base.shape} vs {pert.shape}")
    diff = np.abs(pert - base)
    if diff.ndim == 4:
        diff = diff.sum(axis=-1)
    elif diff.ndim != 3:
        raise ValueError(f"expected trajectories of shape (T, H, W[, C]), got {base.shape}")
    return diff > threshold


def perturbational_complexity(
    step: StepFn,
    state: np.ndarray,
    perturb: StepFn,
    steps: int = 100,
    threshold: float = 1e-3,
    baseline: np.ndarray | None = None,
    roi: tuple[slice, slice] | None = None,
) -> PCIResult:
    """Perturb ``state``, follow both trajectories for ``steps`` updates and compress the response.

    Args:
        step: the dynamics, for example ``FlowLenia(...).step``.
        state: the state at the moment of stimulation.
        perturb: maps ``state`` to the stimulated state, for example a
            :class:`~noogenesis.perturbations.Pulse`.
        steps: number of updates to record after the stimulus.
        threshold: minimum absolute difference, summed over channels, for a cell to count
            as responding.
        baseline: the unperturbed trajectory ``simulate(step, state, steps)``. Pass it to
            reuse it across several perturbations of the same state.
        roi: optional ``(row_slice, col_slice)`` that restricts the cells analysed.

    Returns:
        A :class:`PCIResult`.
    """
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if baseline is None:
        baseline = simulate(step, state, steps)
    perturbed = simulate(step, perturb(state), steps)
    response = response_matrix(baseline, perturbed, threshold)
    if roi is not None:
        response = response[:, roi[0], roi[1]]
    sources = sort_by_activity(response.reshape(steps, -1).T).astype(np.uint8)
    lz = lz_complexity_columns(sources)
    return PCIResult(
        pci=normalized_lz(lz, sources.size, float(sources.mean())),
        lz=lz,
        active_fraction=float(response.mean()),
        response=response,
    )
