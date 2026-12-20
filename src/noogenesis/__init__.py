"""noogenesis: measuring consciousness-related signatures in artificial life.

The package has three layers:

* :mod:`noogenesis.substrates`: the dynamical systems (Game of Life, Lenia, Flow-Lenia and
  null-model controls).
* :mod:`noogenesis.perturbations`: localized "stimuli" applied to a state.
* :mod:`noogenesis.measures`: Lempel-Ziv complexity and a PCI-style perturbational
  complexity index.

Plotting helpers live in :mod:`noogenesis.viz`, which is not imported here so that the core
stays importable without a display.
"""

from noogenesis.measures import (
    PCIResult,
    lempel_ziv_complexity,
    lz_complexity_columns,
    normalized_lz,
    pci_lz,
    perturbational_complexity,
    response_matrix,
    sort_by_activity,
)
from noogenesis.perturbations import Flip, Pulse, disk_mask, random_sites
from noogenesis.substrates import (
    Diffusion,
    FlowLenia,
    FlowLeniaRule,
    Frozen,
    KernelSpec,
    Lenia,
    LifeLike,
    Shift,
    Substrate,
    simulate,
)

__version__ = "0.1.0"

__all__ = [
    "Diffusion",
    "Flip",
    "FlowLenia",
    "FlowLeniaRule",
    "Frozen",
    "KernelSpec",
    "Lenia",
    "LifeLike",
    "PCIResult",
    "Pulse",
    "Shift",
    "Substrate",
    "__version__",
    "disk_mask",
    "lempel_ziv_complexity",
    "lz_complexity_columns",
    "normalized_lz",
    "pci_lz",
    "perturbational_complexity",
    "random_sites",
    "response_matrix",
    "simulate",
    "sort_by_activity",
]
