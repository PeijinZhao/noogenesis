# noogenesis

**Can motion alone produce a high complexity score?**

[![CI](https://github.com/PeijinZhao/noogenesis/actions/workflows/ci.yml/badge.svg)](https://github.com/PeijinZhao/noogenesis/actions/workflows/ci.yml)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

noogenesis is a Python testbed for perturbational complexity in artificial life. It runs
two copies of a cellular automaton, perturbs one, then measures how hard it is to compress
the difference between them.

In the [first experiment](#first-result-calibrating-the-index), a disk moving one cell
per step scored **0.199**, almost the same as Lenia (**0.200**) at a response threshold of
10⁻³. When we followed the disk in a moving frame, its score fell to **0.002**, the same
as a stationary disk.

<p align="center">
  <img src="docs/assets/worms.gif" width="300" alt="Flow-Lenia creatures self-organising from a patch of noise">
  <br>
  <sub>The bundled <code>worms</code> rule: 600 steps of Flow-Lenia, starting from a 40 × 40 patch of noise.</sub>
</p>

The experiment adapts the **Perturbational Complexity Index** (PCI, Casali et al., 2013)
to the Game of Life, Lenia and Flow-Lenia. It replaces brain stimulation and EEG with a
local stimulus and a comparison against an unperturbed simulation. The controls let us
ask how much of the score comes from motion, the response threshold and cell ordering.

> **Scope.** A high score here provides no evidence of consciousness. The
> [methodology](docs/methodology.md) describes the differences from human PCI.

## What v0.1 contains

| Module | Contents |
|---|---|
| `substrates` | Game of Life (any B/S rule), Lenia, Flow-Lenia (multi-channel, mass-conserving), and the null models `Frozen`, `Diffusion` and `Shift` |
| `perturbations` | `Pulse` and `Flip` stimuli, and random site selection inside matter |
| `measures` | Lempel-Ziv complexity, the PCI phrase counter and normalisation, `perturbational_complexity` |
| `viz`, CLI | GIF rendering, response rasters, and the `noogenesis simulate`, `pci` and `presets` commands |
| `experiments/` | rule discovery by random search, and the calibration study below |

The test suite checks that the Lempel-Ziv counters agree exactly with transcriptions of
the reference algorithms, and that Flow-Lenia conserves mass to floating-point precision.

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/PeijinZhao/noogenesis.git
cd noogenesis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

From the command line:

```bash
# Watch creatures self-organise; writes run.gif
noogenesis simulate flow-lenia --preset worms

# Stimulate 10 random sites inside matter and report the index
noogenesis pci flow-lenia --preset worms --trials 10 --json results/worms.json

# The same measurement on a Game-of-Life soup
noogenesis pci life

# List the bundled Flow-Lenia rules
noogenesis presets
```

From Python:

```python
from noogenesis import FlowLenia, FlowLeniaRule, Pulse, perturbational_complexity, random_sites

model = FlowLenia(FlowLeniaRule.preset("worms"))
state = model.run(model.random_state((128, 128), seed=0), steps=300)  # let creatures form

site = random_sites(state, n=1, seed=0, min_value=0.1)[0]  # a cell inside matter
result = perturbational_complexity(model.step, state, Pulse(site, radius=3), steps=100)

print(f"PCI = {result.pci:.3f}")
print(f"{100 * result.active_fraction:.1f}% of (cell, step) pairs responded")
```

## How the index is computed

1. **Stimulate.** Copy the state and add a pulse inside a small disk.
2. **Record.** Run the stimulated copy and the original side by side for `T` steps. A cell
   responds at a step when the two runs differ there by more than a threshold θ.
3. **Order.** Arrange the response as a binary (cells × time) matrix and sort the cells by
   how often they respond.
4. **Compress.** Count Lempel-Ziv phrases one time step at a time, then divide by the count
   expected for a random matrix of the same density.

A response that stays local or repeats itself compresses well and scores low. A response
that spreads and keeps changing scores high. [docs/methodology.md](docs/methodology.md)
gives the equations and lists every deviation from the original papers.

## First result: calibrating the index

Before the index can say anything about creatures, it has to behave sensibly on systems
whose responses are understood. Each condition below was run for 300 steps of warm-up on a
128 × 128 grid, then stimulated at 10 random sites inside matter. The stimulus is a pulse of
amplitude 0.5 and radius 3 (a flip of radius 3 for the Game of Life). Each response was
recorded for 100 steps. The three null models start from the same Flow-Lenia `worms` state
and are stimulated at the same sites as `worms`, so only the dynamics differ.

The table reports the PCI-style score at four binarisation thresholds θ. Each entry is the
mean ± sample standard deviation across 10 sites in **one world per condition** (seed 0).
The spread measures variation across sites. It does not estimate variation across seeds.

| Condition | θ = 10⁻⁴ | θ = 10⁻³ | θ = 10⁻² | θ = 10⁻¹ |
|---|---|---|---|---|
| Flow-Lenia `worms` | 0.074 ± 0.031 | 0.118 ± 0.022 | 0.158 ± 0.022 | 0.150 ± 0.039 |
| Flow-Lenia `amoeba` | 0.071 ± 0.013 | 0.119 ± 0.029 | 0.209 ± 0.027 | 0.326 ± 0.026 |
| Flow-Lenia `breather` | 0.048 ± 0.002 | 0.063 ± 0.003 | 0.116 ± 0.009 | 0.296 ± 0.031 |
| Lenia, Orbium rule, from noise | 0.198 ± 0.010 | 0.200 ± 0.011 | 0.184 ± 0.018 | 0.147 ± 0.025 |
| Game of Life, random soup | 0.398 ± 0.220 | 0.398 ± 0.220 | 0.398 ± 0.220 | 0.398 ± 0.220 |
| Control: frozen | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 |
| Control: diffusion | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.015 ± 0.001 |
| Control: shift | 0.199 ± 0.013 | 0.199 ± 0.013 | 0.199 ± 0.013 | 0.199 ± 0.013 |

![Response rasters, threshold sweep and response spread for every condition](docs/assets/pci_calibration.png)

What this shows:

- **The trivial controls pass.** A response that never changes (frozen, 0.002) or spreads
  smoothly (diffusion, 0.004) scores almost zero. At each threshold, the lowest-scoring
  nonlinear system is still 9.5 to 28 times above the higher of the two.
- **The Game of Life scores highest.** The random soup has the highest mean at every
  threshold (0.398) and the widest spread across sites (0.220). A high score alone cannot
  distinguish a spreading cascade from an organised creature.
- **Motion alone scores like a creature.** Rigid translation never generates anything new,
  yet the shift control reaches 0.20. That is as high as Lenia, and higher than every
  Flow-Lenia rule at θ ≤ 10⁻³. Leaving the cells in grid order reduces the shift score to
  0.073. Undoing the known displacement before sorting reduces it to 0.002. The
  [moving-frame check](docs/methodology.md#moving-frame-check) reproduces this last
  comparison on the same 10 sites.
- **For creatures, the threshold changes the ranking.** At θ = 10⁻¹, `amoeba` and
  `breather` rank second and third, behind only the Game of Life. At θ ≤ 10⁻³, both fall
  below Lenia and the shift control. Comparisons between continuous systems therefore need
  a stated threshold, or a binarisation step that does not depend on one.

The reference run used Python 3.13.7 and NumPy 2.5.5. To reproduce the table and figure
(about 19 minutes on the original machine), run

```bash
python experiments/pci_calibration.py --figure docs/assets/pci_calibration.png
```

## Roadmap

- **v0.2: measurements that can be trusted for creatures.** Measure the response in a
  frame that moves with the creature, and binarise statistically against stimulus-free
  variability, as PCI does with EEG.
- **v0.3: evolution.** Flow-Lenia parameter localisation and mutation (Plantec et al.,
  2025), so that rules compete and evolve in one world, and the index can be followed along
  lineages.
- **v0.4: causal structure.** Effective information and causal emergence (Hoel et al.,
  2013) on coarse-grained creature dynamics.
- **Later.** Integrated information (IIT 4.0; Albantakis et al., 2023) on small extracted
  subsystems, the state-transition variant of PCI, and a GPU back-end.

## Repository layout

```text
src/noogenesis/
  substrates/      Game of Life, Lenia, Flow-Lenia, null models
  measures/        Lempel-Ziv complexity and the PCI-style index
  presets/         bundled Flow-Lenia rules (JSON, with provenance)
  perturbations.py stimuli and site selection
  viz.py           images, GIFs and response rasters
  cli.py           the noogenesis command
experiments/       search_rules.py, pci_calibration.py
docs/              methodology.md and figures
tests/             pytest suite
```

## Development

```bash
pytest
ruff check .
ruff format --check .
```

## Citing

If you use noogenesis, cite it with the metadata in [CITATION.cff](CITATION.cff). Please
also cite the work it builds on: Casali et al. (2013) for PCI, Chan (2019) for Lenia, and
Plantec et al. (2023; 2025) for Flow-Lenia.

## References

- Albantakis, L., et al. (2023). Integrated information theory (IIT) 4.0. *PLoS Computational Biology*, 19(10), e1011465. https://doi.org/10.1371/journal.pcbi.1011465
- Casali, A. G., et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. *Science Translational Medicine*, 5(198), 198ra105. https://doi.org/10.1126/scitranslmed.3006294
- Chan, B. W.-C. (2019). Lenia: Biology of artificial life. *Complex Systems*, 28(3), 251–286. https://doi.org/10.25088/ComplexSystems.28.3.251
- Hoel, E. P., Albantakis, L., & Tononi, G. (2013). Quantifying causal emergence shows that macro can beat micro. *PNAS*, 110(49), 19790–19795. https://doi.org/10.1073/pnas.1314922110
- Plantec, E., et al. (2023). Flow-Lenia: Towards open-ended evolution in cellular automata through mass conservation and parameter localization. *ALIFE 2023*. https://doi.org/10.1162/isal_a_00651
- Plantec, E., et al. (2025). Flow-Lenia: Emergent evolutionary dynamics in mass conservative continuous cellular automata. *Artificial Life*, 31(2), 228–248. https://doi.org/10.1162/artl_a_00471

The full list is in [docs/methodology.md](docs/methodology.md#5-references).

## License

MIT. See [LICENSE](LICENSE).
