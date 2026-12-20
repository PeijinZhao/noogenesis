# Methodology

This document states exactly what noogenesis computes, where it follows the source papers,
and where it deviates from them. Equation numbers refer to the cited papers.

## 1. Question and scope

The Perturbational Complexity Index (PCI, Casali et al., 2013) measures the complexity of
the brain's response to stimulation. noogenesis adapts that approach to artificial-life
systems, where we can observe every cell and replay the same initial state.

Version 0.1 builds the measurement pipeline and calibrates it. It does not claim that any
simulated system is conscious, and it does not treat a high index as evidence of
consciousness. The working question is narrower: what does a PCI-style index reward, and
does self-organised matter score differently from systems that are understood to be
simple?

## 2. Substrates

All substrates live on a two-dimensional torus and implement `step(state) -> state`
without modifying their input, so a trajectory can be branched into a perturbed and an
unperturbed copy.

### 2.1 Game of Life

Binary states and the Moore neighbourhood. `LifeLike` accepts any B/S rule. The default is
Conway's `B3/S23`.

### 2.2 Lenia (Chan, 2019)

One update is `A ← clip(A + G(K ∗ A) / T, 0, 1)`. `K` is a ring kernel of radius `R` built
from the exponential core `exp(4 − 1 / (r (1 − r)))`, with one or more rings, and normalised
to sum 1. The growth function is `G(u) = 2 exp(−(u − μ)² / (2σ²)) − 1`. The defaults are the
Orbium parameters: `R = 13, T = 10, μ = 0.15, σ = 0.015`.

### 2.3 Flow-Lenia (Plantec et al., 2023; 2025)

The state `A` has `C` channels of non-negative matter. One update has three stages.

1. **Affinity** (eq. 3): `U_j = Σ_i h_i G_i(K_i ∗ A_{c0(i)})`, summed over the kernels `i`
   whose target channel is `c1(i) = j`.
2. **Flow** (eq. 5): `F_j = (1 − α) ∇U_j − α ∇A_Σ`, with `α = clip((A_Σ / β_A)^n, 0, 1)`
   and `A_Σ` the total mass in a cell. Matter climbs the affinity gradient where it is sparse
   and is pushed down the mass gradient where it is crowded. Gradients use Sobel filters.
3. **Transport** (eq. 6, reintegration tracking; Moroz, 2020): the matter in each cell is
   spread uniformly over a square of side `2s` centred on `x + clip(dt · F(x), −(dd − s),
   dd − s)`. Each cell receives the fraction of that square that covers it. The fractions
   from one source sum to 1, so total mass is conserved to floating-point precision. The
   test suite checks this.

Kernels are `K(D) = sigmoid(10 (1 − D)) Σ_k b_k exp(−(D − a_k)² / w_k)` with
`D = |x| / (r R)`, three rings per kernel, normalised to sum 1.

The hyperparameters default to the values of the reference implementation:
`dt = 0.2, dd = 5, s = 0.65, n = 2, β_A = 1`.

**Differences from the reference implementation** (`erwanplantec/FlowLenia`). The code
here was written from the papers' equations, and no code was copied.

| Aspect | Reference implementation | noogenesis | Reason |
|---|---|---|---|
| Boundary | walls | torus | consistency with the other substrates |
| Crowding weight `α` | per-channel mass divided by `C`, squared | total mass, `β_A`, `n` as in eq. 5 | follows the paper; identical when `C = 1` |
| Kernel support | whole grid | zero for `D ≥ 2` (the soft edge is below 5·10⁻⁵ there) | interactions have a finite range, so a stimulus cannot reach the whole grid through round-off |
| Ring width | `exp(−(D − a)² / w)` | same | the paper prints `2w²`; the code's form produced the published results |
| Radius `R` | sampled in [2, 25], then 15 is added | the radius itself, sampled in [10, 25] | fits kernels into a 128 × 128 world |
| Gradient scale | unnormalised Sobel (8 × slope) | same | keeps the published dynamics |
| Parameter localisation, mutation (eqs. 7 and 8) | yes | not yet | planned for v0.3 (see the README roadmap) |

### 2.4 Bundled rules

The presets `worms`, `amoeba` and `breather` come from a random search over rules sampled
with seeds 0 to 59 (`experiments/search_rules.py`), following the protocol of Plantec et
al. (§4.1). The search starts every rule from the same 40 × 40 noise patch and ranks rules
that stay localised but keep moving. Final selection was visual. Each preset was then
re-run from four other noise seeds and gave the same kind of creature every time. The
preset files record the sampler settings they came from.

### 2.5 Null models

| Control | Dynamics | Expected response to a stimulus |
|---|---|---|
| `Frozen` | identity | the stimulus footprint, unchanged forever |
| `Diffusion` | linear heat equation, rate 0.2 | a disk that grows smoothly and fades |
| `Shift` | rigid translation by one cell per step | the footprint, moving |

In the calibration experiment the controls start from the same Flow-Lenia state and are
stimulated at the same sites as the `worms` rule. The only difference is the dynamics.

## 3. The PCI-style index

| Step | PCI (Casali et al., 2013) | noogenesis |
|---|---|---|
| Stimulus | TMS pulse | `Pulse`: add an amplitude inside a disk (continuous states). `Flip`: invert cells inside a disk (binary states) |
| Response | source-modelled EEG after the pulse | the difference between a perturbed and an unperturbed run from the same state, for steps 1 to T |
| Binarisation | bootstrap test against the pre-stimulus baseline | absolute difference summed over channels, above a threshold θ |
| Sources | cortical sources | grid cells |
| Ordering | sources sorted by total significant activity | the same, with a stable sort |
| Compression | Lempel-Ziv phrase count, parsed one time sample (column) at a time | the same counter |
| Normalisation | `c · log₂L / (L · H(p₁))` | the same |

Here `c` is the phrase count, `L` the number of entries of the binary matrix, and `H(p₁)` the
binary entropy of the fraction of ones. The index is near 1 for an i.i.d. random matrix
and near 0 for a constant or repetitive one.

**Counter fidelity.** `lz_complexity_columns` reproduces the counter of the published
Python port of the original MATLAB code, including its boundary conventions. A copied
phrase that reaches the end of a column is not counted, and one extra phrase is counted at
the end. The tests compare it with a line-by-line transcription of that algorithm on
random and structured matrices. The 1-D `lempel_ziv_complexity` is compared the same way
with the textbook Kaspar & Schuster (1987) algorithm. Both use `bytes.find` instead of the
textbook quadratic scan. On a laptop, one 128 × 128 grid recorded for 100 steps (1.6
million entries) takes 2 to 3 seconds to compress.

**Why a fixed threshold.** The simulations are deterministic, so the unperturbed run is an
exact baseline and every non-zero difference is caused by the stimulus. A threshold is
still needed, because in continuous systems tiny differences can be numerically real but
physically meaningless. The index depends on θ, so the calibration experiment reports a
sweep over four orders of magnitude.

### Moving-frame check

`Shift()` moves every cell down one row per step. At step `t`, rolling the response up
by `t` rows exactly reverses that motion on the torus. The following check uses the same
world, sites and threshold (10⁻³) as the calibration. Both scores use activity sorting.

```python
import numpy as np
from noogenesis import (
    FlowLenia,
    FlowLeniaRule,
    Pulse,
    Shift,
    pci_lz,
    perturbational_complexity,
    random_sites,
    simulate,
)

model = FlowLenia(FlowLeniaRule.preset("worms"))
state = model.run(model.random_state((128, 128), seed=0), steps=300)
step = Shift().step
baseline = simulate(step, state, 100)
fixed, moving = [], []
for site in random_sites(state, n=10, seed=0, min_value=0.1):
    result = perturbational_complexity(step, state, Pulse(site), baseline=baseline)
    fixed.append(result.pci)
    aligned = np.stack(
        [np.roll(frame, -t, axis=0) for t, frame in enumerate(result.response, start=1)]
    )
    assert np.all(aligned == aligned[0])
    moving.append(pci_lz(aligned.reshape(len(aligned), -1).T))

print(f"Fixed frame {np.mean(fixed):.3f}, moving frame {np.mean(moving):.3f}")
# Fixed frame 0.199, moving frame 0.002
```

The aligned response is the same 29-cell disk at every step. Its score matches the frozen
control. This check uses a known translation. Tracking a creature that changes shape or
splits requires a separate method.

## 4. Known limitations

- **One initial state per rule.** The ten stimulation sites share a world. The observed
  ranking, including the high score for the Game of Life, may change with the seed.
- **Ties retain grid order.** A stable sort orders cells by total response count. Cells
  with equal counts retain their input order, which can affect the compressed length.
- **Motion scores as complexity.** Cortical sources do not move, but simulated creatures do.
  After cells are sorted by activity, a footprint that only translates fills new positions
  in the matrix at every step. In the calibration, the rigid-shift control scores 0.199 with
  sorting and 0.073 with cells left in grid order. Mobile creatures need a co-moving frame
  before their index can be interpreted.
- **Threshold dependence.** In continuous substrates, the set of responding cells, and with
  it the index, changes with θ.
- **Grid-size dependence.** The normalisation counts every cell, so adding empty space
  lowers the index slowly. Compare conditions on equal grids, or restrict the analysis with
  `roi`.
- **No noise model.** One deterministic trial per site replaces the averaged EEG trials of
  PCI.
- **No transfer of clinical cut-offs.** The empirical threshold PCI* ≈ 0.31 (Casarotto et al.,
  2016) was calibrated on human TMS-EEG data and has no meaning here.

## 5. References

- Albantakis, L., et al. (2023). Integrated information theory (IIT) 4.0: Formulating the
  properties of phenomenal existence in physical terms. *PLoS Computational Biology*,
  19(10), e1011465. https://doi.org/10.1371/journal.pcbi.1011465
- Casali, A. G., et al. (2013). A theoretically based index of consciousness independent of
  sensory processing and behavior. *Science Translational Medicine*, 5(198), 198ra105.
  https://doi.org/10.1126/scitranslmed.3006294
- Casarotto, S., et al. (2016). Stratification of unresponsive patients by an independently
  validated index of brain complexity. *Annals of Neurology*, 80(5), 718–729.
  https://doi.org/10.1002/ana.24779
- Chan, B. W.-C. (2019). Lenia: Biology of artificial life. *Complex Systems*, 28(3),
  251–286. https://doi.org/10.25088/ComplexSystems.28.3.251
- Hoel, E. P., Albantakis, L., & Tononi, G. (2013). Quantifying causal emergence shows that
  macro can beat micro. *PNAS*, 110(49), 19790–19795. https://doi.org/10.1073/pnas.1314922110
- Kaspar, F., & Schuster, H. G. (1987). Easily calculable measure for the complexity of
  spatiotemporal patterns. *Physical Review A*, 36(2), 842–848.
  https://doi.org/10.1103/PhysRevA.36.842
- Lempel, A., & Ziv, J. (1976). On the complexity of finite sequences. *IEEE Transactions on
  Information Theory*, 22(1), 75–81. https://doi.org/10.1109/TIT.1976.1055501
- Moroz, M. (2020). Reintegration tracking. https://michaelmoroz.github.io/Reintegration-Tracking/
- Plantec, E., Hamon, G., Etcheverry, M., Oudeyer, P.-Y., Moulin-Frier, C., & Chan, B. W.-C.
  (2023). Flow-Lenia: Towards open-ended evolution in cellular automata through mass
  conservation and parameter localization. *ALIFE 2023*, 131.
  https://doi.org/10.1162/isal_a_00651
- Plantec, E., et al. (2025). Flow-Lenia: Emergent evolutionary dynamics in mass
  conservative continuous cellular automata. *Artificial Life*, 31(2), 228–248.
  https://doi.org/10.1162/artl_a_00471
