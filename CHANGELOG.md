# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Added

- Substrates on a torus: Life-like automata (B/S rules), Lenia (Orbium defaults),
  Flow-Lenia (mass-conserving, multi-channel) and the null models `Frozen`, `Diffusion` and
  `Shift`.
- Three Flow-Lenia presets (`worms`, `amoeba`, `breather`) found by random search, with
  their provenance recorded in the preset files.
- Lempel-Ziv complexity (LZ76) and the column-wise counter and normalisation of the
  Perturbational Complexity Index. Both are tested for exact agreement with reference
  algorithms.
- `perturbational_complexity`: a PCI-style index for any substrate, with `Pulse` and `Flip`
  stimuli.
- `noogenesis` command line: `simulate` (GIF output), `pci` and `presets`.
- Experiments: `search_rules.py` (rule discovery) and `pci_calibration.py` (calibration of
  the index on substrates and null models).
