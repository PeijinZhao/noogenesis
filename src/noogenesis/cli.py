"""Command-line interface.

``noogenesis simulate`` renders a run to a GIF, ``noogenesis pci`` measures perturbational
complexity, and ``noogenesis presets`` lists the bundled Flow-Lenia rules.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from noogenesis import __version__
from noogenesis.measures import perturbational_complexity
from noogenesis.perturbations import Flip, Pulse, random_sites
from noogenesis.substrates import FlowLenia, FlowLeniaRule, Lenia, LifeLike, Substrate

SUBSTRATES = ("flow-lenia", "lenia", "life")
DEFAULT_PRESET = "worms"


def build(name: str, size: int, seed: int, preset: str) -> tuple[Substrate, np.ndarray]:
    """Return a substrate and its standard random initial state."""
    shape = (size, size)
    if name == "life":
        return LifeLike(), LifeLike.random_state(shape, density=0.3, seed=seed)
    if name == "lenia":
        lenia = Lenia()
        return lenia, lenia.random_state(shape, seed=seed)
    if name == "flow-lenia":
        flow = FlowLenia(FlowLeniaRule.preset(preset))
        return flow, flow.random_state(shape, seed=seed)
    raise ValueError(f"unknown substrate {name!r}")


def _simulate(args: argparse.Namespace) -> int:
    from noogenesis.viz import save_gif, to_rgb

    model, state = build(args.substrate, args.size, args.seed, args.preset)
    state = model.run(state, args.warmup)
    frames = [state, *model.trajectory(state, args.steps, every=args.every)]
    vmax = max(float(np.max(frame)) for frame in frames) or 1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_gif([to_rgb(frame, vmax=vmax) for frame in frames], args.out, args.fps, args.scale)
    print(f"wrote {len(frames)} frames to {args.out}")
    return 0


def _pci(args: argparse.Namespace) -> int:
    model, state = build(args.substrate, args.size, args.seed, args.preset)
    state = model.run(state, args.warmup)
    sites = random_sites(state, args.trials, seed=args.seed, min_value=args.min_value)
    baseline = model.trajectory(state, args.steps)
    trials = []
    for site in sites:
        if args.substrate == "life":
            stimulus: Flip | Pulse = Flip(site, args.radius)
        else:
            stimulus = Pulse(site, args.radius, args.amplitude)
        result = perturbational_complexity(
            model.step, state, stimulus, args.steps, args.threshold, baseline=baseline
        )
        trials.append(
            {
                "site": list(site),
                "pci": result.pci,
                "lz": result.lz,
                "active_fraction": result.active_fraction,
            }
        )
        print(
            f"site {site!s:>12}  PCI {result.pci:.4f}  active {100 * result.active_fraction:6.2f}%",
            flush=True,
        )
    values = [t["pci"] for t in trials]
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    print(f"PCI = {mean:.4f} +/- {std:.4f} (mean +/- s.d. over {len(values)} sites)")
    if args.json:
        settings = {k: v for k, v in vars(args).items() if k not in {"handler", "json"}}
        report = {
            "version": __version__,
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in settings.items()},
            "pci_mean": mean,
            "pci_std": std,
            "trials": trials,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


def _presets(args: argparse.Namespace) -> int:
    for name in FlowLeniaRule.presets():
        print(name)
    return 0


def parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``noogenesis`` command."""
    root = argparse.ArgumentParser(
        prog="noogenesis",
        description="Simulate artificial-life substrates and measure perturbational complexity.",
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("substrate", choices=SUBSTRATES)
    common.add_argument("--size", type=int, default=128, help="grid side in cells")
    common.add_argument("--seed", type=int, default=0, help="seed of the initial state")
    common.add_argument(
        "--preset", default=DEFAULT_PRESET, help="Flow-Lenia rule (see 'noogenesis presets')"
    )

    sim = commands.add_parser("simulate", parents=[common], help="render a run to a GIF")
    sim.add_argument("--warmup", type=int, default=0, help="updates before recording")
    sim.add_argument("--steps", type=int, default=400, help="updates to record")
    sim.add_argument("--every", type=int, default=4, help="record every n-th update")
    sim.add_argument("--fps", type=int, default=25)
    sim.add_argument("--scale", type=int, default=2, help="pixels per cell")
    sim.add_argument("--out", type=Path, default=Path("run.gif"))
    sim.set_defaults(handler=_simulate)

    pci = commands.add_parser(
        "pci", parents=[common], help="measure perturbational complexity at random sites"
    )
    pci.add_argument("--warmup", type=int, default=300, help="updates before stimulation")
    pci.add_argument("--steps", type=int, default=100, help="updates recorded after stimulation")
    pci.add_argument("--trials", type=int, default=10, help="number of stimulation sites")
    pci.add_argument("--threshold", type=float, default=1e-3, help="response threshold")
    pci.add_argument("--radius", type=float, default=3.0, help="stimulus radius in cells")
    pci.add_argument("--amplitude", type=float, default=0.5, help="pulse amplitude")
    pci.add_argument(
        "--min-value", type=float, default=0.1, help="only stimulate cells above this value"
    )
    pci.add_argument("--json", type=Path, help="also write the results to this JSON file")
    pci.set_defaults(handler=_pci)

    presets = commands.add_parser("presets", help="list the bundled Flow-Lenia rules")
    presets.set_defaults(handler=_presets)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``noogenesis`` command."""
    args = parser().parse_args(argv)
    try:
        return args.handler(args)
    except ValueError as error:
        print(f"noogenesis: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
