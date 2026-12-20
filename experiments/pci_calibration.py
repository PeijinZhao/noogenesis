"""Calibrate the PCI-style index on dynamics whose responses are understood.

A complexity index is only useful for asking questions about creatures if it behaves
sensibly on simple cases first. Every condition below is stimulated at the same number of
random sites with the same protocol. The binarised responses are compressed at several
thresholds, because in continuous systems the threshold decides what counts as a response.

Conditions:

* Flow-Lenia with the three bundled rules (``worms``, ``amoeba``, ``breather``);
* Lenia with the Orbium rule, started from noise;
* the Game of Life, started from a random soup;
* three null models, all applied to the same Flow-Lenia ``worms`` state and sites:
  ``frozen`` (no dynamics), ``diffusion`` (linear spreading) and ``shift`` (rigid motion).

At the primary threshold the script also reports an ablation: the same counter with cells
left in grid order instead of sorted by activity.

Example::

    python experiments/pci_calibration.py --out results/calibration \\
        --figure docs/assets/pci_calibration.png
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import noogenesis
from noogenesis import (
    Diffusion,
    Flip,
    FlowLenia,
    FlowLeniaRule,
    Frozen,
    Lenia,
    LifeLike,
    Pulse,
    Shift,
    lz_complexity_columns,
    normalized_lz,
    pci_lz,
    random_sites,
    response_matrix,
    simulate,
    sort_by_activity,
)
from noogenesis.substrates import StepFn

Site = tuple[int, int]


@dataclass
class Condition:
    name: str
    step: StepFn
    state: np.ndarray
    stimulus: Callable[[Site], StepFn]
    sites: list[Site]


def make_conditions(args: argparse.Namespace) -> list[Condition]:
    shape = (args.size, args.size)

    def pulse(site: Site) -> StepFn:
        return Pulse(site, args.radius, args.amplitude)

    def flip(site: Site) -> StepFn:
        return Flip(site, args.radius)

    conditions = []
    for preset in ("worms", "amoeba", "breather"):
        model = FlowLenia(FlowLeniaRule.preset(preset))
        state = model.run(model.random_state(shape, seed=args.seed), args.warmup)
        sites = random_sites(state, args.trials, seed=args.seed, min_value=0.1)
        conditions.append(Condition(f"Flow-Lenia {preset}", model.step, state, pulse, sites))
    worms = conditions[0]

    lenia = Lenia()
    state = lenia.run(lenia.random_state(shape, seed=args.seed), args.warmup)
    sites = random_sites(state, args.trials, seed=args.seed, min_value=0.1)
    conditions.append(Condition("Lenia (Orbium rule)", lenia.step, state, pulse, sites))

    life = LifeLike()
    state = life.run(LifeLike.random_state(shape, density=0.3, seed=args.seed), args.warmup)
    sites = random_sites(state, args.trials, seed=args.seed, min_value=0.5)
    conditions.append(Condition("Game of Life", life.step, state, flip, sites))

    for name, control in (("frozen", Frozen()), ("diffusion", Diffusion()), ("shift", Shift())):
        conditions.append(
            Condition(f"Control: {name}", control.step, worms.state, pulse, worms.sites)
        )
    return conditions


def run_condition(condition: Condition, args: argparse.Namespace) -> tuple[dict, np.ndarray]:
    """Return the per-threshold statistics and an example response raster."""
    baseline = simulate(condition.step, condition.state, args.steps)
    values: dict[float, list[float]] = {th: [] for th in args.thresholds}
    active: dict[float, list[float]] = {th: [] for th in args.thresholds}
    spread = []
    unsorted = []
    example = np.zeros((0, args.steps), dtype=bool)
    for k, site in enumerate(condition.sites):
        perturbed = simulate(condition.step, condition.stimulus(site)(condition.state), args.steps)
        for th in args.thresholds:
            response = response_matrix(baseline, perturbed, th)
            sources = response.reshape(args.steps, -1).T
            values[th].append(pci_lz(sources))
            active[th].append(float(response.mean()))
            if th == args.primary:
                spread.append(response.reshape(args.steps, -1).mean(axis=1))
                # Ablation: the same counter with cells left in grid (row-major) order,
                # which shows how much of the index comes from sorting by activity.
                grid_order = sources.astype(np.uint8)
                unsorted.append(
                    normalized_lz(
                        lz_complexity_columns(grid_order),
                        grid_order.size,
                        float(grid_order.mean()),
                    )
                )
                if k == 0:
                    ordered = sort_by_activity(sources)
                    example = ordered[ordered.any(axis=1)]
    print(
        f"  {condition.name}: PCI with cells in grid order (threshold {args.primary:g}) = "
        f"{statistics.fmean(unsorted):.3f}",
        flush=True,
    )
    stats = {
        "sites": [list(s) for s in condition.sites],
        "unsorted_at_primary": {
            "pci_mean": statistics.fmean(unsorted),
            "pci_std": statistics.stdev(unsorted) if len(unsorted) > 1 else 0.0,
            "pci": unsorted,
        },
        "thresholds": {
            str(th): {
                "pci_mean": statistics.fmean(values[th]),
                "pci_std": statistics.stdev(values[th]) if len(values[th]) > 1 else 0.0,
                "pci": values[th],
                "active_fraction_mean": statistics.fmean(active[th]),
            }
            for th in args.thresholds
        },
        "spread_mean": np.mean(spread, axis=0).tolist(),
    }
    return stats, example


def draw(results: dict, examples: dict, args: argparse.Namespace) -> None:
    names = list(results)
    fig = plt.figure(figsize=(13, 9.5))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.25], hspace=0.6, wspace=0.35)
    for idx, name in enumerate(names):
        ax = fig.add_subplot(grid[idx // 4, idx % 4])
        raster = examples[name]
        if raster.size:
            ax.imshow(
                raster,
                aspect="auto",
                interpolation="nearest",
                cmap="Greys",
                origin="lower",
                vmin=0,
                vmax=1,
            )
        stats = results[name]["thresholds"][str(args.primary)]
        ax.set_title(f"{name}\nPCI {stats['pci_mean']:.3f} ± {stats['pci_std']:.3f}", fontsize=9)
        ax.set_xlabel("steps after stimulus", fontsize=8)
        ax.set_ylabel("responding cells", fontsize=8)
        ax.tick_params(labelsize=7)
    ax_th = fig.add_subplot(grid[2, :2])
    ax_sp = fig.add_subplot(grid[2, 2:])
    for name in names:
        means = [results[name]["thresholds"][str(th)]["pci_mean"] for th in args.thresholds]
        stds = [results[name]["thresholds"][str(th)]["pci_std"] for th in args.thresholds]
        style = "--" if name.startswith("Control") else "-"
        ax_th.errorbar(
            args.thresholds, means, yerr=stds, label=name, ls=style, marker="o", ms=3, capsize=2
        )
        ax_sp.plot(np.arange(1, args.steps + 1), results[name]["spread_mean"], ls=style, label=name)
    ax_th.set_xscale("log")
    ax_th.set_xlabel("response threshold")
    ax_th.set_ylabel("PCI (mean ± s.d. over sites)")
    ax_th.set_title("Sensitivity to the binarisation threshold", fontsize=10)
    ax_sp.set_yscale("log")
    ax_sp.set_xlabel("steps after stimulus")
    ax_sp.set_ylabel("fraction of cells responding")
    ax_sp.set_title(f"Spread of the response (threshold {args.primary:g})", fontsize=10)
    ax_sp.legend(fontsize=7, ncol=2)
    fig.suptitle(
        f"PCI-style index on {args.size}x{args.size} grids: {args.trials} sites per condition, "
        f"{args.steps} steps, stimulus radius {args.radius:g}. "
        f"Rasters and panel titles use threshold {args.primary:g}.",
        fontsize=11,
    )
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=110, bbox_inches="tight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--radius", type=float, default=3.0)
    parser.add_argument("--amplitude", type=float, default=0.5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 1e-1])
    parser.add_argument("--primary", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("results/calibration"))
    parser.add_argument("--figure", type=Path, default=None)
    parser.add_argument(
        "--replot", action="store_true", help="redraw the figure from saved results in --out"
    )
    args = parser.parse_args()
    if args.primary not in args.thresholds:
        parser.error("--primary must be one of --thresholds")
    args.out.mkdir(parents=True, exist_ok=True)
    args.figure = args.figure or args.out / "pci_calibration.png"
    report_path = args.out / "pci_calibration.json"
    examples_path = args.out / "example_responses.npz"

    if args.replot:
        results = json.loads(report_path.read_text())["conditions"]
        with np.load(examples_path) as saved:
            examples = {name: saved[f"c{i}"] for i, name in enumerate(results)}
    else:
        started = time.perf_counter()
        results, examples = {}, {}
        for condition in make_conditions(args):
            results[condition.name], examples[condition.name] = run_condition(condition, args)
            row = "  ".join(
                f"{th:g}: {results[condition.name]['thresholds'][str(th)]['pci_mean']:.3f}"
                for th in args.thresholds
            )
            print(f"{condition.name:22s} {row}", flush=True)
        report = {
            "noogenesis": noogenesis.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "seconds": round(time.perf_counter() - started, 1),
            "conditions": results,
        }
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(
            examples_path, **{f"c{i}": raster for i, raster in enumerate(examples.values())}
        )
    draw(results, examples, args)

    header = "| Condition | " + " | ".join(f"θ = {th:g}" for th in args.thresholds) + " |"
    print("\n" + header)
    print("|---|" + "---|" * len(args.thresholds))
    for name, stats in results.items():
        cells = [
            f"{stats['thresholds'][str(th)]['pci_mean']:.3f} ± "
            f"{stats['thresholds'][str(th)]['pci_std']:.3f}"
            for th in args.thresholds
        ]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(f"\nresults in {args.out}, figure at {args.figure}")


if __name__ == "__main__":
    main()
