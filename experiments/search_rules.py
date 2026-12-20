"""Random search for Flow-Lenia rules that grow localized, moving creatures.

This follows the random-search protocol of Plantec et al. (section 4.1): sample a rule,
start from a square patch of noise, run, and inspect what self-organises. Every rule is
scored with simple descriptors of the final state:

* coverage: fraction of cells holding more than ``--occupied`` mass;
* creatures: connected groups of occupied cells (8-neighbourhood, wrapping) with at
  least ``--min-size`` cells;
* motion: total absolute change of the state over the last ``--lag`` steps, divided by
  the total mass. Static blobs score near 0, and a creature that moves past its own
  width scores near 2.

A rule is a candidate when its matter stays localized (coverage at most ``--max-coverage``,
between 1 and ``--max-creatures`` creatures) and keeps moving. Candidates are ranked by
motion. The script writes the descriptors of every rule to JSON and draws a contact sheet
of the best candidates for visual inspection.

Example::

    python experiments/search_rules.py --rules 60 --out results/search
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from noogenesis import FlowLenia, FlowLeniaRule
from noogenesis.viz import to_rgb


def label_components(mask: np.ndarray) -> list[int]:
    """Return the sizes of the 8-connected components of ``mask`` on a torus."""
    rows, cols = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    sizes = []
    for i, j in np.argwhere(mask):
        if seen[i, j]:
            continue
        seen[i, j] = True
        stack, size = [(i, j)], 0
        while stack:
            a, b = stack.pop()
            size += 1
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    na, nb = (a + da) % rows, (b + db) % cols
                    if mask[na, nb] and not seen[na, nb]:
                        seen[na, nb] = True
                        stack.append((na, nb))
        sizes.append(size)
    return sizes


def describe(model: FlowLenia, args: argparse.Namespace) -> tuple[dict, np.ndarray]:
    """Run one rule from the standard initial patch and summarise the final state."""
    state = model.random_state((args.size, args.size), patch=args.patch, seed=args.init_seed)
    lagged = state
    for t in range(1, args.steps + 1):
        state = model.step(state)
        if t == args.steps - args.lag:
            lagged = state
    total = state.sum(axis=-1)
    occupied = total > args.occupied
    sizes = [s for s in label_components(occupied) if s >= args.min_size]
    metrics = {
        "coverage": float(occupied.mean()),
        "creatures": len(sizes),
        "largest": max(sizes, default=0),
        "motion": float(np.abs(state - lagged).sum() / state.sum()),
        "peak": float(total.max()),
    }
    return metrics, state


def is_candidate(metrics: dict, args: argparse.Namespace) -> bool:
    return (
        metrics["coverage"] <= args.max_coverage
        and 1 <= metrics["creatures"] <= args.max_creatures
        and metrics["motion"] >= args.min_motion
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rules", type=int, default=60, help="number of rules to sample")
    parser.add_argument("--first-seed", type=int, default=0, help="seed of the first rule")
    parser.add_argument("--kernels", type=int, default=10)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--patch", type=int, default=40)
    parser.add_argument("--init-seed", type=int, default=0, help="seed of the initial noise")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lag", type=int, default=50)
    parser.add_argument("--occupied", type=float, default=0.1)
    parser.add_argument("--min-size", type=int, default=10)
    parser.add_argument("--max-coverage", type=float, default=0.25)
    parser.add_argument("--max-creatures", type=int, default=8)
    parser.add_argument("--min-motion", type=float, default=0.2)
    parser.add_argument("--show", type=int, default=12, help="candidates on the contact sheet")
    parser.add_argument("--out", type=Path, default=Path("results/search"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    records, finals = [], {}
    for seed in range(args.first_seed, args.first_seed + args.rules):
        rule = FlowLeniaRule.sample(seed=seed, n_kernels=args.kernels, channels=args.channels)
        metrics, final = describe(FlowLenia(rule), args)
        metrics["seed"] = seed
        metrics["candidate"] = is_candidate(metrics, args)
        records.append(metrics)
        finals[seed] = final
        flag = "*" if metrics["candidate"] else " "
        print(
            f"{flag} seed {seed:4d}  coverage {metrics['coverage']:.3f}  "
            f"creatures {metrics['creatures']:2d}  motion {metrics['motion']:.3f}",
            flush=True,
        )

    ranked = sorted((r for r in records if r["candidate"]), key=lambda r: -r["motion"])
    (args.out / "search.json").write_text(
        json.dumps(
            {"settings": {k: str(v) for k, v in vars(args).items()}, "rules": records}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(ranked)} candidates out of {len(records)} rules")

    shown = ranked[: args.show]
    if shown:
        cols = min(4, len(shown))
        rows = -(-len(shown) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.2 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, record in zip(axes.flat, shown, strict=False):
            ax.imshow(to_rgb(finals[record["seed"]]))
            ax.set_title(
                f"seed {record['seed']}: {record['creatures']} creatures, "
                f"motion {record['motion']:.2f}",
                fontsize=8,
            )
        fig.tight_layout()
        fig.savefig(args.out / "candidates.png", dpi=110)
        print(f"contact sheet: {args.out / 'candidates.png'}")


if __name__ == "__main__":
    main()
