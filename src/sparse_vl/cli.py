from __future__ import annotations

import argparse
from pathlib import Path

from .simulator import SimulationConfig, simulate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simulate VLM token budget strategies")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="Run token pruning simulation")
    sim.add_argument("--num-layers", type=int, default=32)
    sim.add_argument("--image-tokens", type=int, default=576)
    sim.add_argument("--text-tokens", type=int, default=128)
    sim.add_argument("--start-layer", type=int, default=2)
    sim.add_argument("--prune-ratio", type=float, default=0.5)
    sim.add_argument("--mode", choices=["once", "progressive"], default="once")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--save-csv", default="")

    return parser


def maybe_save_csv(path: str, result) -> None:
    if not path:
        return

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = ["layer,active_image_tokens,layer_cost,saliency_retention"]
    for stat in result.layer_stats:
        lines.append(
            f"{stat.layer},{stat.active_image_tokens},{stat.layer_cost},{stat.saliency_retention:.6f}"
        )
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved_csv={p}")


def run_simulation(args: argparse.Namespace) -> None:
    cfg = SimulationConfig(
        num_layers=args.num_layers,
        image_tokens=args.image_tokens,
        text_tokens=args.text_tokens,
        start_layer=args.start_layer,
        prune_ratio=args.prune_ratio,
        mode=args.mode,
        seed=args.seed,
    )
    result = simulate(cfg)

    print(f"baseline_cost={result.baseline_cost}")
    print(f"pruned_cost={result.pruned_cost}")
    print(f"speedup={result.speedup:.4f}x")
    print(f"cost_reduction={result.cost_reduction * 100:.4f}%")
    print(f"quality_retention={result.quality_retention:.4f}")

    maybe_save_csv(args.save_csv, result)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "simulate":
        run_simulation(args)
        return

    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
