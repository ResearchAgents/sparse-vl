from __future__ import annotations

from dataclasses import dataclass
import random


@dataclass
class SimulationConfig:
    num_layers: int = 32
    image_tokens: int = 576
    text_tokens: int = 128
    start_layer: int = 2
    prune_ratio: float = 0.5
    mode: str = "once"  # once | progressive
    seed: int = 42


@dataclass
class LayerStat:
    layer: int
    active_image_tokens: int
    layer_cost: int
    saliency_retention: float


@dataclass
class SimulationResult:
    baseline_cost: int
    pruned_cost: int
    speedup: float
    cost_reduction: float
    quality_retention: float
    layer_stats: list[LayerStat]


def _attention_cost(total_tokens: int) -> int:
    # Attention is roughly quadratic in sequence length.
    return total_tokens * total_tokens


def simulate(config: SimulationConfig) -> SimulationResult:
    if config.num_layers <= 0:
        raise ValueError("num_layers must be > 0")
    if config.image_tokens <= 0:
        raise ValueError("image_tokens must be > 0")
    if config.text_tokens <= 0:
        raise ValueError("text_tokens must be > 0")
    if not 0.0 <= config.prune_ratio < 1.0:
        raise ValueError("prune_ratio must be in [0, 1)")
    if config.mode not in {"once", "progressive"}:
        raise ValueError("mode must be either 'once' or 'progressive'")

    rng = random.Random(config.seed)

    # One saliency score per image token.
    saliency = {idx: 0.5 + rng.random() for idx in range(config.image_tokens)}
    full_saliency = sum(saliency.values())
    active = set(saliency.keys())

    baseline_cost = 0
    pruned_cost = 0
    layer_stats: list[LayerStat] = []

    pruned_once = False

    for layer in range(config.num_layers):
        # Small drift to mimic layer-dependent saliency updates.
        for idx in active:
            saliency[idx] = max(1e-6, saliency[idx] + rng.uniform(-0.05, 0.05))

        if layer >= config.start_layer and config.prune_ratio > 0.0:
            do_prune = (config.mode == "progressive") or (
                config.mode == "once" and not pruned_once
            )
            if do_prune and len(active) > 1:
                prune_count = int(len(active) * config.prune_ratio)
                prune_count = min(prune_count, len(active) - 1)

                if prune_count > 0:
                    sorted_active = sorted(active, key=lambda idx: saliency[idx])
                    to_drop = sorted_active[:prune_count]
                    for idx in to_drop:
                        active.remove(idx)

                if config.mode == "once":
                    pruned_once = True

        baseline_layer_cost = _attention_cost(config.image_tokens + config.text_tokens)
        pruned_layer_cost = _attention_cost(len(active) + config.text_tokens)

        baseline_cost += baseline_layer_cost
        pruned_cost += pruned_layer_cost

        current_saliency = sum(saliency[idx] for idx in active)
        retention = current_saliency / full_saliency if full_saliency else 0.0

        layer_stats.append(
            LayerStat(
                layer=layer,
                active_image_tokens=len(active),
                layer_cost=pruned_layer_cost,
                saliency_retention=retention,
            )
        )

    speedup = baseline_cost / pruned_cost if pruned_cost else 0.0
    cost_reduction = (baseline_cost - pruned_cost) / baseline_cost if baseline_cost else 0.0
    quality_retention = (
        sum(stat.saliency_retention for stat in layer_stats) / len(layer_stats)
        if layer_stats
        else 0.0
    )

    return SimulationResult(
        baseline_cost=baseline_cost,
        pruned_cost=pruned_cost,
        speedup=speedup,
        cost_reduction=cost_reduction,
        quality_retention=quality_retention,
        layer_stats=layer_stats,
    )
