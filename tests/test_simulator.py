from sparse_vl.simulator import SimulationConfig, simulate


def test_pruning_improves_speedup():
    baseline_cfg = SimulationConfig(prune_ratio=0.0)
    pruned_cfg = SimulationConfig(prune_ratio=0.5)

    baseline = simulate(baseline_cfg)
    pruned = simulate(pruned_cfg)

    assert baseline.speedup == 1.0
    assert pruned.speedup > 1.0
    assert 0.0 < pruned.quality_retention <= 1.0


def test_progressive_pruning_reduces_tokens_more():
    once_cfg = SimulationConfig(prune_ratio=0.3, mode="once")
    progressive_cfg = SimulationConfig(prune_ratio=0.3, mode="progressive")

    once = simulate(once_cfg)
    progressive = simulate(progressive_cfg)

    assert progressive.layer_stats[-1].active_image_tokens < once.layer_stats[-1].active_image_tokens
