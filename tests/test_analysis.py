import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("analyze_grace", Path(__file__).resolve().parents[1]/"scripts/analyze_grace.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def test_evaluation_audit_recomputes_metrics_and_rejects_wrong_budget():
    value = dict(is_physics=True, task="walk", training_seed=1, evaluation_seed=1001,
                 episode_budget=500, catch_mode="snap", aggregation="fixed",
                 training_steps=409600000, is_full_budget=True,
                 episodes=[{"length": 500, "fell": False, "target_reward": .5} for _ in range(100)],
                 metrics={"length": {"mean": 500, "std": 0},
                          "fell": {"mean": 0, "std": 0},
                          "target_reward": {"mean": .5, "std": 0}})
    assert analysis.validate_evaluation(value)
    value["metrics"]["target_reward"]["mean"] = .6
    with pytest.raises(ValueError, match="Stored episode mean"):
        analysis.validate_evaluation(value)
    value["metrics"]["target_reward"]["mean"] = .5
    value["training_steps"] -= 4096
    with pytest.raises(ValueError, match="full-budget"):
        analysis.validate_evaluation(value)


def test_training_history_uses_episode_weighting_and_keeps_ppo_rewards_separate(tmp_path):
    path = tmp_path/"metrics.jsonl"
    rows = [
        {"iteration": 1, "steps": 4096, "episodes_seen": 1,
         "episode/target_reward": 1., "episode/length": 500., "reward/target": -2.},
        {"iteration": 2, "steps": 8192, "episodes_seen": 4,
         "episode/target_reward": 0., "episode/length": 100., "reward/target": 0.}]
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    curves, diagnostic = analysis.port_history(path, "walk")
    values = {row["metric"]: row for row in curves}
    assert values["target_reward"]["mean"] == .25
    assert values["target_reward"]["weight"] == 4
    assert values["completed_episode_length"]["mean"] == 200
    assert values["ppo_target"]["mean"] == -1
    assert diagnostic["last_iteration"] == 2
