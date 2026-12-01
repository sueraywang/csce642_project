import json
import pytest
from composite_motion.comparison import compare


def write_rows(tmp_path, prefix, physics=True, step=4096):
    paths = []
    for seed in [1, 2, 3]:
        value = {"is_physics": physics, "training_seed": seed, "training_steps": step,
                 "evaluation_seed": 1001, "episode_budget": 500, "task": "walk", "catch_mode": "snap",
                 "episodes": [{}, {}], "metrics": {"target_reward": {"mean": .8}, "length": {"mean": 450.}}}
        path = tmp_path/f"{prefix}-{seed}.json"
        path.write_text(json.dumps(value))
        paths.append(path)
    return paths


def test_rejects_fixture_unknown_budget_and_unmatched_seeds(tmp_path):
    a = write_rows(tmp_path, "a")
    with pytest.raises(ValueError, match="Fixture"):
        compare(a, write_rows(tmp_path, "b", physics=False))
    with pytest.raises(ValueError, match="training_steps"):
        compare(a, write_rows(tmp_path, "c", step=None))
    with pytest.raises(ValueError, match="training seeds"):
        compare(a, write_rows(tmp_path, "d")[:2])


def test_matched_comparison_10_percent_threshold(tmp_path):
    a, b = write_rows(tmp_path, "a"), write_rows(tmp_path, "b")
    assert compare(a, b)["passes_point_estimate"]
    for p in b:
        v = json.loads(p.read_text())
        v["metrics"]["target_reward"]["mean"] = .6
        p.write_text(json.dumps(v))
    result = compare(a, b)
    assert not result["passes_point_estimate"]
    assert result["metrics"]["target_reward"]["relative_difference"] == pytest.approx(.25)
