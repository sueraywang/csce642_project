"""CPU-only checks for analysis of independent local evaluation files."""
import importlib.util
from pathlib import Path
import statistics
import pytest

spec = importlib.util.spec_from_file_location("local_analysis", Path(__file__).resolve().parents[1]/"scripts/analyze.py")
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def evaluation():
    rows = [dict(length=500, target_reward=.8, fell=False),
            dict(length=200, target_reward=.2, fell=True)]
    return dict(is_physics=True, backend="ovphysx", task="walk", training_seed=2,
                evaluation_seed=1001, episode_budget=500, training_steps=409600000,
                episodes=rows, metrics={key: dict(mean=statistics.mean(row[key] for row in rows),
                                                 std=statistics.stdev(row[key] for row in rows))
                                        for key in rows[0]})


def test_analysis_accepts_any_training_seed_and_recomputes_episode_statistics():
    value = evaluation()
    metrics = analysis.validate_evaluation(value)
    assert metrics["target_reward"]["mean"] == pytest.approx(.5)
    assert metrics["length"]["std"] == pytest.approx(statistics.stdev([500,200]))
    value["metrics"]["target_reward"]["mean"] = .9
    with pytest.raises(ValueError, match="Stored episode mean"):
        analysis.validate_evaluation(value)


def test_analysis_rejects_fixture_data_and_invalid_episode_records():
    value = evaluation()
    value["is_physics"] = False
    with pytest.raises(ValueError, match="physics evaluation"):
        analysis.validate_evaluation(value)
    value = evaluation()
    value["episodes"][0]["length"] = 501
    with pytest.raises(ValueError, match="episode length"):
        analysis.validate_evaluation(value)


def test_catch_rate_is_ratio_of_counts_not_mean_episode_ratio():
    value = evaluation()
    value["task"] = "juggle_walk"
    value["training_steps"] = None
    for row,catches,attempts in zip(value["episodes"],[1,0],[1,9]):
        row.update(catches=catches,catch_attempts=attempts)
    value["metrics"]["catch_rate"] = {"mean":.1}
    assert analysis.validate_evaluation(value)["catch_rate"]["mean"] == .1
    value["metrics"]["catch_rate"]["mean"] = .5
    with pytest.raises(ValueError, match="Stored episode mean"):
        analysis.validate_evaluation(value)
