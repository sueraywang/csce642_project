"""Guard the experiment-to-GPU mapping and matched transition budgets."""
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("cluster_array", Path(__file__).resolve().parents[1]/"cluster/run_array.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_array_has_six_independent_matched_runs(tmp_path):
    jobs = [module.plan(i, "walk", "full", tmp_path) for i in range(6)]
    assert {(j["method"], j["seed"]) for j in jobs} == {
        (method, seed) for method in ("original", "port") for seed in (1, 2, 3)}
    assert len({j["run"] for j in jobs}) == 6
    assert {j["training_steps"] for j in jobs} == {409600000}
    assert all(j["evaluate"][-3:] == ["32", "--output", str(Path(j["run"])/"evaluation.json")] for j in jobs)


def test_smoke_is_separate_and_juggling_budget_is_preserved(tmp_path):
    smoke = module.plan(1, "walk", "smoke", tmp_path)
    full = module.plan(1, "walk", "full", tmp_path)
    juggle = module.plan(1, "juggle_walk", "full", tmp_path)
    assert smoke["iterations"] == 100
    assert smoke["run"] != full["run"]
    assert juggle["iterations"] == 140000
    assert juggle["training_steps"] == 573440000
    assert "--resume" not in full["train"]
    Path(full["checkpoint"]).parent.mkdir(parents=True)
    Path(full["checkpoint"]).touch()
    assert "--resume" in module.plan(1, "walk", "full", tmp_path)["train"]
    with pytest.raises(ValueError):
        module.plan(6, "walk", "full", tmp_path)
