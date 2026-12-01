"""CPU-only integration check for the configuration sent to the legacy learner."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def test_legacy_launcher_disables_graphics_without_changing_training_budget(tmp_path):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path/"scripts"
    scripts.mkdir()
    shutil.copy(root/"scripts/train_original.py", scripts/"train_original.py")
    (scripts/"runtime.py").write_text("def bootstrap(**kwargs): pass\n")
    source = tmp_path/"third_party/CompositeMotion_legacy"
    (source/"config").mkdir(parents=True)
    (source/"config/locomotion_walk.py").write_text(
        "env_params = {}\ntraining_params = {}\n")
    (source/"compatibility.json").write_text("{}")
    (source/"main.py").write_text('''import argparse, json, pathlib, runpy, sys
p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("--seed", type=int)
p.add_argument("--ckpt", type=pathlib.Path)
args = p.parse_args()
config = runpy.run_path(args.config)
assert config["env_params"]["graphics_device"] == -1
assert sys._xoptions.get("faulthandler") is True
args.ckpt.mkdir(parents=True)
iterations = config["training_params"]["max_epochs"]
(args.ckpt/("ckpt-%d" % iterations)).touch()
(args.ckpt/"captured.json").write_text(json.dumps(config["training_params"]))
''')
    run = tmp_path/"run"
    subprocess.run([sys.executable, str(scripts/"train_original.py"), "--output", str(run),
                    "--seed", "1", "--iterations", "100", "--num-envs", "512"],
                   check=True)
    metadata = json.loads((run/"metadata.json").read_text())
    assert metadata["graphics_device"] == -1
    assert metadata["training_steps"] == 100*8*512
    assert metadata["training_seed"] == 1
    captured = json.loads((run/"captured.json").read_text())
    assert captured["max_epochs"] == 100
    assert captured["num_envs"] == 512
