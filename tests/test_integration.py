from pathlib import Path
import json
import numpy as np
import pytest
import torch
from composite_motion.config import ExperimentConfig, PPOConfig, TaskConfig
from composite_motion.environment import CompositeEnv
from composite_motion.evaluation import evaluate
from composite_motion.trainer import Trainer, seed_everything, transfer_actor, load_checkpoint


@pytest.fixture
def motion_dir(tmp_path):
    # Fully synthetic fixtures for testing only, never expert data for experiments.
    folder = tmp_path/"motions"
    folder.mkdir()
    names = ["pelvis", "torso", "head", "right_upper_arm", "right_lower_arm", "right_hand",
             "left_upper_arm", "left_lower_arm", "left_hand", "right_thigh", "right_shin",
             "right_foot", "left_thigh", "left_shin", "left_foot"]
    state = np.zeros((60, 15, 13), dtype=np.float32)
    state[..., 2] = 1
    state[..., 3] = 1
    state[:, :, 0] = np.arange(60)[:, None]/30
    state[..., 7] = 1
    joint = np.zeros((60, 28, 2), dtype=np.float32)
    metadata = json.dumps({"body_names": names, "joint_names": [f"joint{i}" for i in range(28)]})
    for name in ["walk_0", "juggling_1"]:
        np.savez(folder/f"{name}.npz", body_state=state, joint_state=joint, fps=30., metadata=metadata)
    return folder


@pytest.mark.parametrize("task,mode,aggregation", [
    ("walk", "snap", "fixed"), ("juggle_walk", "snap", "fixed"),
    ("juggle_walk", "velocity", "add"), ("juggle_walk", "contact", "fixed")])
def test_training_checkpoint_resume_evaluation(tmp_path, motion_dir, task, mode, aggregation):
    seed_everything(2)
    torch.set_num_threads(2)
    cfg = ExperimentConfig(TaskConfig(task=task, catch_mode=mode, num_envs=3, device="cpu",
                                      episode_steps=3, motion_dir=str(motion_dir)),
                           PPOConfig(horizon=4, epochs=1, batch_size=5, hidden=(16,), disc_hidden=(16,),
                                     iterations=1, aggregation=aggregation))
    env = CompositeEnv(cfg.env, "fixture")
    assert env.obs_dim == (784 if task == "walk" else 803)
    trainer = Trainer(env, cfg, tmp_path/"run")
    checkpoint = trainer.run()
    saved = load_checkpoint(checkpoint, "cpu")
    assert saved["steps"] == 12
    assert saved["episodes_seen"] == 3
    assert not saved["is_physics"]
    cfg.ppo.iterations = 2
    resumed = Trainer(env, cfg, tmp_path/"run", resume=checkpoint)
    resumed.run()
    assert resumed.steps == 24
    result = evaluate(checkpoint, tmp_path/"eval.json", backend="fixture", device="cpu",
                      episodes=5, num_envs=2)
    assert len(result["episodes"]) == 5
    assert result["metrics"]["length"]["mean"] == 3
    assert not result["is_physics"]
    with pytest.raises(ValueError, match="Fixture"):
        evaluate(checkpoint, tmp_path/"wrong.json", backend="isaac", device="cpu")
    env.close()


def test_reset_does_not_leak_previous_episode(tmp_path, motion_dir):
    cfg = TaskConfig(num_envs=2, device="cpu", episode_steps=1, motion_dir=str(motion_dir))
    env = CompositeEnv(cfg, "fixture")
    terminal, _, term, trunc, _ = env.step(torch.zeros(2, 28))
    assert trunc.all()
    with pytest.raises(RuntimeError, match="reset_done"):
        env.step(torch.zeros(2, 28))
    reset = env.reset_done()
    assert not env.pending.any()
    assert (env.age == 0).all()
    assert not torch.equal(reset, terminal)
