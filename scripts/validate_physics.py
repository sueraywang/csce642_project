#!/usr/bin/env python3
"""Check the real GPU articulation against motion FK before long training."""
import json
from pathlib import Path
from runtime import bootstrap
bootstrap("ovphysx")
import torch
from composite_motion.config import TaskConfig
from composite_motion.motions import MotionLibrary
from composite_motion.ov_backend import OvBackend


def main():
    torch.manual_seed(123)
    cfg = TaskConfig(num_envs=4)
    library = MotionLibrary(list(Path(cfg.motion_dir).glob("walk_*.npz")), cfg.device)
    backend = OvBackend(cfg, library)
    try:
        window, joints = library.sample_reset(cfg.num_envs)
        ids = torch.arange(cfg.num_envs, device=cfg.device)
        backend.reset(ids, window[:, -1], joints)
        actual, _ = backend.read()
        position_error = (actual[..., :3]-window[:, -1, :, :3]).norm(dim=-1)
        orientation_error = 1-(actual[..., 3:7]*window[:, -1, :, 3:7]).sum(-1).abs()
        report = {"backend": "ovphysx", "device": str(actual.device),
            "num_envs": cfg.num_envs, "joints": len(backend.joint_names),
            "bodies_observed": len(backend.body_names),
            "max_reset_position_error_m": position_error.max().item(),
            "max_reset_quaternion_error": orientation_error.max().item(),
            "per_body_position_error_m": dict(zip(library.body_names, position_error.mean(0).tolist()))}
        print(json.dumps(report, indent=2), flush=True)
        output = Path("outputs/validation/articulation_fk.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2)+"\n")
        if report["max_reset_position_error_m"] > .03:
            raise AssertionError("USD articulation and reference FK disagree")
        if report["max_reset_quaternion_error"] > .01:
            raise AssertionError("USD articulation orientation and reference FK disagree")
        if actual.device.type != "cuda":
            raise AssertionError("GPU physics validation ran on CPU")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
