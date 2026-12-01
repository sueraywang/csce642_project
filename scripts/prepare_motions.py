#!/usr/bin/env python3
"""Convert the pinned official motion data; upstream MIT code is used offline only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation

PIN = "c51d56c795be18463b829079ef941d0aeb58a5e7"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("third_party/CompositeMotion"))
    p.add_argument("--output", type=Path, default=Path("data/motions"))
    args = p.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != PIN:
        raise SystemExit(f"Expected trusted upstream revision {PIN}; found {revision}")
    sys.path.insert(0, str(source))
    from ref_motion import ReferenceMotion, load_mjcf
    skeleton = load_mjcf(str(source/"assets/humanoid.xml"))
    joints = skeleton.dofs
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"upstream": "https://github.com/xupei0610/CompositeMotion", "revision": revision, "clips": []}
    sources = [("walk", path) for path in sorted((source/"assets/motions/locomotion").glob("lafan1_walk*.json"))]
    # Only this pinned upstream pickle is read; user-supplied pickles are not accepted.
    sources += [("juggling", source/"assets/motions_binary/acrobatics/juggling.pkl")]
    for number, (group, path) in enumerate(sources):
        ref = ReferenceMotion(str(path), str(source/"assets/humanoid.xml"), device="cpu")
        s = np.concatenate((ref.motion_link_pos_tensor.numpy(),
                            ref.motion_link_orient_tensor.numpy()[..., [3, 0, 1, 2]],
                            ref.motion_link_vel_tensor.numpy()), -1).astype(np.float32)
        # Original Gym spherical DOFs use exponential maps; Lab's MJCF importer
        # creates named revolute axes. Convert to intrinsic XYZ hinge coordinates.
        local_q = ref.motion_joint_q_tensor.numpy()
        controllable = sorted(set(d[1] for d in joints))
        body_to_local = {body: k for k, body in enumerate(controllable)}
        angles = {}
        for body, k in body_to_local.items():
            angles[body] = np.unwrap(Rotation.from_quat(local_q[:, k]).as_euler("XYZ"), axis=0)
        positions = np.stack([angles[body][:, axis % 3] for _, body, axis in joints], -1)
        fps = 1/float(ref.motion_dt_tensor[0])
        velocity = np.gradient(positions, 1/fps, axis=0)
        joint = np.stack((positions, velocity), -1).astype(np.float32)
        name = f"{group}_{number:02d}.npz"
        metadata = {"body_names": skeleton.nodes, "joint_names": [d[0] for d in joints],
                    "source": str(path.relative_to(source)), "joint_coordinates": "intrinsic_XYZ_hinges"}
        np.savez_compressed(args.output/name, body_state=s, joint_state=joint,
                            fps=np.float32(fps), metadata=json.dumps(metadata))
        manifest["clips"].append({"file": name, "group": group, "frames": len(s), "fps": fps,
                                  "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Prepared {len(sources)} clips in {args.output}")


if __name__ == "__main__":
    main()
