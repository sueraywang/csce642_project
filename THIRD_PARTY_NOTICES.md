# Third-party software and data

Downloaded dependencies and generated motion archives are excluded from Git.
They retain their own licenses and terms; this repository does not relicense them.

| Component | Revision/version | Terms and use |
| --- | --- | --- |
| [CompositeMotion](https://github.com/xupei0610/CompositeMotion) | `c51d56c795be18463b829079ef941d0aeb58a5e7` | MIT; official learner, humanoid model and reference-motion reader |
| [Isaac Lab](https://github.com/isaac-sim/IsaacLab) | v3.0.0, `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4` | BSD-3-Clause; maintained simulation framework |
| [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) | Preview 4 | NVIDIA's applicable license; each collaborator obtains their own installation |
| OvPhysX, ovstage and other installed runtime packages | See `requirements-ovphysx.txt` | Their installed distributions supply their applicable license notices |
| Walking/juggling source clips | Pinned CompositeMotion assets | Respect upstream dataset notices, including LAFAN1 and FreeMoCap attribution |

`scripts/prepare_legacy.py` copies upstream files only into ignored
`third_party/CompositeMotion_legacy`, preserves the upstream LICENSE, and records
the exact original/patched hashes. It applies compatibility edits without
changing the official Git checkout.

The project source contains a reimplementation of the learning/task methods.
Research attribution and known differences are in README.md and
docs/implementation.md. The owners have not selected a license for the new
project code; this preparation does not add a blanket open-source license.
