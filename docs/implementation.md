# Implementation notes and research limits

## Requirements mapped to code

| Proposal requirement | Implementation |
|---|---|
| Isaac Lab port and original humanoid | ov_backend.py and usd_asset.py: explicit USD articulation, standalone PhysX, implicit PD |
| Random reference initialization | motions.py: random clip/time, interpolated states, recentered reference history |
| 4 policy frames, 5 discriminator frames | observations.py and environment.py |
| Target direction/speed/distance | tasks.py: TargetTask |
| 19-value juggling observation | observations.py: juggling_features |
| Part-wise adversarial style | environment.py: expert views; networks.py: hinge discriminators |
| Multi-critic PPO and normalized weighted GAE | networks.py, ppo.py, trainer.py |
| Velocity-gated/contact-only catching | tasks.py: Cascade; isaac_backend.py: cups and filtered contact sensors |
| Learned objective aggregation | networks.py: DifferentialAggregator; trainer.py: additional scalar return/critic |
| Same-seed, same-budget 10% check | evaluate_original.py, evaluate.py and comparison.py |
| Catching/aggregation ablations | scripts/experiments.py |

## Conventions and deliberate differences

All internal quaternions are scalar-first wxyz. The current Isaac Lab adapter converts explicitly to/from its Warp xyzw tensors; the older Kit adapter uses wxyz. Original motion files use xyzw and are converted once. Link observations use link-frame positions/velocities, preserve absolute ground height, and remove the current root's horizontal position and heading. Arm discriminators remove the torso pose separately in every frame. Quaternion signs are canonicalized.

The original implementation uses GRU encoders, a 32-output discriminator ensemble, and PopArt value normalization. This implementation currently uses MLPs over the fixed history windows, scalar part discriminators, independent critic networks and unnormalized value targets. It retains the proposed multi-objective PPO algorithm but these architectural changes are potential confounds in a strict reproduction. Matching the 10% criterion must be demonstrated experimentally; this code does not assume it.

Isaac Gym's spherical joint coordinates use exponential maps. The prepared joint state uses intrinsic XYZ Euler coordinates for named MJCF hinge axes; velocities are derivatives of those coordinates. This conversion is distinct from body pose FK. Before explicit USD authoring, multi-axis joints are split into serial hinges with tiny finite-mass dummy links so that the importer cannot collapse names into D6 joints. The 15 observed physical links and all 28 named actions are retained. Original adjacent-body collision exclusions are retained; the dummy mass is an additional small physics difference. The backend verifies names and DOF counts.

The original four microsteps are represented as four explicit PhysX updates at 120 Hz per 30 Hz action. This preserves temporal resolution but is not guaranteed numerically equivalent to two 60 Hz steps with two simulator-internal substeps. Body masses, centers of mass and principal inertias are authored analytically from the original sphere/capsule/box geometry and densities. Contact solver behavior and actuator limits can still differ.

Policy actions follow a tanh-transformed Gaussian with normalized PD targets. PPO stores the raw Gaussian sample; the tanh Jacobian cancels in its probability ratio. The entropy regularizer (disabled by default) is the base Gaussian entropy approximation. Original Gaussian actions are processed differently, another source of reproduction differences.

Original code assigns style rewards as clipped discriminator scores in [-1,1], not AMP's squared score shaping. Walking weights are [0.5, 0.5]. Original juggling's relative style weights [0.1,0.4] normalize within the remaining 0.3 budget, yielding [0.06,0.24,0.6,0.1] for arm/body/juggling/target.

The literature review describes R1 stability, but the actual CompositeMotion code uses a norm-to-one penalty on real/fake interpolations. The default matches that penalty; R1 is an explicitly selected ablation.

Reference initialization fills the entire history from the sampled motion. The original uses variable-length left-aligned windows near reset. This avoids cross-episode history but is not numerically identical. Walking targets sample absolute headings and truncated-normal speeds; juggling targets turn within 60 degrees of the current heading, matching the original task configurations.

Fall detection requires non-foot link height below 15 cm and a measured contact force component above 1 N, after the first control step, matching the original contact-gated termination rule.

## Catch mechanics

Snap mode uses a distance catch and the original deadline attachment, while recording a miss before forced recovery. Forced recovery does not count as a successful catch. Velocity mode requires both palm proximity and relative speed below the configured threshold and has no deadline attachment. Attached balls follow palm pose/velocity; released balls inherit the actual hand velocity and gravity, without a scripted target trajectory.

Contact mode adds a shallow box cup around each original hand. It requires a filtered contact force plus proximity/relative-speed support to count a catch and never attaches, teleports or overwrites ball states after reset. Physical launch must result from hand motion. Two balls start in palms and a third starts above a palm to avoid overlapping initial balls. This is a harder initialization than the snap baseline and should be reported.

Contact mode's cup dimensions, friction, mass changes and release dynamics are experimental settings, not validated successful catching. Sparse catches and policy failures are legitimate measured results, not reasons to replace contact physics with hidden attachment.

## ADD adaptation

Style shortfalls are (1-r)/2 for clipped style r; task shortfalls are 1-r clipped to [0,1]. The aggregator receives the complete shortfall vector; real data are exactly zero vectors. It is trained with the selected hinge/penalty recipe. Its bounded scalar score supplies an additional return and critic, and only that normalized advantage updates the actor. Vector critics remain trained for diagnostics. No PPO gradient updates the reward network.

This is an adaptation inspired by ADD, not the original ADD algorithm applied unchanged. It does not automatically solve scale imbalance or prove a Pareto improvement. Compare against fixed aggregation under matched budgets and report failures.

## Evaluation and reproducibility

Time limits bootstrap the value of the final observation. Falls do not bootstrap. Both boundaries stop GAE recursion. Environment step returns final observations before explicit reset, which prevents reset-state leakage. Policy and discriminator normalizers stay fixed while each associated loss/old-probability calculation needs them.

Resume restores learner weights, optimizers, normalizers, counters and RNG states, but not PhysX internal solver state, so episodes restart. Incremental initialization transfers the actor and compatible observation statistics only; new task inputs are initially zero and critics/discriminators start afresh.

GPU PhysX can be nondeterministic even with seeded PyTorch. Record versions, hardware, data manifest, seeds, budgets and settings. Report means over training seeds and retain episode records. The 10% comparison is an evaluation tool, not evidence that the target has already been met.


## Runtime validation

The maintained standalone backend runs on GPU under WSL2 without Kit or Vulkan.
Its CUDA driver lookup requires /usr/lib/wsl/lib at process startup; command-line
entry points configure that process-local path automatically. Silent CPU fallback
is not accepted: the contact tensor pipeline would fail on a device mismatch.

Direct USD authoring removes a duplicate-articulation-root issue and invalid
dummy-link inertia guesses found in the older MJCF importer. Explicit mass and
inertia regression tests cover this conversion. The four-environment reset check
measured a maximum position discrepancy below 0.9 mm against reference FK.

The original baseline runs in its separate Python 3.8 / PyTorch 1.12 environment.
An isolated source copy applies only version-compatibility fixes, with hashes in
compatibility.json. CUDA 11.8 NVRTC is preloaded for Ada runtime kernel compilation.
Original training can emit a worker EOF warning at normal interpreter shutdown;
successful checkpoints and measured counters are verified by the wrapper.

A 100-update pilot validates matched budgets and evaluation only. Its comparisons
must never be presented as converged reproduction results. Full walking and
juggling schedules are 100,000 and 140,000 updates per seed respectively.
