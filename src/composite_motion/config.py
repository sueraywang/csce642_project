from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


@dataclass
class TaskConfig:
    task: str = "walk"
    catch_mode: str = "snap"
    num_envs: int = 512
    device: str = "cuda:0"
    seed: int = 1
    control_hz: int = 30
    physics_substeps: int = 4
    episode_steps: int = 500
    target_timer_min: int = 90
    target_timer_max: int = 150
    throw_interval: int = 20
    dwell_time: int = 12
    ball_radius: float = 0.05
    catch_radius: float = 0.10
    catch_speed: float = 1.0
    fall_height: float = 0.15
    motion_dir: str = "data/motions"
    humanoid_xml: str = "third_party/CompositeMotion/assets/humanoid.xml"
    cache_dir: str = "data/usd"

    def __post_init__(self):
        if self.task not in {"walk", "juggle_walk"}:
            raise ValueError("task must be walk or juggle_walk")
        if self.catch_mode not in {"snap", "velocity", "contact"}:
            raise ValueError("catch_mode must be snap, velocity or contact")
        if min(self.num_envs, self.episode_steps, self.physics_substeps, self.control_hz) < 1:
            raise ValueError("environment counts and timing must be positive")
        if not 0 < self.dwell_time < 3 * self.throw_interval // 2:
            raise ValueError("dwell_time must be shorter than the cascade cycle")
        if not 0 < self.target_timer_min < self.target_timer_max:
            raise ValueError("invalid target timer range")

    @property
    def dt(self):
        return 1.0 / self.control_hz

    @property
    def objective_names(self):
        return ["body_style", "target"] if self.task == "walk" else ["arm_style", "body_style", "juggling", "target"]

    @property
    def weights(self):
        return [0.5, 0.5] if self.task == "walk" else [0.06, 0.24, 0.6, 0.1]


@dataclass
class PPOConfig:
    horizon: int = 8
    epochs: int = 5
    batch_size: int = 256
    actor_lr: float = 5e-6
    critic_lr: float = 1e-4
    disc_lr: float = 1e-5
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    hidden: tuple[int, ...] = (256, 256)
    disc_hidden: tuple[int, ...] = (256, 128)
    disc_steps: int = 1
    gradient_penalty: float = 10.0
    penalty_mode: str = "interpolate"
    aggregation: str = "fixed"
    terminate_reward: float = -25.0
    iterations: int = 100000
    checkpoint_interval: int = 1000

    def __post_init__(self):
        if self.aggregation not in {"fixed", "add"}:
            raise ValueError("aggregation must be fixed or add")
        if self.penalty_mode not in {"interpolate", "r1"}:
            raise ValueError("penalty_mode must be interpolate or r1")
        if min(self.horizon, self.epochs, self.batch_size, self.disc_steps, self.iterations, self.checkpoint_interval) < 1:
            raise ValueError("training sizes must be positive")


@dataclass
class ExperimentConfig:
    env: TaskConfig = field(default_factory=TaskConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(TaskConfig(**data["env"]), PPOConfig(**data["ppo"]))
