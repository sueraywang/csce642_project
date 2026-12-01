"""Isaac Lab 2.3 / Isaac Sim 5.1 PhysX backend.

Import this module only after AppLauncher has created SimulationApp.
"""
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import torch
import isaaclab.sim as sim
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg


from .assets import make_model


class IsaacBackend:
    is_physics = True

    def __init__(self, cfg, library, render=False):
        self.cfg, self.render = cfg, render
        self.physics_dt = cfg.dt/cfg.physics_substeps
        self.sim = sim.SimulationContext(sim.SimulationCfg(
            dt=self.physics_dt, device=cfg.device,
            render_interval=cfg.physics_substeps,
            physx=sim.PhysxCfg(solver_type=1, min_position_iteration_count=4,
                              max_position_iteration_count=8, min_velocity_iteration_count=1)))
        self.sim.set_camera_view([5., 5., 3.], [0., 0., 1.])
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("isaacsim.asset.importer.mjcf")
        model = make_model(cfg)
        converted = MjcfConverter(MjcfConverterCfg(
            asset_path=str(model), usd_dir=str(model.parent), usd_file_name=f"humanoid_{cfg.catch_mode}.usd",
            fix_base=False, self_collision=True, import_inertia_tensor=False,
            force_usd_conversion=True, make_instanceable=False))
        self.scene = InteractiveScene(InteractiveSceneCfg(
            num_envs=cfg.num_envs, env_spacing=8., replicate_physics=True))
        joint_elements = [j for j in ET.parse(model).getroot().iter("joint") if j.get("type") != "free" and j.get("name")]
        stiffness = {re.escape(j.get("name")): float(j.get("stiffness", 200)) for j in joint_elements}
        damping = {re.escape(j.get("name")): float(j.get("damping", 20)) for j in joint_elements}
        armature = {re.escape(j.get("name")): float(j.get("armature", .01)) for j in joint_elements}
        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_.*/Robot",
            spawn=sim.UsdFileCfg(usd_path=converted.usd_path, activate_contact_sensors=True,
                rigid_props=sim.RigidBodyPropertiesCfg(max_depenetration_velocity=5.),
                articulation_props=sim.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=True, solver_position_iteration_count=8,
                    solver_velocity_iteration_count=1)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., 1.), joint_pos={".*": 0.}),
            actuators={"body": ImplicitActuatorCfg(joint_names_expr=[".*"],
                stiffness=stiffness, damping=damping, armature=armature,
                effort_limit_sim=500., velocity_limit_sim=100.)}))
        self.scene.articulations["robot"] = self.robot
        from pxr import UsdPhysics
        from isaacsim.core.utils.stage import get_current_stage
        stage = get_current_stage()
        body_paths = {prim.GetName(): str(prim.GetPath()).replace("/env_0/", "/env_.*/")
                      for prim in stage.Traverse()
                      if str(prim.GetPath()).startswith("/World/envs/env_0/Robot/")
                      and prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        missing = set(library.body_names)-set(body_paths)
        if missing:
            raise RuntimeError(f"Converted asset is missing rigid links: {missing}")
        self.body_sensors = []
        for k, name in enumerate(library.body_names):
            sensor = ContactSensor(ContactSensorCfg(prim_path=body_paths[name], update_period=0.))
            self.scene.sensors[f"body_contact{k}"] = sensor
            self.body_sensors.append(sensor)
        self.ball_objects = []
        self.ball_sensors = []
        if cfg.task == "juggle_walk":
            for k in range(3):
                ball = RigidObject(RigidObjectCfg(
                    prim_path=f"/World/envs/env_.*/Ball{k}",
                    spawn=sim.SphereCfg(radius=cfg.ball_radius,
                        rigid_props=sim.RigidBodyPropertiesCfg(),
                        mass_props=sim.MassPropertiesCfg(mass=.057),
                        collision_props=sim.CollisionPropertiesCfg(),
                        physics_material=sim.RigidBodyMaterialCfg(
                            static_friction=1.5 if cfg.catch_mode == "contact" else 0.,
                            dynamic_friction=1. if cfg.catch_mode == "contact" else 0.,
                            restitution=0.), activate_contact_sensors=True,
                        visual_material=sim.PreviewSurfaceCfg(diffuse_color=((1., .2, .1), (.1, .8, .2), (.2, .3, 1.))[k])),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0., 0., 2.+k*.2))))
                self.ball_objects.append(ball)
                self.scene.rigid_objects[f"ball{k}"] = ball
            if cfg.catch_mode == "contact":
                # Resolve the converted hierarchy instead of assuming MJCF prim paths.
                from pxr import UsdPhysics
                from isaacsim.core.utils.stage import get_current_stage
                stage = get_current_stage()
                paths = {}
                for prim in stage.Traverse():
                    if str(prim.GetPath()).startswith("/World/envs/env_0/Robot/") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        if prim.GetName() in {"left_hand", "right_hand"}:
                            paths[prim.GetName()] = str(prim.GetPath()).replace("/env_0/", "/env_.*/")
                if len(paths) != 2:
                    raise RuntimeError(f"Could not find converted palm rigid bodies: {paths}")
                for k in range(3):
                    sensor = ContactSensor(ContactSensorCfg(
                        prim_path=f"/World/envs/env_.*/Ball{k}", update_period=0.,
                        filter_prim_paths_expr=[paths["left_hand"], paths["right_hand"]]))
                    self.scene.sensors[f"ball_contact{k}"] = sensor
                    self.ball_sensors.append(sensor)
        ground = sim.GroundPlaneCfg(physics_material=sim.RigidBodyMaterialCfg(
            static_friction=1., dynamic_friction=1., restitution=0.))
        ground.func("/World/Ground", ground)
        sim.DomeLightCfg(intensity=2000.).func("/World/Light", sim.DomeLightCfg(intensity=2000.))
        # Adding serial dummy axes changes articulation adjacency; retain the
        # original physical link-pair exclusions to avoid new self contacts.
        from pxr import UsdPhysics
        from isaacsim.core.utils.stage import get_current_stage
        stage = get_current_stage()
        original = ET.parse(cfg.humanoid_xml).getroot()
        adjacent = [(parent.get("name"), child.get("name"))
                    for parent in original.iter("body") for child in parent.findall("body")]
        for left, right in adjacent:
            prim = stage.GetPrimAtPath(body_paths[left].replace("/env_.*/", "/env_0/"))
            relation = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
            relation.AddTarget(body_paths[right].replace("/env_.*/", "/env_0/"))
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=["/World/Ground"])
        # Prevent ball-hand collision impulses in the snap baseline, matching Gym.
        if cfg.task == "juggle_walk" and cfg.catch_mode != "contact":
            from pxr import UsdPhysics
            from isaacsim.core.utils.stage import get_current_stage
            stage = get_current_stage()
            for index in range(cfg.num_envs):
                base = f"/World/envs/env_{index}"
                bodies = [p for p in stage.Traverse() if str(p.GetPath()).startswith(base+"/Robot/")
                          and p.GetName() in {"left_hand", "right_hand", "left_lower_arm", "right_lower_arm"}]
                for body in bodies:
                    relation = UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel()
                    relation.SetTargets([f"{base}/Ball{k}" for k in range(3)])

        self.sim.reset()
        self.scene.update(self.physics_dt)
        self.body_names, self.joint_names = library.body_names, library.joint_names
        missing_bodies = set(self.body_names)-set(self.robot.body_names)
        missing_joints = set(self.joint_names)-set(self.robot.joint_names)
        if missing_bodies or missing_joints or self.robot.num_joints != len(self.joint_names):
            raise RuntimeError(f"MJCF conversion changed the skeleton. Missing bodies={missing_bodies}, joints={missing_joints}; actual joints={self.robot.joint_names}")
        self.body_order = [self.robot.body_names.index(n) for n in self.body_names]
        self.joint_order = [self.robot.joint_names.index(n) for n in self.joint_names]
        self.limits = self.robot.data.soft_joint_pos_limits[:, self.joint_order]
        if not torch.isfinite(self.limits).all():
            raise RuntimeError("Every controlled joint must have finite joint limits")
        self.all_ids = torch.arange(cfg.num_envs, device=cfg.device)

    def read(self):
        # Link-frame velocities, rather than COM velocities, match mocap FK.
        state = self.robot.data.body_link_state_w[:, self.body_order].clone()
        state[..., :3] -= self.scene.env_origins[:, None]
        balls = torch.zeros(self.cfg.num_envs, 3, 13, device=self.cfg.device)
        if self.ball_objects:
            balls = torch.stack([b.data.root_state_w for b in self.ball_objects], 1).clone()
            balls[..., :3] -= self.scene.env_origins[:, None]
        return state, balls

    def reset(self, ids, state, joints, balls=None):
        root = state[:, 0].clone()
        root[:, :3] += self.scene.env_origins[ids]
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids=ids)
        limits = self.limits[ids]
        q = joints[..., 0].clamp(limits[..., 0], limits[..., 1])
        self.robot.write_joint_state_to_sim(q, joints[..., 1], joint_ids=self.joint_order, env_ids=ids)
        self.robot.set_joint_position_target(q, joint_ids=self.joint_order, env_ids=ids)
        self.robot.reset(ids)
        if balls is not None:
            self.write_balls(balls, ids)
        self.scene.reset(ids)

    def write_balls(self, balls, ids=None):
        if ids is None:
            ids = self.all_ids
        for k, obj in enumerate(self.ball_objects):
            value = balls[:, k].clone()
            value[:, :3] += self.scene.env_origins[ids]
            obj.write_root_pose_to_sim(value[:, :7], env_ids=ids)
            obj.write_root_velocity_to_sim(value[:, 7:], env_ids=ids)

    def step(self, actions, cascade):
        limits = self.limits
        target = limits[..., 0]+(actions.clamp(-1, 1)+1)*.5*(limits[..., 1]-limits[..., 0])
        self.robot.set_joint_position_target(target, joint_ids=self.joint_order)
        for _ in range(self.cfg.physics_substeps):
            if cascade is not None and self.cfg.catch_mode != "contact":
                state, balls = self.read()
                hands = state[:, [self.body_names.index("left_hand"), self.body_names.index("right_hand")]]
                held_ids = (cascade.owner >= 0).any(-1).nonzero().flatten()
                if len(held_ids):
                    # Rewrite held balls only; free balls retain PhysX trajectories.
                    following = cascade.attachments(balls, hands)
                    for k, obj in enumerate(self.ball_objects):
                        ids = (cascade.owner[:, k] >= 0).nonzero().flatten()
                        if len(ids):
                            value = following[ids, k].clone()
                            value[:, :3] += self.scene.env_origins[ids]
                            obj.write_root_pose_to_sim(value[:, :7], env_ids=ids)
                            obj.write_root_velocity_to_sim(value[:, 7:], env_ids=ids)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render)
            self.scene.update(self.physics_dt)

    def body_contact_forces(self):
        return torch.stack([sensor.data.net_forces_w[:, 0] for sensor in self.body_sensors], 1)

    def contacts(self):
        if not self.ball_sensors:
            return None
        return torch.stack([sensor.data.force_matrix_w.norm(dim=-1).sum(dim=1) > .01
                            for sensor in self.ball_sensors], 1)

    def close(self):
        self.sim.stop()
