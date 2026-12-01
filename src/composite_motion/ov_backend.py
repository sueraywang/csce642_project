"""Current Isaac Lab standalone PhysX adapter; no Kit/Vulkan dependency."""
import math
import re
import xml.etree.ElementTree as ET
import torch
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
import isaaclab.sim as sim
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab_ov.physics import OvPhysxCfg
from .usd_asset import author_humanoid


def to_xyzw(pose):
    return pose[..., [0, 1, 2, 4, 5, 6, 3]].contiguous()


def from_xyzw(state):
    result = state.clone()
    result[..., 3:7] = state[..., [6, 3, 4, 5]]
    return result


class OvBackend:
    is_physics = True
    backend_name = "ovphysx"

    def __init__(self, cfg, library, render=False):
        if render:
            raise ValueError("Standalone physics is headless; use the Kit backend on a supported graphics host for rendering")
        self.cfg = cfg
        self.physics_dt = cfg.dt/cfg.physics_substeps
        self.context = sim.build_simulation_context(
            device=cfg.device, sim_cfg=sim.SimulationCfg(device=cfg.device, dt=self.physics_dt,
                physics=OvPhysxCfg()), auto_add_lighting=False)
        self.sim = self.context.__enter__()
        self.stage = get_current_stage()
        model = author_humanoid(cfg)
        self.body_names, self.joint_names = library.body_names, library.joint_names
        width = math.ceil(math.sqrt(cfg.num_envs))
        self.origins = torch.tensor([[8.*(i % width), 8.*(i//width), 0.] for i in range(cfg.num_envs)],
                                    dtype=torch.float32, device=cfg.device)
        material = UsdShade.Material.Define(self.stage, "/World/GroundMaterial")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(1.)
        api.CreateDynamicFrictionAttr(1.)
        api.CreateRestitutionAttr(0.)
        ground = UsdGeom.Cube.Define(self.stage, "/World/Ground")
        ground.CreateSizeAttr(1.)
        ground.AddTranslateOp().Set(Gf.Vec3d(0., 0., -.05))
        ground.AddScaleOp().Set(Gf.Vec3f(2000., 2000., .1))
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(ground.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
        ground_group = UsdPhysics.CollisionGroup.Define(self.stage, "/World/Groups/ground")
        ground_group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/World/Ground"])
        for i in range(cfg.num_envs):
            base = f"/World/envs/env_{i}"
            UsdGeom.Xform.Define(self.stage, base)
            robot = UsdGeom.Xform.Define(self.stage, base+"/Robot")
            robot.GetPrim().GetReferences().AddReference(str(model))
            robot.AddTranslateOp().Set(Gf.Vec3d(*self.origins[i].cpu().tolist()))
            if cfg.task == "juggle_walk":
                for k in range(3):
                    ball = UsdGeom.Sphere.Define(self.stage, base+f"/Ball{k}")
                    ball.CreateRadiusAttr(cfg.ball_radius)
                    ball.AddTranslateOp().Set(Gf.Vec3d(*((self.origins[i]+torch.tensor([0., 0., 2.+k*.2], device=cfg.device)).cpu().tolist())))
                    UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
                    mass = UsdPhysics.MassAPI.Apply(ball.GetPrim())
                    mass.CreateMassAttr(.057)
                    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.4*.057*cfg.ball_radius**2))
                    UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
                    ball.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
                    ball.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
                    UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(
                        UsdShade.Material(self.stage.GetPrimAtPath(base+"/Robot/Material")),
                        UsdShade.Tokens.weakerThanDescendants, "physics")
                if cfg.catch_mode != "contact":
                    for name in ("left_hand", "right_hand", "left_lower_arm", "right_lower_arm"):
                        relation = UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(base+"/Robot/"+name)).CreateFilteredPairsRel()
                        for k in range(3):
                            relation.AddTarget(base+f"/Ball{k}")
                    for k in range(3):
                        relation = UsdPhysics.FilteredPairsAPI.Apply(self.stage.GetPrimAtPath(base+f"/Ball{k}")).CreateFilteredPairsRel()
                        relation.SetTargets([base+f"/Ball{j}" for j in range(3) if j != k])
            group = UsdPhysics.CollisionGroup.Define(self.stage, f"/World/Groups/env{i}")
            group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([base])
            group.CreateInvertFilteredGroupsAttr(True)
            group.CreateFilteredGroupsRel().SetTargets([group.GetPath(), ground_group.GetPath()])
        joints = [j for j in ET.parse(cfg.humanoid_xml).getroot().iter("joint") if j.get("name") and j.get("type") != "free"]
        stiffness = {re.escape(j.get("name")): float(j.get("stiffness", 200)) for j in joints}
        damping = {re.escape(j.get("name")): float(j.get("damping", 20)) for j in joints}
        armature = {re.escape(j.get("name")): float(j.get("armature", .01)) for j in joints}
        self.robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_.*/Robot",
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., 1.), joint_pos={".*": 0.}),
            actuators={"body": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=stiffness,
                damping=damping, armature=armature, joint_effort_limit=500., joint_velocity_limit=100.)}))
        self.ball_objects = [RigidObject(RigidObjectCfg(prim_path=f"/World/envs/env_.*/Ball{k}"))
                             for k in range(3)] if cfg.task == "juggle_walk" else []
        self.body_sensor = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/("+ "|".join(self.body_names) +")", update_period=0.))
        self.body_sensors = [self.body_sensor]
        self.ball_sensors = [ContactSensor(ContactSensorCfg(
            prim_path=f"/World/envs/env_.*/Ball{k}", update_period=0.,
            filter_prim_paths_expr=["/World/envs/env_.*/Robot/left_hand", "/World/envs/env_.*/Robot/right_hand"]))
            for k in range(3)] if cfg.task == "juggle_walk" and cfg.catch_mode == "contact" else []
        self.assets = [self.robot, *self.ball_objects]
        self.sensors = [*self.body_sensors, *self.ball_sensors]
        self.sim.reset()
        for asset in self.assets:
            asset.update(self.physics_dt)
        missing_bodies = set(self.body_names)-set(self.robot.body_names)
        missing_joints = set(self.joint_names)-set(self.robot.joint_names)
        if missing_bodies or missing_joints or self.robot.num_joints != len(self.joint_names):
            raise RuntimeError(f"USD skeleton mismatch: bodies={missing_bodies}, joints={missing_joints}; actual={self.robot.joint_names}")
        self.body_order = [self.robot.body_names.index(n) for n in self.body_names]
        self.joint_order = [self.robot.joint_names.index(n) for n in self.joint_names]
        self.limits = self.robot.data.soft_joint_pos_limits.torch[:, self.joint_order].clone()
        self.all_ids = torch.arange(cfg.num_envs, device=cfg.device)
        self.contact_order = [self.body_sensor.body_names.index(name) for name in self.body_names]

    def read(self):
        state = from_xyzw(self.robot.data.body_link_state_w.torch[:, self.body_order])
        state[..., :3] -= self.origins[:, None]
        balls = torch.zeros(self.cfg.num_envs, 3, 13, device=self.cfg.device)
        if self.ball_objects:
            balls = from_xyzw(torch.stack([b.data.root_link_state_w.torch for b in self.ball_objects], 1))
            balls[..., :3] -= self.origins[:, None]
        return state, balls

    def reset(self, ids, state, joints, balls=None):
        root = state[:, 0].clone()
        root[:, :3] += self.origins[ids]
        self.robot.reset(env_ids=ids)
        self.robot.write_root_pose_to_sim_index(root_pose=to_xyzw(root[:, :7]), env_ids=ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=root[:, 7:].contiguous(), env_ids=ids)
        limits = self.limits[ids]
        q = joints[..., 0].clamp(limits[..., 0], limits[..., 1]).contiguous()
        self.robot.write_joint_state_to_sim_index(position=q, velocity=joints[..., 1].contiguous(),
                                                  joint_ids=self.joint_order, env_ids=ids)
        self.robot.set_joint_position_target_index(target=q, joint_ids=self.joint_order, env_ids=ids)
        if balls is not None:
            self.write_balls(balls, ids)
        for sensor in self.sensors:
            sensor.reset(ids)

    def write_balls(self, balls, ids=None):
        ids = self.all_ids if ids is None else ids
        for k, obj in enumerate(self.ball_objects):
            value = balls[:, k].clone()
            value[:, :3] += self.origins[ids]
            obj.write_root_pose_to_sim_index(root_pose=to_xyzw(value[:, :7]), env_ids=ids)
            obj.write_root_velocity_to_sim_index(root_velocity=value[:, 7:].contiguous(), env_ids=ids)

    def step(self, actions, cascade):
        target = self.limits[..., 0]+(actions.clamp(-1, 1)+1)*.5*(self.limits[..., 1]-self.limits[..., 0])
        self.robot.set_joint_position_target_index(target=target.contiguous(), joint_ids=self.joint_order)
        for _ in range(self.cfg.physics_substeps):
            if cascade is not None and self.cfg.catch_mode != "contact":
                state, balls = self.read()
                hands = state[:, [self.body_names.index("left_hand"), self.body_names.index("right_hand")]]
                following = cascade.attachments(balls, hands)
                for k, obj in enumerate(self.ball_objects):
                    ids = (cascade.owner[:, k] >= 0).nonzero().flatten()
                    if len(ids):
                        value = following[ids, k].clone()
                        value[:, :3] += self.origins[ids]
                        obj.write_root_pose_to_sim_index(root_pose=to_xyzw(value[:, :7]), env_ids=ids)
                        obj.write_root_velocity_to_sim_index(root_velocity=value[:, 7:].contiguous(), env_ids=ids)
            for asset in self.assets:
                asset.write_data_to_sim()
            self.sim.step()
            for asset in self.assets:
                asset.update(self.physics_dt)
            for sensor in self.sensors:
                sensor.update(self.physics_dt)

    def body_contact_forces(self):
        return self.body_sensor.data.net_forces_w.torch[:, self.contact_order]

    def contacts(self):
        return (torch.stack([s.data.force_matrix_w.torch.norm(dim=-1).sum(1) > .01 for s in self.ball_sensors], 1)
                if self.ball_sensors else None)

    def close(self):
        self.context.__exit__(None, None, None)
