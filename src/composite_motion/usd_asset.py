"""Author the humanoid directly as USD with explicit mass, inertia and hinge axes.

This avoids simulator-specific MJCF importer changes. Geometry and PD settings
come from the original MJCF; serial-axis preparation preserves all named DOFs.
"""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .assets import make_model


def shape_properties(geom):
    """Mass, center and inertia about the shape center, in body coordinates."""
    kind = geom.get("type", "sphere")
    size = np.fromstring(geom.get("size", ".001"), sep=" ")
    center = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
    orient = np.eye(3)
    if kind == "sphere":
        r = size[0]
        volume = 4*math.pi*r**3/3
        inertia_per_mass = np.eye(3)*(.4*r*r)
    elif kind == "box":
        half = np.resize(size, 3)
        volume = 8*np.prod(half)
        inertia_per_mass = np.diag([(half[1]**2+half[2]**2)/3,
                                   (half[0]**2+half[2]**2)/3,
                                   (half[0]**2+half[1]**2)/3])
    elif kind == "capsule":
        ends = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        center = ends.mean(0)
        axis = ends[1]-ends[0]
        height = np.linalg.norm(axis)
        r = size[0]
        cylinder = math.pi*r*r*height
        sphere = 4*math.pi*r**3/3
        volume = cylinder+sphere
        parallel = (.5*cylinder*r*r+.4*sphere*r*r)/volume
        perp = (cylinder*(3*r*r+height*height)/12+
                sphere*(.4*r*r+height*height/4+3*height*r/8))/volume
        unit = axis/height
        inertia_per_mass = perp*np.eye(3)+(parallel-perp)*np.outer(unit, unit)
    else:
        raise ValueError(f"Unsupported MJCF geometry: {kind}")
    mass = float(geom.get("mass", float(geom.get("density", 1000))*volume))
    if "quat" in geom.attrib:
        q = np.fromstring(geom.get("quat"), sep=" ")
        orient = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
        inertia_per_mass = orient@inertia_per_mass@orient.T
    return mass, center, mass*inertia_per_mass


def combined_inertia(geometries):
    components = [shape_properties(geom) for geom in geometries]
    mass = sum(part[0] for part in components)
    center = sum(m*p for m, p, _ in components)/mass
    inertia = np.zeros((3, 3))
    for m, point, tensor in components:
        offset = point-center
        inertia += tensor+m*(np.dot(offset, offset)*np.eye(3)-np.outer(offset, offset))
    values, basis = np.linalg.eigh(inertia)
    if np.linalg.det(basis) < 0:
        basis[:, 0] *= -1
    quat = Rotation.from_matrix(basis).as_quat()
    return mass, center, np.maximum(values, 1e-8), quat[[3, 0, 1, 2]]


def author_humanoid(cfg):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    xml = make_model(cfg)
    destination = Path(cfg.cache_dir).resolve()/f"humanoid_explicit_{cfg.catch_mode}.usda"
    stage = Usd.Stage.CreateNew(str(destination)) if not destination.exists() else Usd.Stage.Open(str(destination))
    stage.GetRootLayer().Clear()
    robot = UsdGeom.Xform.Define(stage, "/Robot")
    stage.SetDefaultPrim(robot.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
    robot.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    robot.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
    robot.GetPrim().CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(8)
    robot.GetPrim().CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(1)
    material = UsdShade.Material.Define(stage, "/Robot/Material")
    material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    material_api.CreateStaticFrictionAttr(1.5 if cfg.catch_mode == "contact" else 1.)
    material_api.CreateDynamicFrictionAttr(1. if cfg.catch_mode == "contact" else 1.)
    material_api.CreateRestitutionAttr(0.)
    UsdGeom.Scope.Define(stage, "/Robot/Joints")
    body_paths, positions, rotations = {}, {}, {}
    world = ET.parse(xml).getroot().find("worldbody")

    def vector(value):
        return Gf.Vec3f(*map(float, value))

    def quaternion(value):
        return Gf.Quatf(float(value[0]), vector(value[1:]))

    def visit(body, parent=None):
        name = body.get("name")
        pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        rot = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        local_rotation = Rotation.from_quat(rot[[1, 2, 3, 0]])
        parent_rot = rotations[parent] if parent else Rotation.identity()
        world_pos = positions[parent]+parent_rot.apply(pos) if parent else pos
        world_rot = parent_rot*local_rotation
        path = "/Robot/"+name
        body_paths[name], positions[name], rotations[name] = path, world_pos, world_rot
        link = UsdGeom.Xform.Define(stage, path)
        link.AddTranslateOp().Set(Gf.Vec3d(*world_pos))
        q = world_rot.as_quat()
        link.AddOrientOp().Set(Gf.Quatf(float(q[3]), vector(q[:3])))
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        geometries = body.findall("geom")
        mass, center, diagonal, axes = combined_inertia(geometries)
        mass_api = UsdPhysics.MassAPI.Apply(link.GetPrim())
        mass_api.CreateMassAttr(float(mass))
        mass_api.CreateCenterOfMassAttr(vector(center))
        mass_api.CreateDiagonalInertiaAttr(vector(diagonal))
        mass_api.CreatePrincipalAxesAttr(quaternion(axes))
        link.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
        link.GetPrim().CreateAttribute("physxRigidBody:enableGyroscopicForces", Sdf.ValueTypeNames.Bool).Set(True)
        if "_axis_" not in name:
            link.GetPrim().AddAppliedSchema("PhysxContactReportAPI")
            link.GetPrim().CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
        for i, geom in enumerate(geometries):
            if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
                continue
            kind = geom.get("type", "sphere")
            size = np.fromstring(geom.get("size", ".001"), sep=" ")
            geom_path = path+f"/shape_{i}"
            center = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
            orientation = Rotation.identity()
            if kind == "sphere":
                shape = UsdGeom.Sphere.Define(stage, geom_path)
                shape.CreateRadiusAttr(float(size[0]))
            elif kind == "box":
                shape = UsdGeom.Cube.Define(stage, geom_path)
                shape.CreateSizeAttr(1.)
                shape.AddScaleOp().Set(vector(2*np.resize(size, 3)))
            elif kind == "capsule":
                ends = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
                direction = ends[1]-ends[0]
                height = np.linalg.norm(direction)
                center = ends.mean(0)
                shape = UsdGeom.Capsule.Define(stage, geom_path)
                shape.CreateRadiusAttr(float(size[0]))
                shape.CreateHeightAttr(float(height))
                shape.CreateAxisAttr("Z")
                unit = direction/height
                if unit[2] < -.999999:
                    orientation = Rotation.from_rotvec([math.pi, 0., 0.])
                elif unit[2] < .999999:
                    axis = np.cross([0., 0., 1.], unit)
                    orientation = Rotation.from_rotvec(axis/np.linalg.norm(axis)*math.acos(unit[2]))
            else:
                raise ValueError(kind)
            if "quat" in geom.attrib:
                q = np.fromstring(geom.get("quat"), sep=" ")
                orientation = Rotation.from_quat(q[[1, 2, 3, 0]])
            shape.AddTranslateOp().Set(Gf.Vec3d(*center))
            q = orientation.as_quat()
            shape.AddOrientOp().Set(Gf.Quatf(float(q[3]), vector(q[:3])))
            # Apply translate/orient before scale; otherwise box positions scale.
            ops = shape.GetOrderedXformOps()
            shape.SetXformOpOrder(sorted(ops, key=lambda op: 2 if op.GetOpType() == UsdGeom.XformOp.TypeScale else (0 if op.GetOpType() == UsdGeom.XformOp.TypeTranslate else 1)))
            shape.CreateDisplayColorAttr([Gf.Vec3f(.45, .6, .75)])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
        if parent:
            elements = body.findall("joint")
            joint_element = elements[0] if elements else None
            if joint_element is None:
                joint = UsdPhysics.FixedJoint.Define(stage, "/Robot/Joints/fixed_"+name)
            else:
                joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/Joints/"+joint_element.get("name"))
                axis = np.fromstring(joint_element.get("axis"), sep=" ")
                joint.CreateAxisAttr("XYZ"[int(np.argmax(abs(axis)))])
                limits = np.fromstring(joint_element.get("range", "-180 180"), sep=" ")
                joint.CreateLowerLimitAttr(float(limits[0]))
                joint.CreateUpperLimitAttr(float(limits[1]))
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(joint_element.get("stiffness", 200)))
                drive.CreateDampingAttr(float(joint_element.get("damping", 20)))
                drive.CreateMaxForceAttr(500.)
                joint.GetPrim().AddAppliedSchema("PhysxJointAPI")
                joint.GetPrim().CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(float(joint_element.get("armature", .01)))
            joint.CreateBody0Rel().SetTargets([body_paths[parent]])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(vector(pos))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
            joint.CreateLocalRot0Attr(quaternion(rot))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.))
        for child in body.findall("body"):
            visit(child, name)
    for body in world.findall("body"):
        visit(body)
    # Parent-child exclusions from original physical skeleton, including hands.
    original = ET.parse(cfg.humanoid_xml).getroot()
    for parent in original.iter("body"):
        for child in parent.findall("body"):
            relation = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(body_paths[parent.get("name")])).CreateFilteredPairsRel()
            relation.AddTarget(body_paths[child.get("name")])
    stage.GetRootLayer().Save()
    return destination
