import math
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from composite_motion.usd_asset import shape_properties, combined_inertia


def test_sphere_mass_and_inertia():
    radius, density = .1, 1000
    geom = ET.fromstring(f'<geom type="sphere" size="{radius}" density="{density}"/>')
    mass, center, inertia = shape_properties(geom)
    assert mass == pytest.approx(4*math.pi*radius**3*density/3)
    np.testing.assert_allclose(center, 0)
    np.testing.assert_allclose(inertia, np.eye(3)*.4*mass*radius**2)


def test_capsule_inertia_rotates_with_axis():
    x = ET.fromstring('<geom type="capsule" fromto="-1 0 0 1 0 0" size=".1" mass="2"/>')
    z = ET.fromstring('<geom type="capsule" fromto="0 0 -1 0 0 1" size=".1" mass="2"/>')
    _, _, ix = shape_properties(x)
    _, _, iz = shape_properties(z)
    assert ix[0, 0] < ix[1, 1]
    np.testing.assert_allclose(np.diag(ix), np.diag(iz)[[2, 1, 0]])


def test_parallel_axis_combination_is_positive():
    a = ET.fromstring('<geom type="sphere" pos="-1 0 0" size=".1" mass="1"/>')
    b = ET.fromstring('<geom type="sphere" pos="1 0 0" size=".1" mass="1"/>')
    mass, center, values, quaternion = combined_inertia([a, b])
    assert mass == 2
    np.testing.assert_allclose(center, 0)
    assert (values > 0).all()
    assert sorted(values) == pytest.approx([.008, 2.008, 2.008])
    assert np.linalg.norm(quaternion) == pytest.approx(1)


def test_usd_has_one_articulation_and_valid_dummy_inertias(tmp_path):
    pytest.importorskip("pxr.Usd", reason="USD is optional in the learning-core environment")
    from pxr import Usd, UsdPhysics
    from composite_motion.usd_asset import author_humanoid
    original = tmp_path/"model.xml"
    original.write_text('''<mujoco><worldbody><body name="pelvis" pos="0 0 1">
      <freejoint/><geom type="sphere" size=".1" mass="1"/>
      <body name="torso" pos="0 0 .2">
        <joint name="x" axis="1 0 0"/><joint name="y" axis="0 1 0"/>
        <joint name="z" axis="0 0 1"/><geom type="sphere" size=".1" mass="1"/>
      </body></body></worldbody></mujoco>''')
    cfg = SimpleNamespace(humanoid_xml=original, cache_dir=tmp_path/"usd", catch_mode="snap")
    stage = Usd.Stage.Open(str(author_humanoid(cfg)))
    assert sum(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in stage.Traverse()) == 1
    joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    assert sorted(p.GetName() for p in joints) == ["x", "y", "z"]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = UsdPhysics.MassAPI(prim)
            assert mass.GetMassAttr().Get() > 0
            assert min(mass.GetDiagonalInertiaAttr().Get()) > 0
