import xml.etree.ElementTree as ET
from types import SimpleNamespace
from composite_motion.assets import make_model


def test_serial_hinge_conversion_preserves_names_order_and_offsets(tmp_path):
    source = tmp_path/"original.xml"
    source.write_text('''<mujoco><worldbody><geom type="plane"/>
      <body name="pelvis" pos="0 0 1"><freejoint name="root"/>
        <body name="torso" pos="0 0 .2"><joint name="x" axis="1 0 0"/>
          <joint name="y" axis="0 1 0"/><joint name="z" axis="0 0 1"/>
          <geom type="sphere" size=".1"/>
          <body name="left_hand"><geom type="sphere" size=".04"/></body>
          <body name="right_hand"><geom type="sphere" size=".04"/></body>
        </body>
      </body></worldbody></mujoco>''')
    cfg = SimpleNamespace(humanoid_xml=source, cache_dir=tmp_path/"cache", catch_mode="contact")
    result = ET.parse(make_model(cfg)).getroot()
    bodies = {b.get("name"): b for b in result.iter("body")}
    assert all(len(b.findall("joint")) <= 1 for b in bodies.values())
    assert [j.get("name") for j in result.iter("joint")] == ["x", "y", "z"]
    assert bodies["torso_axis_0"].get("pos") == "0 0 .2"
    assert bodies["torso"].get("pos") == "0 0 0"
    assert len(bodies["left_hand"].findall("geom")) == 6
    assert len(bodies["right_hand"].findall("geom")) == 6
    assert result.find("worldbody").find("geom") is None
    assert "torso_axis_0" not in source.read_text()
