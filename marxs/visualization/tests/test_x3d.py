# Licensed under GPL version 3 - see LICENSE.rst
import copy
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from x3d import x3d

from ...optics import FlatDetector, RectangleAperture
from ...design import RowlandTorus
from ..markup import HUD_CoordinateSystem
from ..x3d import Scene, coord_system, labelled_arrow, plot_rays, plot_object

def compare_trimmed(text1, text2):
    for line1, line2 in zip(text1.split('\n'), text2.split('\n')):
        assert line1.strip() == line2.strip()

def test_skip_plot():
    '''Test that plot is skipped with no warning if explicitly
    requested.'''
    det = FlatDetector(zoom=2, position=[2., 3., 4.])
    # First one does not exist, but second one should lead to skip
    # with no warning
    det.display = copy.copy(det.display)
    det.display['shape'] = 'boxxx; None'
    out = plot_object(det)
    out_expected = '''<Scene/>'''
    # check that nothing was added to the scene (i.e. we get an empty scene)
    compare_trimmed(out.XML(), out_expected)

def test_box():
    '''Any box shaped element has the same representation so it's
    OK to test just one of them.'''
    det = FlatDetector(zoom=2, position=[2., 3., 4.])
    det.display = det.display
    det.display['opacity'] = 0.1
    out = plot_object(det)
    out_expected = """<Scene>
  <Shape>
    <Appearance>
      <Material diffuseColor='1.0 1.0 0.0' transparency='0.9'/>
    </Appearance>
    <IndexedFaceSet colorPerVertex='false' coordIndex='0 2 3 1 -1 4 6 7 5 -1 0 4 6 2 -1 1 5 7 3 -1 0 4 5 1 -1 2 6 7 3 -1' solid='false'>
      <Coordinate point='0.0 0.001 0.002 0.0 0.005 0.002 0.0 0.001 0.006 0.0 0.005 0.006 0.002 0.001 0.002 0.002 0.005 0.002 0.002 0.001 0.006 0.002 0.005 0.006'/>
    </IndexedFaceSet>
  </Shape>
</Scene>
"""
    compare_trimmed(out.XML(), out_expected)

def test_aperture():
    '''Test a plane_with_hole representation.'''
    det = RectangleAperture(zoom=5)
    det.display = det.display
    det.display['opacity'] = 0.3
    out = plot_object(det)
    out_expected = """<Scene>
  <Shape>
    <Appearance>
      <Material diffuseColor='0.0 0.75 0.75' transparency='0.7'/>
    </Appearance>
    <IndexedTriangleSet colorPerVertex='false' index='0 4 5 1 0 5 1 5 6 2 1 6 2 6 7 3 2 7 3 7 4 0 3 4' solid='false'>
      <Coordinate point='0.0 0.015 0.015 0.0 -0.015 0.015 0.0 -0.015 -0.015 0.0 0.015 -0.015 0.0 0.005 0.005 0.0 -0.005 0.005 0.0 -0.005 -0.005 0.0 0.005 -0.005'/>
    </IndexedTriangleSet>
  </Shape>
</Scene>
"""
    compare_trimmed(out.XML(), out_expected)


def test_surface():
    '''Test an object that's represented as a surface.'''
    rowland = RowlandTorus(R=1000, r=100)
    rowland.display['coo1'] = np.linspace(1, 2, 4)
    rowland.display['coo2'] = np.linspace(-.2, .2, 3)
    out = plot_object(rowland)
    out_expected = """<Scene>
  <Shape>
    <Appearance>
      <Material diffuseColor='1.0 0.3 0.3' transparency='0.8'/>
    </Appearance>
    <IndexedFaceSet colorPerVertex='false' coordIndex='0 1 4 3 -1 1 2 5 4 -1 3 4 7 6 -1 4 5 8 7 -1 6 7 10 9 -1 7 8 11 10 -1' solid='false'>
      <Coordinate point='1.033 0.0841 -0.2094 1.054 0.0841 0.0 1.033 0.0841 0.2094 1.0031 0.0972 -0.2033 1.0235 0.0972 0.0 1.0031 0.0972 0.2033 0.9707 0.0995 -0.1968 0.9904 0.0995 0.0 0.9707 0.0995 0.1968 0.9393 0.0909 -0.1904 0.9584 0.0909 0.0 0.9393 0.0909 0.1904'/>
    </IndexedFaceSet>
  </Shape>
</Scene>
"""
    compare_trimmed(out.XML(), out_expected)


def test_rays():
    '''Just two rays to make sure the format is right.'''
    rays = plot_rays(np.arange(12).reshape(2,2,3))
    out_expected = """<Scene>
  <Shape>
    <Appearance>
      <Material emissiveColor='0.27 0.0 0.33'/>
    </Appearance>
    <LineSet vertexCount='2 2'>
      <Coordinate point='0.0 0.001 0.002 0.003 0.004 0.005 0.006 0.007 0.008 0.009 0.01 0.011'/>
    </LineSet>
  </Shape>
</Scene>
"""
    compare_trimmed(rays.XML(), out_expected)

def test_scale_factor():
    """Change the module level scale_factor.
    Otherwise, this test is identical to test_rays."""
    from .. import x3d

    old_scale = x3d.scale_factor
    x3d.scale_factor = 1e-2  # now use cm as unit
    rays = plot_rays(np.arange(12).reshape(2, 2, 3))
    out_expected = """<Scene>
  <Shape>
    <Appearance>
      <Material emissiveColor='0.27 0.0 0.33'/>
    </Appearance>
    <LineSet vertexCount='2 2'>
      <Coordinate point='0.0 0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.1 0.11'/>
    </LineSet>
  </Shape>
</Scene>
"""
    compare_trimmed(rays.XML(), out_expected)
    x3d.scale_factor = old_scale  # reset to old value


def test_labelled_arrow():
    rotation = (0, 0, 1, -np.pi / 2)
    arrow = labelled_arrow(
        rotation,
        "+X",
        (0.7, 0.1, 0.1),
        (0.2, 0.03, 0.03),
    )
    root = ET.fromstring(arrow.XML())

    assert root.attrib["rotation"] == "0 0 1 -1.5707963267948966"
    assert root.find(".//Cylinder").attrib["radius"] == "0.025"

    material = root.find(".//Material")
    assert material.attrib["diffuseColor"] == "0.7 0.1 0.1"
    assert material.attrib["emissiveColor"] == "0.2 0.03 0.03"

    label_transform = root.find("./Group/Transform")
    assert label_transform.attrib["translation"] == "0 1.15 0"
    assert label_transform.attrib["rotation"] == "0 0 1 1.5707963267948966"
    assert root.find(".//Text").attrib["string"] == '"+X"'


def test_coord_system():
    """Interactive behavior is hard to test, this is merely a regression test
    that notes if the underlying code is changed."""
    markup = HUD_CoordinateSystem(
        scale=0.25,
        relative_position=(-0.1, -0.2, -0.3),
    )
    scene = coord_system(markup, markup.display)
    root = ET.fromstring(scene.XML())

    sensor = root.find("./ProximitySensor")
    assert sensor.attrib == {
        "DEF": "HereIAm",
        "size": "100000 100000 100000",
    }

    hud = root.find("./Transform[@DEF='HUD']/Transform")
    assert hud.attrib["translation"] == "-0.1 -0.2 -0.3"
    assert hud.attrib["scale"] == "0.25 0.25 0.25"

    layer = hud.find("./Transform[@DEF='layer2']")
    assert [text.attrib["string"] for text in layer.findall(".//Text")] == [
        '"+X"',
        '"+Y"',
        '"+Z"',
    ]
    emissive_colors = [
        material.attrib["emissiveColor"] for material in layer.findall(".//Material")
    ]
    assert all("np.float" not in color for color in emissive_colors)

    script = root.find("./Script[@DEF='InvertRotationScript']")
    assert [field.attrib["name"] for field in script.findall("./field")] == [
        "invert_rotation",
        "inverted_rotation",
    ]

    routes = {
        (route.attrib["fromNode"], route.attrib["toNode"])
        for route in root.findall("./ROUTE")
    }
    assert routes == {
        ("HereIAm", "HUD"),
        ("HereIAm", "InvertRotationScript"),
        ("InvertRotationScript", "layer2"),
    }


@pytest.mark.parametrize("implementation", ["X3DOM", "X_ITE"])
def test_html_preserves_embedded_x3d_script(implementation):
    scene = Scene()
    script = x3d.Script(
        DEF="invert",
        sourceCode="""ecmascript:
function invert (value, time)
{
  output = value < 0 ? -value : value;
}""",
    )
    script.field = [
        x3d.field(accessType="inputOnly", name="value", type="SFFloat"),
        x3d.field(accessType="outputOnly", name="output", type="SFFloat"),
    ]
    scene.children.append(script)
    scene.set_X3D_implementation(implementation)

    html = scene.HTML()

    assert '<Script DEF="invert" type="model/x3d+xml">' in html
    assert '<field accessType="inputOnly" name="value" type="SFFloat"></field>' in html
    assert "<![CDATA[ecmascript:" in html
    assert "output = value < 0 ? -value : value;" in html


@pytest.mark.remote_data
def test_zip_file(tmp_path):
    """Check that a zipfile is created and contains the right files."""
    zipfile = pytest.importorskip("zipfile", reason="Test writes zip file")
    rays = plot_rays(np.arange(12).reshape(2, 2, 3))
    rays.write_html_archive(base_name=tmp_path / "figure", format="zip")
    assert (tmp_path / "figure.zip").exists()

    zip = zipfile.ZipFile(tmp_path / "figure.zip")
    assert "figure.html" in zip.namelist()
    assert "x3dom.js" in zip.namelist()
    assert "x3dom.css" in zip.namelist()


@pytest.mark.remote_data
def test_zip_file_X_ITE(tmp_path):
    """Check that a zipfile is created and contains the right files."""
    zipfile = pytest.importorskip("zipfile", reason="Test writes zip file")
    rays = plot_rays(np.arange(12).reshape(2, 2, 3))
    rays.set_X3D_implementation("X_ITE")
    rays.write_html_archive(base_name=tmp_path / "figure", format="zip")
    assert (tmp_path / "figure.zip").exists()

    zip = zipfile.ZipFile(tmp_path / "figure.zip")
    assert "figure.html" in zip.namelist()
    assert "x_ite.min.js" in zip.namelist()
    assert "x3dom.css" not in zip.namelist()
