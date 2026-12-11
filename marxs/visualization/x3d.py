# Licensed under GPL version 3 - see LICENSE.rst
"""`X3D <https://www.web3d.org/x3d/what-x3d>`__ plotting backend

X3D is an open standard for interactive 3D models on the Web.
X3D models are stored in XML files and can be viewed in the
Jupyter notebook or on the web with different js libraries
without the installation of a plug-in.

This module implements the `~marxs.visualization.x3d.Scene`
class, which can represent itself as a complete HTML page to be
rendered directly or it can return the XML format to be saved
and used in other contexts.

Each plotting routine requires a `~marxs.visualization.x3d.Scene`
as input and objects are added to it (if no scene is passed in,
an empty one is generated.)

Under the hood, the XML is constructed using the
`x3d <https://pypi.org/project/x3d/>`__ Python package.

The default unit for length in X3D is meter. While MARXS is
technically scale-free, in practice it is often used with
lengths in mm. Thus, this module has a module-level variable
``scale_factor``, which is set to 1e-3 to convert from mm to m
and can be changed by the user if needed.
"""
import os
import re
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import wraps
from shutil import make_archive
from typing import Any, Literal
from warnings import warn

import numpy as np
from astropy.utils.decorators import format_doc
from matplotlib.colors import Normalize
from matplotlib.pyplot import get_cmap
from x3d import x3d

import marxs
from marxs.math import utils as mutils

from . import conf, utils

__all__ = [
    "Scene",
    "box",
    "container",
    "coord_system",
    "empty_scene",
    "indexed_triangle_set",
    "labelled_arrow",
    "plot_object",
    "plot_rays",
    "plot_registry",
    "surface",
    "triangulation",
]

scale_factor = 1e-3
"""Conversion between MARXS default length unit and X3D unit (m).

The default unit for length in X3D is meter. While MARXS is
technically scale-free, in practice it is often used with
lengths in mm. The plotting routines here convert from mm to m
by dividing by 1000. This number could be made into a parameter
in the future."""


doc_plot = '''
    {__doc__}

    Parameters
    ----------
    obj : `marxs.base.MarxsElement`
        The element that should be plotted.
    display : dict of None
        Dictionary with display settings.
    scene : `marxs.visualization.x3d.Scene` object
        A scene that this object is added to.
        If `None`, a new scene will be created.

    Returns
    -------
    scene : `marxs.visualization.x3d.Scene` object
        Scene with object added.
'''


def _x3d_xml_to_html(xml: str) -> str:
    """Serialize X3D XML as HTML without losing embedded script CDATA."""
    cdata_sections = []

    def replace_cdata(match):
        placeholder = f"MARXS_CDATA_SECTION_{len(cdata_sections)}"
        cdata_sections.append((placeholder, match.group(0)))
        return placeholder

    xml = re.sub(r"<!\[CDATA\[.*?\]\]>", replace_cdata, xml, flags=re.DOTALL)
    root = ET.fromstring(xml)
    for script in root.iter("Script"):
        script.set("type", "model/x3d+xml")

    html = ET.tostring(root, encoding="unicode", method="html")
    for placeholder, cdata in cdata_sections:
        html = html.replace(placeholder, cdata)
    return html


class Scene(x3d.Scene):
    """X3D Scene with added html formatting and embedding.

    This class extends the basic X3D Scene to include additional functionality
    for embedding the scene in HTML documents, particularly for use in Jupyter
    notebooks.

    Attributes
    ----------
    js_source : str
        URL or path to the JavaScript source for the X3D implementation.
    css_source : str
        URL or path to the CSS source for the X3D implementation.
    x3d_implementation : str
        The X3D implementation being used, either "X3DOM" or "X_ITE".
        Use `set_X3D_implementation()` to set this attribute because this
        also sets the appropriate js_source and css_source.

    Parameters
    ----------
    children : list of x3d nodes, optional
        List of child nodes to include in the scene. If not provided, an empty
        list is used.
    kwargs : dict
        Additional keyword arguments are passed to the base `x3d.Scene` constructor.
    """

    dimension_px = (600, 400)
    """Dimension in pixels for default embedding in HTML."""

    meta: dict[str, Any] = {}
    """Dictionary of metadata to add to the X3D header."""

    def __init__(self, children=None, **kwargs):
        """Initialize the Scene with optional children and keyword arguments."""
        super().__init__(children=children, **kwargs)
        self.set_X3D_implementation("X3DOM")

    def embed_in_X3D(self) -> x3d.X3D:
        """Embed the scene in a full X3D element.

        The root element in an X3D file is the ``X3D`` element, but in
        marxs, we usually just manipulate the scene itself.
        This method creates the full X3D element with the appropriate header
        and embeds this scene into it using some sensible defaults. For example,
        it adds metadata such as the creation date and MARXS version.
        For more control, manually create that `x3d.head` and `x3d.X3D`
        elements.

        Returns
        -------
        x3d_element : `x3d.X3D` object
            X3D element containing this scene.
        """
        my_head = x3d.head(
            children=[
                x3d.meta(name="creator", content=f"MARXS {marxs.__version__}"),
                x3d.meta(name="created", content=f"{datetime.now().isoformat()}"),
            ]
        )
        for k, v in self.meta.items():
            my_head.children.append(x3d.meta(name=k, content=v))
        return x3d.X3D(profile="Immersive", head=my_head, Scene=self)

    def set_X3D_implementation(self, implementation: Literal["X3DOM", "X_ITE"]) -> None:
        """Set the X3D implementation to use for HTML embedding.

        This method sets the appropriate JavaScript and CSS sources for the
        specified X3D implementation. It also updates the `x3d_implementation`
        attribute to reflect the chosen implementation.

        Parameters
        ----------
        implementation : {"X3DOM", "X_ITE"}
            The X3D implementation to use. Must be either "X3DOM" or "X_ITE".
        """
        match implementation:
            case "X3DOM":
                self.js_source = "https://www.x3dom.org/download/x3dom.js"
                self.css_source = "https://www.x3dom.org/download/x3dom.css"
            case "X_ITE":
                self.js_source = (
                    "https://cdn.jsdelivr.net/npm/x_ite@16.9.0/dist/x_ite.min.js"
                )
                self.css_source = ""
            case _:
                raise ValueError(
                    f"Unknown X3D implementation {implementation}, pick one of X3DOM or X_ITE."
                )
        self.x3d_implementation = implementation

    # see https://doc.x3dom.org/tutorials/animationInteraction/viewpoint/index.html
    # for how to add buttons for viewpoints

    def _repr_html_X3DOM(self):
        root = ET.fromstring(self.XML())
        html = f"""<!DOCTYPE html>
<html>
  <head>
    <meta http-equiv="X-UA-Compatible" content="IE=edge"/>
     <script type='text/javascript' src='{self.js_source}'> </script>
     <link rel='stylesheet' type='text/css' href='{self.css_source}'>
  </head>
  <body>
    <x3d width='{self.dimension_px[0]}px' height='{self.dimension_px[1]}px'>
      {_x3d_xml_to_html(self.XML())}
    </x3d>
    """
        for vp in root.findall('Viewpoint'):
            description = vp.get('description')
            html += f'<button onclick="document.querySelector(\'Viewpoint[description=\\\'{description}\\\']\').setAttribute(\'set_bind\',\'true\');">{description}</button>\n'
        html +="""
  </body>
</html>
"""
        return html

    def _repr_html_X_ITE(self) -> str:
        html = f"""<!DOCTYPE html>
<html>

<head>
    <meta charset="utf-8" />
    <script type='text/javascript' src="{self.js_source}"></script>
    <style>
        x3d-canvas {{
            width: {self.dimension_px[0]}px;
            height: {self.dimension_px[1]}px;
        }}
    </style>
</head>

<body>
    <x3d-canvas contentScale="auto" update="auto">
        {_x3d_xml_to_html(self.embed_in_X3D().XML())}
        </x3d-canvas>
</body>
</html>
"""
        return html

    def _repr_html_(self) -> str:
        """Return the HTML representation of the scene.

        The result value is the same as ``HTML()`` and is used by
        the Jupyter notebook to display the scene.
        """
        return getattr(self, f"_repr_html_{self.x3d_implementation}")()

    def HTML(self) -> str:
        """Return the HTML representation of the scene.

        The result is embedded in a full HTML page with the appropriate header
        and script tags for the X3D implementation that is used.

        Returns
        -------
        html : str
            HTML representation of the scene.
        """
        return self._repr_html_()

    def write_html_archive(self, base_name: str, format: str, *args, **kwargs) -> None:
        """Write to an HTML archive with local copies of js and css requirements.

        This zip file can be shared with others and opened in a web browser.
        In particular, it can be used for journal submission for journals
        that accept interactive js-based content such as ApJ or AJ.

        Parameters
        ----------
        base_name : str
            Name of the file to create, including the path,
            minus any format-specific extension.

        format : {"zip", "tar", "gztar", "bztar", "xztar"}
            The archive format, see `shutil.make_archive` for details.

        args : tuple
            Other arguments are passed to `shutil.make_archive`.

        kwargs : dict, optional
            Other keyword arguments are passed to `shutil.make_archive`
        """
        with tempfile.TemporaryDirectory() as tmpdirname:
            for f in (self.js_source, self.css_source):
                if f:  # for X_ITE css_source is empty because it it is not needed
                    urllib.request.urlretrieve(
                        f, os.path.join(tmpdirname, os.path.basename(f))
                    )
                old_js = self.js_source
                old_css = self.css_source
            try:
                self.js_source = os.path.basename(self.js_source)
                self.css_source = os.path.basename(self.css_source)
                with open(os.path.join(tmpdirname, "figure.html"), "w") as f:
                    f.write(self._repr_html_())
            finally:
                self.js_source = old_js
                self.css_source = old_css
            make_archive(base_name, format, root_dir=tmpdirname, *args, **kwargs)


def empty_scene(func):
    @wraps(func)
    def with_scene(*args, **kwargs):
        if 'scene' not in kwargs or kwargs['scene'] is None:
            kwargs['scene'] = Scene(children=[])
        return func(*args, **kwargs)
    return with_scene


def _diffuse_material(display):
    return x3d.Material(
        diffuseColor=[float(a) for a in display["color"]],
        transparency=float(1 - display.get("opacity", 1.0)),
    )


def _format_points(xyz):
    # Need to use float() to convert to Python float.
    # Otherwise numpy >= 2.0 will print as "np.float64(1.234)" in the XML
    return [
        tuple(float(a) for a in np.round(p, conf.xyz_precision + 3))
        for p in xyz * scale_factor
    ]


@empty_scene
def indexed_triangle_set(xyz, index, display, *, scene):
    '''Plot a set of triangles.

    Parameters
    ----------
    xyz : np.array
        Euclidean coordinates of nodes
    index : np.array
        index of nodes for each triangle
    display : dict of None
        Dictionary with display settings.
    scene : `marxs.visualization.x3d.Scene` object
        A scene that this object is added to.
        If `None`, a new scene will be created.

    Returns
    -------
    scene : `marxs.visualization.x3d.Scene` object
        Scene with object added.
    '''
    scene.children.append(x3d.Shape(appearance=x3d.Appearance(material=_diffuse_material(display)),
                     geometry=x3d.IndexedTriangleSet(coord=x3d.Coordinate(point=_format_points(xyz)),
                                                     index=[int(i) for i in index.reshape(-1, 3).flatten()],
                                                     solid=False, colorPerVertex=False)))
    return scene


@empty_scene
@format_doc(doc_plot)
def surface(obj, display, *, scene):
    '''Plot a parametric surface.

    The parameter boundaries are taken from the ``coo1`` and ``coo2`` in the
    display dictionary. The plotting routine is generic. It calls the
    ``parametric_surface()`` method of the object that is plotted; see there
    for a detailed description of parameters.
    '''
    xyz = obj.geometry.parametric_surface(display.get('coo1', None),
                                          display.get('coo2', None),
                                          display)
    xyz = mutils.h2e(xyz)
    # number of faces. "-1" because last row just closes last face, but does not start a new one.
    # Each face has 4 vertices
    # [0, 2, 3, 1] is simply the right order to go around the polygon
    ind = np.arange(xyz.shape[0] * xyz.shape[1], dtype=int).reshape(xyz.shape[0], xyz.shape[1])
    coordIndex = np.stack([ind[:-1, :-1].flatten(),
                           ind[:-1, 1:].flatten(),
                           ind[1:, 1:].flatten(),
                           ind[1:, :-1].flatten(),
                            - np.ones((ind.shape[0] - 1) * (ind.shape[1] - 1),
                                      dtype=int)]).T
    # Explicitly convert to Python int to avoid numpy printing as "np.int64(1)"
    coordIndex = [int(i) for i in coordIndex.flatten()]
    scene.children.append(x3d.Shape(appearance=x3d.Appearance(material=_diffuse_material(display)),
                                    geometry=x3d.IndexedFaceSet(coord=
                                        x3d.Coordinate(point=_format_points(xyz.reshape((-1, 3)))),
                                        coordIndex=list(coordIndex),
                                        solid=False, colorPerVertex=False)))
    return scene

@empty_scene
@format_doc(doc_plot)
def triangulation(obj, display, *, scene):
    '''Plot a plane, e.g. an aperture with an inner hole.'''
    xyz, index = obj.geometry.triangulate(display)
    return indexed_triangle_set(xyz, index, display, scene=scene)


@empty_scene
@format_doc(doc_plot)
def box(obj, display, *, scene):
    '''Plot a rectangular box for an object.

    By default, the box extends in x,y, and z direction. The display keyword
    "box-half" can be used to show only one half of the box, e.g. "+x" would
    show  the full extend in y and z direction, but only the lower half in
    x direction (such that rays coming from the +x direction are
    visible up to the interaction point).
    Use this for elements such as mirrors or detectors where
    photon interaction happens on the surface, not in the substrate.
    '''
    corners = utils.halfbox_corners(obj, display)
    shape = x3d.Shape(
        appearance=x3d.Appearance(material=_diffuse_material(display)),
        geometry=x3d.IndexedFaceSet(
            coord=x3d.Coordinate(point=_format_points(corners)),
            # This should be 6 lines with 5 entries each for readability
            # but I can't figure out how to switch off ruff for this bit.
            coordIndex=[
                0,
                2,
                3,
                1,
                -1,
                4,
                6,
                7,
                5,
                -1,
                0,
                4,
                6,
                2,
                -1,
                1,
                5,
                7,
                3,
                -1,
                0,
                4,
                5,
                1,
                -1,
                2,
                6,
                7,
                3,
                -1,
            ],
            solid=False,
            colorPerVertex=False,
        ),
    )
    scene.children.append(shape)
    return scene


@empty_scene
@format_doc(doc_plot)
def container(obj, display=None, *, scene=None):
    '''Recursively plot objects contained in a container.'''
    for e in obj.elements:
        scene = plot_object(e, display=None, scene=scene)
    return scene


@empty_scene
def plot_object(obj, display=None, *, scene=None, **kwargs) -> Scene | None:
    """Plot any marxs object with using X3D as a backend.

    This method will inspect the object that is passed in and select the
    correct plotting method for its shape. The object is added to the
    x3d scene specified in the ``scene``.


    Parameters
    ----------
    obj : `marxs.base.MarxsElement`
        The element that should be plotted.
    display : dict of None
        Dictionary with display settings. If this is ``None``, ``obj.display``
        is used. If that is also ``None`` then the objects is skipped.
    scene : `marxs.visualization.x3d.Scene` object
        A scene that this object is added to.
        If `None`, a new scene will be created.
    kwargs
        All other parameters will be passed on to the individual plotting
        method.

    Returns
    -------
    scene : `marxs.visualization.x3d.Scene` or None
        Scene with object added. If an error occurs, no object is added to the scene and
        in the input `scene` is returned.
    """
    out = utils.plot_object_general(plot_registry, obj, display, scene=scene, **kwargs)
    return out if out is not None else scene

@empty_scene
def plot_rays(
    data, scalar=None, *, scene=None, cmap=get_cmap("viridis"), normalize_kwargs={}
):
    """Plot lines for simulated rays.

    Parameters
    ----------
    data : np.array of shape(n, N, 3)
        where n is the number of rays, N the number of positions per ray and
        the last dimension is the (x,y,z) of an Euclidean position vector.
    scalar : None or nd.array of shape (n,) or (n, N)
        Scalar quantity that is used to color the rays.
    scene : `marxs.visualization.x3d.Scene` object
        A scene that rays are added to.
        If `None`, a new scene will be created.
    cmap : matplotlib colormap
        Colormap to use for mapping the scalar quantity to colors.
    normalize_kwargs : dict
        Keyword arguments for the normalization of the scalar quantity
        see `matplotlib.colors.Normalize` for accepted keywords.

    Returns
    -------
    scene : `marxs.visualization.x3d.Scene` object
        Scene with object added.
    """
    # The number of points per line
    N = data.shape[1]
    # number of lines
    n = data.shape[0]

    if scalar is None:
        # Color all rays the same
        scalar = np.ones(n)
    elif scalar.shape == (n, ):
        pass
    elif scalar.shape == (n, N):
        warn('Color Per Vertex does not yet work in the X3D library used. Using only color for first node in each ray.')
        scalar = scalar[0, :]
    else:
        raise ValueError('Scalar quantity for each point must have shape ({0},) or ({0}, {1})'.format(n, N))

    scalar = Normalize(**normalize_kwargs)(scalar)
    scalarset = set(scalar)
    # If scalar is a float quantity it makes smaller X3D file to bin and have e.g. no more than 100 colors.
    # Not hard to implement, but punt for now since I don't know if that optimization is needed in
    # practice.
    for s in scalarset:
        color = cmap(s)
        color = tuple(np.round(color, conf.color_precision))
        # color is RGBA, but I have not figured out the alpha in X3D, so just drop that
        # and use RGB
        # Also, round to two digits to reduce X3D filesize
        # color = x3d.Color(tuple(np.round(color[:3], 2)))
        ind = scalar == s

        lines = x3d.Shape(
            appearance=x3d.Appearance(
                material=x3d.Material(emissiveColor=[float(a) for a in color[:3]])
            ),
            geometry=x3d.LineSet(
                vertexCount=[N] * ind.sum(),
                # Rounding to two post-comma digits (i.e. 0.1 mm in MARXS default units)
                # to keep file size down
                coord=x3d.Coordinate(point=_format_points(data[ind, :].reshape(-1, 3))),
            ),
        )
        scene.children.append(lines)
    return scene


def labelled_arrow(
    rotation: tuple[float, float, float, float],
    text: str,
    diffusive_color: tuple[float, float, float],
    emissive_color: tuple[float, float, float],
) -> x3d.Group:
    """Create an arrow with a label in X3D

    Parameters
    ----------
    rotation : tuple
        Rotation of the arrow in the form (x, y, z, angle)
    text : str
        Text to display
    diffusive_color : tuple
        Color of the arrow and label if illuminated
    emissive_color : tuple
        Color of the arrow and label in the dark

    Returns
    -------
    rotated_arrow : x3d.Group
        Arrow with label as an X3D group
    """
    arrow_material = x3d.Material(
        diffuseColor=diffusive_color, emissiveColor=emissive_color
    )
    arrow_appearance = x3d.Appearance(material=arrow_material)
    cylinder = x3d.Cylinder(radius=0.025, top=False)
    cylinder_shape = x3d.Shape(geometry=cylinder, appearance=arrow_appearance)
    cylinder_trans = x3d.Transform(
        translation=(0, 0.5, 0), scale=(0.5, 0.5, 0.5), children=[cylinder_shape]
    )
    cone = x3d.Cone(bottomRadius=0.05, height=0.1)
    cone_shape = x3d.Shape(geometry=cone, appearance=arrow_appearance)
    cone_trans = x3d.Transform(translation=(0, 1, 0), children=[cone_shape])
    arrow = x3d.Group(children=[cylinder_trans, cone_trans])

    # Some of this could be pulled out, but it seems like a sensible default
    font_style = x3d.FontStyle(family="SANS", justify=["MIDDLE", "MIDDLE"], size=0.2)

    bill_shape = x3d.Shape(
        appearance=arrow_appearance,
        geometry=x3d.Text(string=text, fontStyle=font_style),
    )
    label = x3d.Billboard(children=[bill_shape])
    label_trans = x3d.Transform(
        translation=(0, 1.15, 0),
        rotation=(rotation[0], rotation[1], rotation[2], -rotation[3]),
        children=[label],
    )

    arrow_and_label = x3d.Group(children=[arrow, label_trans])
    rotated_arrow = x3d.Transform(rotation=rotation, children=[arrow_and_label])
    return rotated_arrow


@empty_scene
def coord_system(
    obj,
    display: dict,
    *,
    scene: x3d.Scene,
) -> x3d.Scene:
    """Add a coordinate system to the X3D scene

    The coordinate system is transformed to be always seen in one spot
    in the display and to rotate with the objects (like a "head-up" display).

    Parameters
    ----------
    obj : `marxs.base.MarxsElement`
        The element that should be plotted.
    display : dict or None
        Dictionary with display settings.
    scene : x3d.Scene
        X3D scene to add the coordinate system to

    Returns
    -------
    scene : `marxs.visualization.x3d.Scene` object
        Scene with object added.
    """
    rotation = {
        "x": (0, 0, 1, -np.pi / 2),
        "y": (0, 0, 1, 0),
        "z": (1, 0, 0, np.pi / 2),
    }

    arrows = [
        labelled_arrow(
            rotation[axis],
            f"+{axis.upper()}",
            display["arrow_color"][axis],
            tuple(float(color) for color in np.array(display["arrow_color"][axis]) / 3),
        )
        for axis in "xyz"
    ]

    scene.children.append(
        x3d.ProximitySensor(DEF="HereIAm", size=(100000, 100000, 100000))
    )

    layer2 = x3d.Transform(DEF="layer2", children=arrows)
    pushback = x3d.Transform(
        translation=display["position"],
        scale=(
            display["scale"],
            display["scale"],
            display["scale"],
        ),
        children=[layer2],
    )
    hud = x3d.Transform(DEF="HUD", children=[pushback])
    scene.children.append(hud)

    src = x3d.Script(
        DEF="InvertRotationScript",
        # type="model/x3d+xml",
        sourceCode="""
        ecmascript:
        function invert_rotation (value, time)
        {
          inverted_rotation = new SFRotation (value[0], value[1], value[2], -value[3]);
        }
        """,
    )
    src.field = [
        x3d.field(accessType="inputOnly", name="invert_rotation", type="SFRotation"),
        x3d.field(accessType="outputOnly", name="inverted_rotation", type="SFRotation"),
    ]

    scene.children.append(src)
    scene.children.append(
        x3d.ROUTE(
            fromNode="HereIAm",
            fromField="orientation_changed",
            toNode="HUD",
            toField="rotation",
        )
    )
    scene.children.append(
        x3d.ROUTE(
            fromNode="HereIAm",
            fromField="position_changed",
            toNode="HUD",
            toField="translation",
        )
    )
    scene.children.append(
        x3d.ROUTE(
            fromNode="HereIAm",
            fromField="orientation_changed",
            toNode="InvertRotationScript",
            toField="invert_rotation",
        )
    )
    scene.children.append(
        x3d.ROUTE(
            fromNode="InvertRotationScript",
            fromField="inverted_rotation",
            toNode="layer2",
            toField="rotation",
        )
    )
    return scene


plot_registry = {
    "triangulation": triangulation,
    "box": box,
    "container": container,
    "surface": surface,
    "HUD_coordinate_system": coord_system,
}