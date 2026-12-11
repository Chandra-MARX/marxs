# Licensed under GPL version 3 - see LICENSE.rst
"""Markup for creating visualizations.

When creating visualizations, we usually want to show the optical elements
of the instrument and how the rays go through them. 
Sometimes, we also want to add additional markup, e.g. to show the coordinate
system, or add other labels. 

Usually, it is the easiest to manually use the options available in the
visualization backend. For elements are recurring in many different
instruments and for those it is useful to have objects build into marx to 
create them.
"""
from marxs.base.base import MarxsElement


__all__ = ["HUD_CoordinateSystem"]

class HUD_CoordinateSystem(MarxsElement):
    """A heads-up display showing the coordinate system.

    This is a simple example of a markup element that can be added to a
    visualization. It is not part of the instrument, but it is useful to
    show the coordinate system in the visualization.

    Parameters
    ----------
    scale : float, optional
        Scale of the coordinate system.
    relative_position : tuple of float, optional
        Vector to position the coordinate system in the view.
        This is relative to the camera position.
        The default will place it in the center of the view with one of the axis
        "touching" the observer.
    """

    def __init__(self, scale=1.0, relative_position=(0, 0, -1)):
        super().__init__()
        self.display = {'shape': 'HUD_coordinate_system',
                        'scale': scale,
                        'position': relative_position,
                        'arrow_color': {'x': (0.7, 0.1, 0.1),
                                  'y': (0.1, 0.6, 0.1),
                                  'z': (0.3, 0.3, 1.0)},
                        }