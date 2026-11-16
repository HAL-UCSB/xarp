"""Verify Quest controller inputs with one sphere per hand.

Hold an input and watch the sphere for that controller:
- Index trigger grows the sphere.
- Grip squeeze flattens it vertically.
- X is red, Y is yellow, A is green, and B is blue.
- Holding both face buttons on either controller turns its sphere white.
- The thumbstick offsets the sphere horizontally and vertically in world space.
- Clicking the thumbstick turns that sphere cyan.
- The left Menu button turns the left sphere magenta.

Each sphere follows its controller's tracked position and is gray at rest.
"""

from xarp import colors
from xarp.entities import DefaultAssets, Element
from xarp.express import SyncXR
from xarp.server import make_qrcode_image, run
from xarp.spatial import Vector3


def app(xr: SyncXR, *args, **kwargs) -> None:
    left = Element(key="controller_input_left", asset=DefaultAssets.sphere())
    right = Element(key="controller_input_right", asset=DefaultAssets.sphere())

    stream = xr.sense(controllers=True)
    try:
        for frame in stream:
            controllers = frame["controllers"]
            for state, sphere, primary_color, secondary_color in (
                (controllers.left, left, colors.RED, colors.YELLOW),
                (controllers.right, right, colors.GREEN, colors.BLUE),
            ):
                sphere.active = state is not None
                if state is None:
                    continue

                stick_x, stick_y = state.thumbstick
                sphere.transform.position = state.pose.position + Vector3(stick_x * 0.2, stick_y * 0.2, 0)
                size = 0.06 * (1 + state.trigger)
                sphere.transform.scale = Vector3(size, size * (1 - 0.6 * state.grip), size)

                primary, secondary = state.buttons.primary, state.buttons.secondary
                if state.buttons.menu:
                    sphere.color = colors.MAGENTA
                elif state.buttons.thumbstick_click:
                    sphere.color = colors.CYAN
                elif primary and secondary:
                    sphere.color = colors.WHITE
                elif primary:
                    sphere.color = primary_color
                elif secondary:
                    sphere.color = secondary_color
                else:
                    sphere.color = colors.GRAY

            xr.update([left, right])
    finally:
        stream.close()


if __name__ == "__main__":
    make_qrcode_image()
    run(app)
