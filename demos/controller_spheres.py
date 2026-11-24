"""Verify Quest controller inputs with one sphere per hand.

Hold an input and watch the sphere for that controller:
- Index trigger grows the sphere.
- Grip squeeze flattens it vertically.
- X is red, Y is yellow, A is green, and B is blue.
- Holding both face buttons on either controller turns its sphere white.
- The thumbstick offsets the sphere horizontally and vertically in world space.
- Clicking the thumbstick turns that sphere cyan.
- The left Menu button turns the left sphere magenta.

Each sphere floats just above its tracked controller and is gray at rest.
"""

from xarp import colors
from xarp.entities import DefaultAssets, Element
from xarp.express import SyncXR
from xarp.server import make_qrcode_image, run
from xarp.spatial import Vector3


def app(xr: SyncXR, *args, **kwargs) -> None:
    xr.destroy_element(all_elements=True)
    # The indicators sit at the grip, where the user's real hands can cover them.
    left = Element(key="controller_input_left", asset=DefaultAssets.sphere(), occlusion=False)
    right = Element(key="controller_input_right", asset=DefaultAssets.sphere(), occlusion=False)

    stream = xr.sense(controllers=True)
    last_tracking = None
    try:
        for frame in stream:
            controllers = frame["controllers"]
            tracking = (controllers.left is not None, controllers.right is not None)
            if tracking != last_tracking:
                print(f"Controller poses available: left={tracking[0]}, right={tracking[1]}", flush=True)
                last_tracking = tracking
            for state, sphere, primary_color, secondary_color in (
                (controllers.left, left, colors.RED, colors.YELLOW),
                (controllers.right, right, colors.GREEN, colors.BLUE),
            ):
                sphere.active = state is not None
                if state is None:
                    continue

                stick_x, stick_y = state.thumbstick
                sphere.transform.position = state.pose.position + Vector3(stick_x * 0.2, 0.12 + stick_y * 0.2, 0)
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
