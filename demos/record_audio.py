"""Pull the right trigger to start, pause, or resume. Press B to save."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from xarp.express import AsyncXR
from xarp.remote import ResponseException
from xarp.server import make_qrcode_image, run


async def app(xr: AsyncXR, query_params: dict[str, str]) -> None:
    await xr.write("Right trigger: start, pause, resume. B: save. Up to 10 sec per take.", "Microphone")
    trigger_held = False
    b_held = False
    stream = xr.sense(controllers=True)
    try:
        async for frame in stream:
            right = frame["controllers"].right
            if right is None:
                continue

            # Different press and release thresholds prevent jitter from toggling the mic.
            trigger = right.trigger > 0.2 if trigger_held else right.trigger >= 0.8
            b = right.buttons.secondary
            pulled = trigger and not trigger_held
            save = b and not b_held
            trigger_held, b_held = trigger, b
            try:
                if save:
                    wav = await xr.stop_recording()
                    with NamedTemporaryFile(
                        mode="wb", dir=Path.cwd(), prefix="quest-recording-", suffix=".wav", delete=False
                    ) as output:
                        output.write(wav)
                    print(f"Saved {output.name}")
                    await xr.write("Saved to computer. Pull the right trigger for another take.", "Microphone")
                elif pulled:
                    await xr.toggle_recording()
            except ResponseException as error:
                print(error)
                await xr.write(str(error).splitlines()[0].split("Exception: ")[-1], "Microphone")
    finally:
        await stream.aclose()


if __name__ == "__main__":
    make_qrcode_image()
    run(app)
