"""Pull the right trigger to start, pause, or resume. B saves and A replays."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from xarp.express import AsyncXR
from xarp.remote import ResponseException
from xarp.server import make_qrcode_image, run
from xarp.entities import Element, Asset, MIMEType


async def app(xr: AsyncXR, query_params: dict[str, str]) -> None:
    await xr.write("Right trigger: start, pause, resume. B: save. A: replay last take.", "Microphone")
    trigger_held = False
    b_held = False
    a_held = False
    last_wav = None
    stream = xr.sense(controllers=True)
    try:
        async for frame in stream:
            right = frame["controllers"].right
            if right is None:
                continue

            # Different press and release thresholds prevent jitter from toggling the mic.
            trigger = right.trigger > 0.2 if trigger_held else right.trigger >= 0.8
            b = right.buttons.secondary
            a = right.buttons.primary
            pulled = trigger and not trigger_held
            save = b and not b_held
            replay = a and not a_held
            trigger_held, b_held, a_held = trigger, b, a
            try:
                if save:
                    wav = await xr.stop_recording()
                    with NamedTemporaryFile(
                        mode="wb", dir=Path.cwd(), prefix="quest-recording-", suffix=".wav", delete=False
                    ) as output:
                        output.write(wav)
                    last_wav = wav
                    print(f"Saved {output.name}")
                    await xr.write("Saved. Press A to replay or pull the trigger for another take.", "Microphone")
                elif pulled:
                    await xr.toggle_recording()
                elif replay:
                    if last_wav is None:
                        await xr.write("Save a take with B first.", "Microphone")
                    else:
                        await xr.update(Element(
                            key="recording_playback", asset=Asset(mime_type=MIMEType.WAV, raw=last_wav)
                        ))
            except ResponseException as error:
                print(error)
                await xr.write(str(error).splitlines()[0].split("Exception: ")[-1], "Microphone")
    finally:
        await stream.aclose()


if __name__ == "__main__":
    make_qrcode_image()
    run(app)
