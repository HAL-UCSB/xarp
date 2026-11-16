import io
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from xarp.commands import Bundle, ResponseMode, SingleResponse
from xarp.commands.sensing import RecordAudioCommand
from xarp.express import AsyncXR
from xarp.data_models import Controllers
from demos.record_audio import app


class TestRecordAudio(unittest.IsolatedAsyncioTestCase):
    async def test_controller_demo_saves_multiple_takes(self):
        async def sense(**options):
            self.assertEqual(options, {"controllers": True})
            for trigger, b in (
                (1, False), (1, False), (0, False), (1, False),
                (0, False), (1, False), (0, True), (0, True),
                (1, False), (0, True),
            ):
                yield {"controllers": Controllers.model_validate({"right": {
                    "pose": {}, "trigger": trigger, "buttons": {"secondary": b},
                }})}

        xr = AsyncMock(spec=AsyncXR)
        xr.sense = sense
        xr.stop_recording.side_effect = [b"first take", b"second take"]
        with TemporaryDirectory() as folder, patch("demos.record_audio.Path.cwd", return_value=Path(folder)):
            await app(xr, {})
            self.assertCountEqual(
                [file.read_bytes() for file in Path(folder).glob("quest-recording-*.wav")],
                [b"first take", b"second take"],
            )

        self.assertEqual([call[0] for call in xr.mock_calls if call[0] != "write"], [
            "toggle_recording", "toggle_recording", "toggle_recording", "stop_recording",
            "toggle_recording", "stop_recording",
        ])

    async def test_manual_recording_commands(self):
        actions = []
        wav = b"RIFF" + bytes(4) + b"WAVE" + bytes(32)

        class Remote:
            async def execute(self, bundle: Bundle) -> SingleResponse:
                command, = bundle.cmds
                actions.append(command.model_dump())
                value = wav if command.action == "stop" else None
                return SingleResponse(xid=1, value=bundle.validate_response_value([value]))

        xr = AsyncXR(Remote())
        self.assertIsNone(await xr.start_recording())
        self.assertIsNone(await xr.pause_recording())
        self.assertIsNone(await xr.resume_recording())
        self.assertIsNone(await xr.toggle_recording())
        self.assertEqual(await xr.stop_recording(), wav)
        self.assertEqual(actions, [
            {"cmd": "record_audio", "action": action}
            for action in ("start", "pause", "resume", "toggle", "stop")
        ])

    async def test_recording_round_trip(self):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as clip:
            clip.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            clip.writeframes(bytes(96000))
        wav = buffer.getvalue()

        class Remote:
            async def execute(remote, bundle: Bundle) -> SingleResponse:
                self.assertEqual(bundle.mode, ResponseMode.SINGLE)
                self.assertEqual(bundle.model_dump()["cmds"], [{"cmd": "record_audio", "seconds": 1}])
                return SingleResponse(xid=1, value=bundle.validate_response_value([wav]))

        self.assertEqual(await AsyncXR(Remote()).record_audio(seconds=1), wav)

    def test_rejects_invalid_duration_and_response(self):
        for seconds in (0, 11, 1.5, True):
            with self.subTest(seconds=seconds), self.assertRaises(ValidationError):
                RecordAudioCommand(seconds=seconds)
        with self.assertRaises(ValueError):
            RecordAudioCommand().validate_response_value(b"invalid")
