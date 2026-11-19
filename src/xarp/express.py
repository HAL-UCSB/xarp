"""High-level asynchronous and blocking interfaces to a remote XR client.

Applications normally receive :class:`AsyncXR` or :class:`SyncXR` from
:func:`xarp.server.run`; they do not construct these clients directly.
"""

import asyncio
import base64
import secrets
import socket
import threading
import time
import types
from collections.abc import Iterable
from io import BytesIO
from threading import Thread
from typing import Any, Iterator, AsyncGenerator, TypeAlias, TypeVar

import PIL.Image
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Response

from xarp.commands import Bundle, ResponseMode
from xarp.commands.entities import (
    ListAssetsCommand,
    DestroyElementCommand,
    DestroyAssetCommand,
    ListElementsCommand,
    CreateOrUpdateAssetsCommand,
    CreateOrUpdateElementCommand,
)
from xarp.commands.info import InfoCommand
from xarp.commands.sensing import (
    ImageCommand,
    EyeCommand,
    HeadCommand,
    HandsCommand,
    ControllersCommand,
    RecordAudioCommand,
    AudioControlCommand,
    DepthCommand,
    VirtualImageCommand,
)
from xarp.commands.ui import WriteCommand, SayCommand, ReadCommand, PassthroughCommand
from xarp.data_models import Controllers, DeviceInfo, Hands
from xarp.entities import ImageAsset, Asset, Element, GLBAsset, TextAsset, DefaultAssets
from xarp.remote import RemoteXRClient
from xarp.spatial import Pose, Transform, Vector3, Quaternion

#: One element or an iterable of elements accepted by scene mutation methods.
ElementBatch: TypeAlias = Element | Iterable[Element]
#: One asset key or an iterable of asset keys accepted by asset deletion methods.
AssetKeyBatch: TypeAlias = str | Iterable[str]
T = TypeVar("T")


def _ensure_iterable(item_or_iterable: T | Iterable[T], item_type: type[T]) -> list[T]:
    """Returns a non-empty list for APIs that accept one item or a batch."""
    if item_or_iterable is None:
        return None
    if isinstance(item_or_iterable, item_type):
        return [item_or_iterable]
    items = list(item_or_iterable)
    if not items:
        raise ValueError(f"{item_type.__name__} batch requires at least one item")
    return items


class AsyncXR:
    """Asynchronous interface for one connected XR client.

    Use this interface from an asynchronous application passed to
    :func:`xarp.server.run`. Operations are sent to the client over its active
    WebSocket session.

    Args:
        remote: Active transport for the connected XR client.
    """

    def __init__(self, remote: RemoteXRClient):
        self.remote = remote

    async def _execute_none(self, *cmds: Any) -> None:
        await self.remote.execute(Bundle(cmds=list(cmds), mode=ResponseMode.NONE))

    async def _execute_single(self, *cmds: Any) -> Any:
        resp = await self.remote.execute(Bundle(cmds=list(cmds), mode=ResponseMode.SINGLE))
        return resp.value[0] if len(cmds) == 1 else resp.value

    # ---- INFO ----

    async def info(self) -> DeviceInfo:
        """Returns remote system information.

        Returns:
            DeviceInfo describing runtime/device capabilities and configuration.
        """
        return await self._execute_single(InfoCommand())

    # ---- UI ----

    async def write(self, text: str, title: str | None = None, hide_after_seconds: int = 5) -> None:
        """Displays a text message.

        Args:
            text: Message content to display.
            title: Optional title displayed alongside the message.
            hide_after_seconds: Hide the panel after this many seconds.

        Returns:
            None.
        """
        await self._execute_none(WriteCommand(text=text, title=title, hide_after_seconds=hide_after_seconds))

    async def say(self, text: str) -> None:
        """Plays synthesized speech for a text. Resolves when speech playback completes.

        Args:
            text: Message content to display and speak.

        Returns:
            None.
        """
        await self.remote.execute(
            Bundle(cmds=[SayCommand(text=text)], mode=ResponseMode.SINGLE)
        )

    async def read(self) -> str:
        """Prompts the user for text input and returns it.

        Returns:
            The user's entered text.
        """
        return await self._execute_single(ReadCommand())

    async def passthrough(self, transparency: float) -> None:
        """Sets passthrough transparency.

        Args:
            transparency: Ranges from 0.0 to 1.0. 0.0 is fully virtual, 1.0 is full passthrough.

        Returns:
            None.
        """
        await self._execute_none(PassthroughCommand(transparency=transparency))

    # ---- SENSING (SINGLE) ----

    async def record_audio(self, seconds: int = 5) -> bytes:
        """Record 1–10 whole seconds from the connected headset as PCM WAV bytes."""
        return await self._execute_single(RecordAudioCommand(seconds=seconds))

    async def start_recording(self) -> None:
        """Start a microphone take with up to 10 seconds of captured audio."""
        await self._execute_single(AudioControlCommand(action="start"))

    async def toggle_recording(self) -> None:
        """Start, pause, or resume based on the headset's current state."""
        await self._execute_single(AudioControlCommand(action="toggle"))

    async def pause_recording(self) -> None:
        """Pause the take and retain the audio captured so far."""
        await self._execute_single(AudioControlCommand(action="pause"))

    async def resume_recording(self) -> None:
        """Resume a paused take without adding silence for the pause."""
        await self._execute_single(AudioControlCommand(action="resume"))

    async def stop_recording(self) -> bytes:
        """Finish the take and return the captured PCM WAV bytes."""
        return await self._execute_single(AudioControlCommand(action="stop"))

    async def image(self) -> ImageAsset:
        """Captures one RGB image of the physical environment.

        Returns:
            ImageAsset containing an RGB image from the user's point of view.
        """
        return await self._execute_single(ImageCommand())

    async def virtual_image(self) -> ImageAsset:
        """Captures one RGBA image of the virtual environment.

        Returns:
            ImageAsset containing an RGBA render from the user's point of view.
        """
        return await self._execute_single(VirtualImageCommand())

    async def depth(self) -> ImageAsset:
        """Captures one depth frame of the physical environment.

        Returns:
            ImageAsset containing a depth image from the user's point of view.
        """
        return await self._execute_single(DepthCommand())

    async def eye(self) -> Pose:
        """Returns the pose of the main camera (camera extrinsics).

        Returns:
            Pose of the device's main camera, typically close to the user's eye pose.
        """
        return await self._execute_single(EyeCommand())

    async def head(self) -> Pose:
        """Returns the pose of the XR device (typically the user's head pose).

        Returns:
            Pose of the headset in the runtime coordinate frame.
        """
        return await self._execute_single(HeadCommand())

    async def hands(self) -> Hands:
        """Returns tracked hand joint poses.

        Returns:
            Hands payload. ``left`` and ``right`` are empty tuples when the
            corresponding hand is not currently tracked.
        """
        return await self._execute_single(HandsCommand())

    async def controllers(self) -> Controllers:
        """Return controller states. Requires a client with controller support.

        An untracked side is None. Tracked samples include the pose and
        current held button states.
        """
        return await self._execute_single(ControllersCommand())

    # ---- SENSING (STREAM) ----

    async def sense(
            self,
            *,
            image: bool = False,
            virtual_image: bool = False,
            depth: bool = False,
            eye: bool = False,
            head: bool = False,
            hands: bool = False,
            controllers: bool = False,
            rt: bool = True,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream selected sensing modalities continuously.

        Calling this method returns an async generator. If no modality is
        enabled, iteration completes without yielding a frame. When iteration
        is stopped early, call ``aclose()`` on the generator to promptly close
        the remote stream.

        Args:
            image: If True, include RGB physical-camera frames under key ``"image"``.
            virtual_image: If True, include RGBA virtual-render frames under key
                ``"virtual_image"``.
            depth: If True, include depth frames under key ``"depth"``.
            eye: If True, include camera pose under key ``"eye"``.
            head: If True, include headset pose under key ``"head"``.
            hands: If True, include hand-tracking payload under key ``"hands"``.
            controllers: If True, include controller states under key
                ``"controllers"``. Requires client controller support. Brief
                button presses between delivered samples may be missed.
            rt: If True, yields the latest available sample at read time (dropping
                intermediate frames). If False, yields samples sequentially even if
                delayed.

        Yields:
            Dictionaries mapping enabled modality keys to their corresponding values.

        Example:
            Close a stream explicitly when leaving the loop early::

                stream = xr.sense(head=True, hands=True)
                try:
                    async for frame in stream:
                        process(frame)
                        if finished():
                            break
                finally:
                    await stream.aclose()
        """
        keys: list[str] = []
        cmds: list[Any] = []

        if image:
            keys.append("image")
            cmds.append(ImageCommand())
        if virtual_image:
            keys.append("virtual_image")
            cmds.append(VirtualImageCommand())
        if depth:
            keys.append("depth")
            cmds.append(DepthCommand())
        if eye:
            keys.append("eye")
            cmds.append(EyeCommand())
        if head:
            keys.append("head")
            cmds.append(HeadCommand())
        if hands:
            keys.append("hands")
            cmds.append(HandsCommand())
        if controllers:
            keys.append("controllers")
            cmds.append(ControllersCommand())

        if not cmds:
            return

        stream = await self.remote.execute(Bundle(cmds=cmds, mode=ResponseMode.STREAM, rt=rt))
        try:
            async for item in stream:
                yield dict(zip(keys, item.value, strict=True))
        finally:
            await stream.aclose()

    # ---- ASSETS ----

    async def save(self, asset: Asset, alt_path: str = None) -> None:
        """Stores an asset on the XR device.

        Args:
            asset: Asset object to be stored on the device.
            alt_path: Optional alternative storage path on the device.

        Returns:
            None.

        Raises:
            ValueError: If the asset lacks a key, MIME type, or encoded data.
        """
        await self._execute_single(CreateOrUpdateAssetsCommand(assets=[asset], alt_path=alt_path))

    async def list_assets(self) -> list[str]:
        """Lists stored asset keys.

        Returns:
            List of asset identification keys stored on the device.
        """
        return await self._execute_single(ListAssetsCommand())

    async def destroy_asset(self, keys: AssetKeyBatch | None = None, all_assets: bool = False) -> None:
        """Deletes one asset, a batch of assets, or all assets.

        Args:
            keys: Asset key string or iterable of asset keys strings to delete. Required
                unless ``all_assets`` is True.
            all_assets: If True, deletes all stored assets. Do not provide
                ``keys`` when this is True.

        Returns:
            None.

        Raises:
            ValueError: If neither deletion target is supplied, both are
                supplied, or a key is empty.
        """
        _keys = _ensure_iterable(keys, str)
        await self._execute_single(DestroyAssetCommand(keys=_keys, all_assets=all_assets))

    async def update(self, element: ElementBatch) -> None:
        """Creates or updates (upsert) one or more remote elements.

        Args:
            element: Element or iterable of Elements holding the desired state of
                virtual entities on the client. Use ``xr.update(element)`` for a
                single element or ``xr.update([button, icon])`` for a batch.

        Returns:
            None.

        Raises:
            ValueError: If the batch is empty or an element has an empty key.
        """
        await self._execute_single(
            CreateOrUpdateElementCommand(elements=_ensure_iterable(element, Element))
        )

    async def list_elements(self) -> list[str]:
        """Lists existing elements, both active and inactive.

        Returns:
            List of element identification keys.
        """
        return await self._execute_single(ListElementsCommand())

    async def destroy_element(self, element: ElementBatch | None = None, all_elements: bool = False) -> None:
        """Destroys one element, a batch of elements, or all elements.

        Args:
            element: Element or iterable of Elements to destroy. Required unless
                ``all_elements`` is True.
            all_elements: If True, destroys all elements. Do not provide
                ``element`` when this is True.

        Returns:
            None.

        Raises:
            ValueError: If neither deletion target is supplied, both are
                supplied, or an element has an empty key.
        """
        keys = None
        if element is not None:
            elements = _ensure_iterable(element, Element)
            keys = [item.key for item in elements]

        await self._execute_single(
            DestroyElementCommand(
                keys=keys,
                all_elements=all_elements,
            )
        )


class AsyncGeneratorIterator(Iterator[dict[str, Any]]):
    """Blocking iterator backed by an async generator on another event loop.

    Instances are returned by :meth:`SyncXR.sense`. Call :meth:`close` when
    stopping iteration early so the remote sensing stream is released promptly.
    """

    def __init__(self, agen, loop: asyncio.AbstractEventLoop):
        self._agen = agen
        self._loop = loop
        self._done = False

    def __iter__(self) -> "AsyncGeneratorIterator":
        return self

    def __next__(self) -> dict[str, Any]:
        if self._done:
            raise StopIteration
        fut = asyncio.run_coroutine_threadsafe(self._agen.__anext__(), self._loop)
        try:
            return fut.result()
        except StopAsyncIteration:
            self._done = True
            raise StopIteration

    def close(self) -> None:
        """Close the underlying async generator and release its remote stream."""
        if self._done:
            return
        self._done = True
        asyncio.run_coroutine_threadsafe(self._agen.aclose(), self._loop).result()


class SyncXR(AsyncXR):
    """Blocking interface for one connected XR client.

    A synchronous application passed to :func:`xarp.server.run` receives an
    instance of this class. Its methods mirror :class:`AsyncXR` and block until
    the remote operation completes.

    Args:
        remote: Active transport for the connected XR client.
        loop: Event loop that owns the remote client.
        loop_thread: Thread running ``loop``.
    """

    def __init__(self, remote: RemoteXRClient, loop: asyncio.AbstractEventLoop, loop_thread: Thread):
        super().__init__(remote)
        self._loop = loop
        self._loop_thread = loop_thread

    def _sync(self, coro) -> Any:
        if threading.current_thread() is self._loop_thread:
            raise RuntimeError("SyncXR called from its event loop thread — this would deadlock")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result()

    # ---- INFO ----
    def info(self) -> DeviceInfo:
        return self._sync(super().info())

    # ---- UI ----
    def write(self, text: str, title: str | None = None, hide_after_seconds: int = 5) -> None:
        return self._sync(super().write(text=text, title=title, hide_after_seconds=hide_after_seconds))

    def say(self, text: str) -> None:
        return self._sync(super().say(text=text))

    def read(self) -> str:
        return self._sync(super().read())

    def passthrough(self, transparency: float) -> None:
        return self._sync(super().passthrough(transparency=transparency))

    # ---- SENSING (SINGLE) ----
    def record_audio(self, seconds: int = 5) -> bytes:
        """Record 1–10 whole seconds from the connected headset as PCM WAV bytes."""
        return self._sync(super().record_audio(seconds))

    def start_recording(self) -> None:
        self._sync(super().start_recording())

    def toggle_recording(self) -> None:
        self._sync(super().toggle_recording())

    def pause_recording(self) -> None:
        self._sync(super().pause_recording())

    def resume_recording(self) -> None:
        self._sync(super().resume_recording())

    def stop_recording(self) -> bytes:
        return self._sync(super().stop_recording())

    def image(self) -> ImageAsset:
        return self._sync(super().image())

    def virtual_image(self) -> ImageAsset:
        return self._sync(super().virtual_image())

    def depth(self) -> ImageAsset:
        return self._sync(super().depth())

    def eye(self) -> Pose:
        return self._sync(super().eye())

    def head(self) -> Pose:
        return self._sync(super().head())

    def hands(self) -> Hands:
        return self._sync(super().hands())

    def controllers(self) -> Controllers:
        return self._sync(super().controllers())

    # ---- SENSING (STREAM) ----
    def sense(
            self,
            *,
            image: bool = False,
            virtual_image: bool = False,
            depth: bool = False,
            eye: bool = False,
            head: bool = False,
            hands: bool = False,
            controllers: bool = False,
            rt: bool = True,
    ) -> AsyncGeneratorIterator:
        # super().sense(...) is an async generator function — calling it returns
        # the async generator directly (no coroutine wrapping needed).
        agen = super().sense(
            image=image,
            virtual_image=virtual_image,
            depth=depth,
            eye=eye,
            head=head,
            hands=hands,
            controllers=controllers,
            rt=rt,
        )
        return AsyncGeneratorIterator(agen, self._loop)

    # ---- ASSETS ----
    def save(self, asset: Asset, alt_path: str = None) -> None:
        return self._sync(super().save(asset, alt_path=alt_path))

    def list_assets(self) -> list[str]:
        return self._sync(super().list_assets())

    def destroy_asset(self, keys: AssetKeyBatch | None = None, all_assets: bool = False) -> None:
        return self._sync(super().destroy_asset(keys=keys, all_assets=all_assets))

    def update(self, element: ElementBatch) -> None:
        return self._sync(super().update(element))

    def list_elements(self) -> list[str]:
        return self._sync(super().list_elements())

    def destroy_element(self, element: ElementBatch | None = None, all_elements: bool = False) -> None:
        return self._sync(super().destroy_element(element=element, all_elements=all_elements))


def copy_public_methods_doc(from_class, to_class):
    for name, member in to_class.__dict__.items():
        if name.startswith("_"):
            continue
        if not isinstance(member, types.FunctionType):
            continue
        src = getattr(from_class, name, None)
        src_doc = getattr(src, "__doc__", None)
        if not src_doc:
            continue
        member.__doc__ = src_doc


copy_public_methods_doc(AsyncXR, SyncXR)


def serve_pil_image_ephemeral(
        img: PIL.Image.Image,
        *,
        ttl_seconds: int = 60,
        port: int = 0,  # 0 => choose an ephemeral free port
        path: str = "/image.png",
        fmt: str = "PNG",
) -> str:
    """Serve an image temporarily from a background HTTP server.

    The server binds to the machine's LAN address so an XR device on the same
    network can fetch the image. The returned URL contains an unguessable token,
    disables caching, and remains available until ``ttl_seconds`` elapses. The
    token is access control for a short-lived local resource; it does not provide
    transport encryption.

    Args:
        img: Pillow image to encode and serve.
        ttl_seconds: Lifetime of the server in seconds. Must be greater than zero.
        port: TCP port to bind. Use ``0`` to request an available ephemeral port.
        path: HTTP route for the encoded image. A leading slash is optional.
        fmt: Pillow output format. Known formats receive a matching HTTP content
            type; unknown formats use ``application/octet-stream``.

    Returns:
        LAN-accessible HTTP URL containing the temporary access token.

    Raises:
        ValueError: If ``ttl_seconds`` is not positive.
        OSError: If the LAN address cannot be determined or the server cannot bind.
        RuntimeError: If Uvicorn does not start within five seconds.
    """
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be > 0")

    buf = BytesIO()
    img.save(buf, format=fmt)
    payload = buf.getvalue()

    content_type = {
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "JPG": "image/jpeg",
        "WEBP": "image/webp",
        "GIF": "image/gif",
        "BMP": "image/bmp",
        "TIFF": "image/tiff",
    }.get(fmt.upper(), "application/octet-stream")

    token = secrets.token_urlsafe(16)
    served_path = path if path.startswith("/") else "/" + path

    app = FastAPI()

    @app.get(served_path)
    def get_image(t: str):
        if t != token:
            raise HTTPException(status_code=404, detail="Not found")
        return Response(
            content=payload,
            media_type=content_type,
            headers={"Cache-Control": "no-store"},
        )

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("8.8.8.8", 80))
        host = s.getsockname()[0]

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        lifespan="off",
    )
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    while time.time() < deadline:
        if getattr(server, "servers", None):
            break
        time.sleep(0.01)
    if not getattr(server, "servers", None):
        server.should_exit = True
        raise RuntimeError("Uvicorn server failed to start within 5 seconds")

    sockets = server.servers[0].sockets
    actual_port = sockets[0].getsockname()[1]

    timer = threading.Timer(ttl_seconds, lambda: setattr(server, "should_exit", True))
    timer.daemon = True
    timer.start()

    return f"http://{host}:{actual_port}{served_path}?t={token}"


"""
============================================================================ AGENTS
"""

agents_available = False
try:
    from fastmcp.utilities.types import Image as MCPImage

    agents_available = True
except ImportError:
    pass

if agents_available:

    def _asset_to_mcp_image(asset: ImageAsset) -> MCPImage:
        """Return an ImageAsset as MCP-native image content."""
        return MCPImage(data=asset.raw, format=asset.mime_type.split("/")[-1])


    def _make_element(
            key: str,
            asset,
            position: tuple[float, float, float],
            euler_angles: tuple[float, float, float],
            scale: tuple[float, float, float],
            color: tuple[float, float, float, float],
            occlusion: bool | None = None,
    ) -> Element:
        return Element(
            key=key,
            asset=asset,
            color=color,
            occlusion=occlusion,
            transform=Transform(
                position=Vector3.from_xyz(*position),
                rotation=Quaternion.from_euler_angles(*euler_angles),
                scale=Vector3.from_xyz(*scale),
            ),
        )


    class AsyncSimpleXR(AsyncXR):

        async def image(self) -> MCPImage:
            """Captures one RGB image of the physical environment from the user's point of view.

            Returns:
                An MCP image using the captured image's native encoded format.
            """
            return _asset_to_mcp_image(await super().image())

        async def virtual_image(self) -> MCPImage:
            """Captures one RGBA image of the virtual environment from the user's point of view.

            Returns:
                An MCP image using the captured image's native encoded format.
            """
            return _asset_to_mcp_image(await super().virtual_image())

        async def depth(self) -> MCPImage:
            """Captures one depth frame of the physical environment.

            Returns:
                An MCP image using the captured image's native encoded format.
            """
            return _asset_to_mcp_image(await super().depth())

        async def info(self) -> dict[str, Any]:
            return (await super().info()).model_dump()

        async def eye(self) -> dict[str, Any]:
            return (await super().eye()).model_dump()

        async def head(self) -> dict[str, Any]:
            return (await super().head()).model_dump()

        async def hands(self) -> dict[str, Any]:
            return (await super().hands()).model_dump()

        async def destroy_element(self, keys: list[str] | None = None, all_elements: bool = False) -> None:
            """Destroys elements by key, or all elements.

            Args:
                keys: Element key strings to delete. Required unless ``all_elements`` is True.
                all_elements: If True, deletes all elements. Do not provide ``keys`` when this is True.

            Returns:
                None.
            """
            await self._execute_single(
                DestroyElementCommand(
                    keys=keys,
                    all_elements=all_elements,
                )
            )

        async def create_or_update_glb(
                self,
                key: str,
                url: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a GLB-based element in the scene.

            If an element with the given key already exists, it is replaced.
            Otherwise, a new element is created and added.

            Args:
                key: Unique identifier for the element.
                url: URL to download the GLB asset from.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    url,
                    headers={"User-Agent": "python"},
                    timeout=10,
                    follow_redirects=True,
                )
                response.raise_for_status()
            element = _make_element(
                key=key,
                asset=GLBAsset(asset_key=f"asset_{key}", raw=response.content),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            )
            await self.update(element)

        async def create_or_update_label(
                self,
                key: str,
                text: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a text label element in the scene.

            Args:
                key: Unique identifier for the element.
                text: Text content of the label.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            await self.update(_make_element(
                key=key,
                asset=TextAsset.from_obj(text),
                position=position,
                euler_angles=euler_angles,
                scale=(1, 1, 1),
                color=color,
                occlusion=occlusion,
            ))

        async def create_or_update_cube(
                self,
                key: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a cube primitive element in the scene.

            Args:
                key: Unique identifier for the element.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            await self.update(_make_element(
                key=key,
                asset=DefaultAssets.cube(),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))

        async def create_or_update_sphere(
                self,
                key: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a sphere primitive element in the scene.

            Args:
                key: Unique identifier for the element.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            await self.update(_make_element(
                key=key,
                asset=DefaultAssets.sphere(),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))

        async def create_or_update_image(
                self,
                key: str,
                base_64: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update an image-based element in the scene.

            The image is decoded from a base64-encoded string and converted to
            an RGBA texture.

            Args:
                key: Unique identifier for the element.
                base_64: Base64-encoded image data.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            img = PIL.Image.open(BytesIO(base64.b64decode(base_64))).convert("RGBA")
            await self.update(_make_element(
                key=key,
                asset=ImageAsset.from_obj(img),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))


    class SyncSimpleXR(SyncXR):

        def info(self) -> dict[str, Any]:
            return super().info().model_dump()

        def eye(self) -> dict[str, tuple[float, float, float]]:
            return super().eye().model_dump()

        def head(self) -> dict[str, tuple[float, float, float]]:
            return super().head().model_dump()

        def hands(self) -> dict:
            return super().hands().model_dump()

        def destroy_element(self, keys: list[str] | None = None, all_elements: bool = False) -> None:
            """Destroys elements by key, or all elements.

            Args:
                keys: Element key strings to delete. Required unless ``all_elements`` is True.
                all_elements: If True, deletes all elements. Do not provide ``keys`` when this is True.

            Returns:
                None.
            """
            return self._sync(
                self._execute_single(
                    DestroyElementCommand(
                        keys=keys,
                        all_elements=all_elements,
                    )
                )
            )

        def create_or_update_glb(
                self,
                key: str,
                raw: bytes,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a GLB-based element in the scene.

            If an element with the given key already exists, it is replaced.
            Otherwise, a new element is created and added.

            Args:
                key: Unique identifier for the element.
                raw: Raw bytes of the GLB asset.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            self.update(_make_element(
                key=key,
                asset=GLBAsset(asset_key=f"asset_{key}", raw=raw),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))

        def create_or_update_label(
                self,
                key: str,
                text: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a text label element in the scene.

            Args:
                key: Unique identifier for the element.
                text: Text content of the label.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            self.update(_make_element(
                key=key,
                asset=TextAsset.from_obj(text),
                position=position,
                euler_angles=euler_angles,
                scale=(1, 1, 1),
                color=color,
                occlusion=occlusion,
            ))

        def create_or_update_cube(
                self,
                key: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a cube primitive element in the scene.

            Args:
                key: Unique identifier for the element.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            self.update(_make_element(
                key=key,
                asset=DefaultAssets.cube(),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))

        def create_or_update_sphere(
                self,
                key: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update a sphere primitive element in the scene.

            Args:
                key: Unique identifier for the element.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            self.update(_make_element(
                key=key,
                asset=DefaultAssets.sphere(),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))

        def create_or_update_image(
                self,
                key: str,
                base_64: str,
                position: tuple[float, float, float] = (0, 0, 0),
                euler_angles: tuple[float, float, float] = (0, 0, 0),
                scale: tuple[float, float, float] = (1, 1, 1),
                color: tuple[float, float, float, float] = (1, 1, 1, 1),
                occlusion: bool = True,
        ) -> None:
            """Create or update an image-based element in the scene.

            The image is decoded from a base64-encoded string and converted to
            an RGBA texture.

            Args:
                key: Unique identifier for the element.
                base_64: Base64-encoded image data.
                position: World-space position (x, y, z).
                euler_angles: Rotation expressed as Euler angles (roll, pitch, yaw),
                    in degrees.
                scale: Non-uniform scale factors (x, y, z).
                color: RGBA color multiplier with components in [0.0, 1.0].
                occlusion: If True, physical objects nearer to the viewer than the
                    element hide the part of it they are in front of. If False, the
                    element always draws on top of passthrough.

            Returns:
                None
            """
            img = PIL.Image.open(BytesIO(base64.b64decode(base_64))).convert("RGBA")
            self.update(_make_element(
                key=key,
                asset=ImageAsset.from_obj(img),
                position=position,
                euler_angles=euler_angles,
                scale=scale,
                color=color,
                occlusion=occlusion,
            ))
