"""Use localdive the way other programs and the bar do. run.py starts this file as its own process.

Usage: python drivers.py config|api|mcp|bar|spoken JSON
The last line of output is one JSON object with the answer. The bar and the spoken test write
events to a file instead.
"""

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def write_config(wish: dict[str, Any]) -> None:
    """Save the preset with the wanted changes as the user's configuration."""
    from localdive.config import profile_config, save_config

    config = profile_config(wish["preset"])
    for key, value in wish["changes"].items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key].update(value)
        else:
            config[key] = value
    print(json.dumps({"path": str(save_config(config)), "config": config}, default=str))


def through_api(wish: dict[str, Any]) -> None:
    from localdive import api
    from localdive.config import load_config

    api.configure(load_config())
    if wish["call"]:
        name, arguments = wish["call"]
        result = getattr(api, name)(**arguments)
    else:
        result = api.run_task(wish["say"], mode=wish["mode"])
    print(json.dumps(result, default=str))


def through_mcp(wish: dict[str, Any]) -> None:
    """Start the real server on stdio and call it like an MCP client."""
    from mcp import ClientSession, StdioServerParameters, types
    from mcp.client.stdio import stdio_client

    asked: list[str] = []

    async def answer(context: Any, request: Any) -> types.ElicitResult:
        asked.append(request.message)
        if wish["approve"]:
            return types.ElicitResult(action="accept", content={"approved": True})
        return types.ElicitResult(action="decline")

    async def call() -> dict[str, Any]:
        import os

        server = StdioServerParameters(
            command=sys.executable, args=["-m", "localdive", "mcp"], env=dict(os.environ)
        )
        async with (
            stdio_client(server) as (read, write),
            ClientSession(read, write, elicitation_callback=answer) as session,
        ):
            await session.initialize()
            if wish["call"]:
                name, arguments = wish["call"]
            else:
                name, arguments = "run_task", {"goal": wish["say"], "mode": wish["mode"]}
            result = await session.call_tool(name, arguments)
            texts = [part.text for part in result.content if hasattr(part, "text")]
            try:
                return dict(json.loads(texts[0]))
            except (IndexError, ValueError):
                return {"ok": False, "error": " ".join(texts) or "empty reply"}

    print(json.dumps({**asyncio.run(call()), "asked": len(asked)}))


def record_session(log: Path) -> Callable[..., None]:
    """Write every event of the next session to log. Returns the function that adds a line."""
    from localdive.session import duplex

    lock = threading.Lock()
    started = time.monotonic()

    def note(kind: str, **data: Any) -> None:
        with lock, log.open("a", encoding="utf-8") as stream:
            row = {"at": round(time.monotonic() - started, 2), "type": kind, "data": data}
            stream.write(json.dumps(row, default=str) + "\n")

    create = duplex.create_local_session

    def create_and_listen(*args: Any, **kwargs: Any) -> Any:
        session = create(*args, **kwargs)
        events = session.bus.subscribe()

        def follow() -> None:
            while True:
                event = events.get()
                if event.type != "input_audio.level":
                    note(event.type, **event.data)

        threading.Thread(target=follow, daemon=True).start()
        return session

    duplex.create_local_session = create_and_listen
    return note


def through_bar(wish: dict[str, Any]) -> None:
    """Run the real `localdive up` and note its session events, the input focus and its buttons."""
    from PySide6.QtCore import QObject, QTimer
    from PySide6.QtWidgets import (
        QAbstractButton,
        QApplication,
        QLineEdit,
        QPlainTextEdit,
        QTextEdit,
    )

    from localdive.overlay import app as overlay_app

    note = record_session(Path(wish["events"]))

    class Watch(QObject):
        def __init__(self) -> None:
            super().__init__()
            self.focused: bool | None = None
            self.buttons: list[Any] = []
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.look)
            self.timer.start(100)

        def look(self) -> None:
            widget = QApplication.focusWidget()
            focused = isinstance(widget, QLineEdit | QTextEdit | QPlainTextEdit)
            if focused != self.focused:
                self.focused = focused
                note("bar.focus", focused=focused)
            buttons = []
            for button in QApplication.allWidgets():
                if isinstance(button, QAbstractButton) and button.isVisible() and button.text():
                    scale = 1.0 if sys.platform == "darwin" else button.devicePixelRatioF()
                    middle = button.mapToGlobal(button.rect().center())
                    origin = button.screen().geometry().topLeft()
                    place = origin + (middle - origin) * scale
                    buttons.append([button.text(), place.x(), place.y()])
            if buttons != self.buttons:
                self.buttons = buttons
                note("bar.buttons", buttons=buttons)

    start = overlay_app.OverlayApp.start

    def start_and_watch(self: Any) -> None:
        start(self)
        self._desktop_test_watch = Watch()
        note("bar.started")

    overlay_app.OverlayApp.start = start_and_watch

    from localdive.cli import app

    app(["up", "--listen", "off", "--no-voice"])


def through_talk_key(wish: dict[str, Any]) -> None:
    """Run the real bar, session and talk key. Only the microphone and the models are fakes.

    wish["listen"] is the listen mode. With "always" the microphone is quiet until the file
    wish["speak"] exists, then delivers one second of speech and is quiet again.
    """
    import numpy as np

    from localdive import api, hotkeys, report
    from localdive.config import profile_config
    from localdive.overlay.app import run_up
    from localdive.voice import listener
    from localdive.voice.audio import BLOCK, SAMPLE_RATE
    from localdive.voice.setup import VoiceSetup

    always = wish["listen"] == "always"

    class Microphone:
        """Delivers sound at the pace of a real device."""

        def __init__(self, on_block: Callable[[Any], None], device: object = None) -> None:
            self._on_block = on_block
            self._closed = threading.Event()
            self._speech = round(SAMPLE_RATE / BLOCK)  # One second, in blocks.

        def open(self) -> None:
            self._closed = threading.Event()
            threading.Thread(target=self._run, args=(self._closed,), daemon=True).start()

        def close(self) -> None:
            self._closed.set()

        def _run(self, closed: threading.Event) -> None:
            while not closed.wait(BLOCK / SAMPLE_RATE):
                self._on_block(np.full(BLOCK, self._level(), np.float32))

        def _level(self) -> float:
            if not always:
                return 0.1
            if self._speech and Path(wish["speak"]).exists():
                self._speech -= 1
                return 0.1
            # Faint noise, because digital silence is reported as a broken microphone.
            return 1e-4

    class Utterance:
        def feed(self, samples: Any) -> str:
            return ""

        def text(self) -> str:
            return str(wish["say"])

    class Recognizer:
        def begin(self) -> Utterance:
            return Utterance()

    class Detector:
        """Tells loud from faint. With push to talk every block is loud."""

        def is_speech(self, block: Any) -> bool:
            return bool(np.abs(block).max() > 0.01)

        def reset(self) -> None: ...

    class Voice(VoiceSetup):
        def missing(self, parts: Any = (), *, wake: bool = True) -> list[Any]:
            return []

        def _load_recognizer(self) -> Any:
            return Recognizer(), Detector()

    listener.Microphone = Microphone
    # The files of the user, such as the log of the last run, stay as they are.
    for module in (api, hotkeys, report):
        module.user_data_dir = lambda *_, **__: wish["home"]
    record_session(Path(wish["events"]))

    config = profile_config("balanced")
    config["brain"] = {}
    config["listen"]["mode"] = wish["listen"]
    config["reply"]["voice"] = False
    config["language"] = "en"
    # A plain object has none of the methods of a model, so a request that needs one fails.
    runtime = api.Runtime(config, decider=object(), grounder=object())
    runtime._voice = Voice(config)
    api.use_runtime(runtime)
    run_up(config)


if __name__ == "__main__":
    driver = {
        "config": write_config,
        "api": through_api,
        "mcp": through_mcp,
        "bar": through_bar,
        "spoken": through_talk_key,
    }[sys.argv[1]]
    driver(json.loads(sys.argv[2]))
