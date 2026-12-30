"""Starts the drone monitor: the detector in the background and its page in a window of its own.

Double-click start_interface.bat, or run it from the repository folder with the virtual environment active:
    python interface/app.py
    python interface/app.py --source clips/IR_DRONE_128.mp4

The page comes from a small web server inside this program. It listens on 127.0.0.1 only, so no other computer
can reach it, and it needs no internet. When the window is closed, the program stops.
"""
import argparse
import asyncio
import ctypes
import os
import socket
import subprocess
import sys
import tempfile
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from engine import ROOT, Engine
from session import Session

VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}


def videos_in(source):
    """[(name, file or camera number), ...] for a folder, a file or a camera number."""
    if source.isdigit():
        return [(f"Camera {source}", int(source))]
    path = ROOT / source
    files = [path] if path.is_file() else sorted(f for f in path.glob("*") if f.suffix.lower() in VIDEO_TYPES)
    return [(f.stem, str(f)) for f in files]


def open_window(address):
    """The page in a window of its own, without an address bar (Edge or Chrome), or else in the usual browser."""
    if sys.platform == "win32":
        import winreg
        for browser in ("msedge.exe", "chrome.exe"):
            try:
                key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{browser}"
                program = winreg.QueryValue(winreg.HKEY_LOCAL_MACHINE, key)
                subprocess.Popen([program, f"--app={address}", "--start-maximized"])
                return
            except OSError:
                pass  # this browser is not installed
    webbrowser.open(address)


def full_speed():
    """Asks Windows to run this program at full speed ("HighQoS" in the help of SetProcessInformation). On battery,
    Windows can put a program that is not visible on the slow cores, and here the page lies in front of it."""
    if sys.platform == "win32":
        power_throttling = 4
        state = (ctypes.c_ulong * 3)(1, 1, 0)  # version 1, the setting "execution speed", and its throttling is off
        windows = ctypes.WinDLL("kernel32")
        windows.GetCurrentProcess.restype = ctypes.c_void_p
        windows.SetProcessInformation(ctypes.c_void_p(windows.GetCurrentProcess()), power_throttling, state, 12)


def make_app(engine, uploads, started, alone):
    """The web server. started() runs once it is ready, alone() when the last page has been gone for 5 seconds."""
    pages = set()  # one place for the newest message per open page

    def deliver(message):
        for place in pages:
            if place.full():
                place.get_nowait()  # a slow page misses a frame; it never holds up the detector
            place.put_nowait(message)

    @asynccontextmanager
    async def life(app):
        loop = asyncio.get_running_loop()
        engine.send = lambda message: loop.call_soon_threadsafe(deliver, message)
        engine.start()
        loop.call_later(0.5, loop.run_in_executor, None, started)
        yield
        engine.orders.put({"do": "stop"})
        engine.send = lambda message: None
        await asyncio.to_thread(engine.join, 3)

    app = FastAPI(lifespan=life, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])

    @app.get("/about")
    def about():
        return engine.about()

    @app.get("/log")
    def log(start: int = 0):
        return engine.session.lines[start:]

    @app.put("/video")
    async def video(request: Request, name: str):
        """A video that the operator opened: it is copied to a temporary folder and played."""
        path = Path(uploads) / f"{len(os.listdir(uploads))}{Path(name).suffix}"
        with open(path, "wb") as file:
            async for part in request.stream():
                file.write(part)
        engine.orders.put({"do": "add", "name": Path(name).stem, "path": str(path)})

    @app.websocket("/live")
    async def live(page: WebSocket):
        """Sends every new message to the page and passes on what the operator clicks."""
        if urlsplit(page.headers.get("origin", "")).netloc != page.headers["host"]:
            return await page.close()  # another website in the same browser must not steer the detector
        await page.accept()
        place = asyncio.Queue(maxsize=1)
        pages.add(place)

        async def show():
            if engine.message:
                await page.send_bytes(engine.message)
            while True:
                await page.send_bytes(await place.get())

        async def listen():
            async for order in page.iter_json():
                if order["do"] == "folder":
                    if sys.platform == "win32":
                        os.startfile(engine.session.folder)
                else:
                    engine.orders.put(order)

        tasks = [asyncio.create_task(show()), asyncio.create_task(listen())]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)  # one of them ends when the page is closed
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        pages.discard(place)
        asyncio.get_running_loop().call_later(5, lambda: pages or alone())

    app.mount("/pictures", StaticFiles(directory=engine.session.folder / "pictures"))
    app.mount("/", StaticFiles(directory=Path(__file__).with_name("page"), html=True))
    return app


def main():
    ap = argparse.ArgumentParser(description="The drone monitor: detector, tracker and alarm with a page for the operator.")
    ap.add_argument("--source", default="clips", help="a folder of videos, a video file, or a camera number")
    ap.add_argument("--model", default="weights/yolo11n_s2_final.onnx", help="the weights, .onnx or .pt")
    ap.add_argument("--every-frame", action="store_true",
                    help="skip no frame: a slow computer then plays the video slower than it was recorded")
    ap.add_argument("--no-window", action="store_true", help="open no window and run until Ctrl+C")
    args = ap.parse_args()

    full_speed()
    place = socket.socket()
    place.bind(("127.0.0.1", 0))  # any free port
    place.listen()                # from now on a browser waits instead of finding nothing
    address = f"http://127.0.0.1:{place.getsockname()[1]}"
    session = Session(ROOT / "sessions")
    engine = Engine(ROOT / args.model, videos_in(args.source), session, live=not args.every_frame)

    def started():
        print(f"The drone monitor runs at {address}\nThis session is saved in {session.folder}", flush=True)
        if not args.no_window:
            print("Close its window to stop it.", flush=True)
            open_window(address)

    def alone():
        server.should_exit = not args.no_window

    with tempfile.TemporaryDirectory(prefix="irdds_", ignore_cleanup_errors=True) as uploads:
        app = make_app(engine, uploads, started, alone)
        # no pings: a browser may put a hidden window to sleep, and a sleeping page cannot answer them
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=2,
                                               ws_ping_interval=None))
        server.run(sockets=[place])


if __name__ == "__main__":
    main()
