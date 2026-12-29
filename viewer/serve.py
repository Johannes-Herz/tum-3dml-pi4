"""Serve the comparison viewer. Python standard library only.

    python viewer/serve.py                         # outputs/viewer
    python viewer/serve.py <folder> --port 8081

Adapted from pi4's viewer/serve.py.
"""

import argparse
import json
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ASSETS = Path(__file__).resolve().parent
# not from `mimetypes`: on Windows that reads the registry, which can be wrong for .js
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json",
    ".bin": "application/octet-stream",
    ".jpg": "image/jpeg",
}


def list_scenes(data: Path) -> list[dict]:
    """Every exported sequence below `data`, however deep."""
    scenes = []
    for path in sorted(data.rglob("scene.json")):
        scene = json.loads(path.read_text(encoding="utf-8"))
        if scene.get("format") == "pi4x_compare_v1":
            folder = path.parent.relative_to(data).as_posix()
            scenes.append({"path": folder, "dataset": scene["dataset"], "sequence": scene["sequence"]})
    return scenes


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, data: Path, **kwargs):
        self.data = data
        super().__init__(*args, **kwargs)

    def do_GET(self):
        try:
            self.respond()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def respond(self):
        requested = unquote(urlsplit(self.path).path)
        if requested == "/scenes.json":
            return self.send(json.dumps(list_scenes(self.data)).encode(), TYPES[".json"])
        if requested.startswith("/data/"):
            root, relative = self.data, requested[len("/data/") :]
        else:
            root, relative = ASSETS, requested.lstrip("/") or "index.html"
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.suffix not in TYPES:
            return self.send_error(404)
        info = path.stat()
        etag = f'"{info.st_mtime_ns:x}-{info.st_size:x}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.end_headers()
            return None
        return self.send(path.read_bytes(), TYPES[path.suffix], etag)

    def send(self, content: bytes, content_type: str, etag: str | None = None):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")  # ask again every time: a new export shows up
        self.send_header("X-Content-Type-Options", "nosniff")
        if etag:
            self.send_header("ETag", etag)
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path, nargs="?", default=ASSETS.parent / "outputs" / "viewer")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    data = args.data.resolve()
    scenes = list_scenes(data) if data.is_dir() else []
    if not scenes:
        raise SystemExit(f"No sequences in {data}. Run: python scripts/python/export_viewer.py")
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, data=data)) as server:
        print(f"{len(scenes)} sequences: http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
