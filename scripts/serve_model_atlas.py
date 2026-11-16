"""Loopback-only offline atlas server and fresh-process source watcher."""

import argparse, json, os, subprocess, sys, threading, time, urllib.parse, urllib.request, webbrowser
import socket
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from build_model_atlas import signature, tracked


def serve(root, port, open_browser=False):
    assets = root / "docs/architecture/interactive"
    modelpath = assets / "model.json"
    state = {"building": False, "error": None}
    lock = threading.Lock()
    trigger = threading.Event()
    stop = threading.Event()

    def watcher():
        attempted = None
        while not stop.is_set():
            sig = signature(root)
            baseline = root / "tools/model-atlas/adapter-baseline.json"
            stamp = (
                sig,
                baseline.stat().st_mtime_ns if baseline.exists() else 0,
                Path(__file__).with_name("build_model_atlas.py").stat().st_mtime_ns,
                Path(__file__).with_name("atlas_runtime.py").stat().st_mtime_ns,
            )
            if stamp != attempted or trigger.is_set() or not modelpath.exists():
                trigger.clear()
                attempted = stamp
                with lock:
                    state.update(building=True, error=None)
                print("Rebuilding model atlas:", sig[:12], flush=True)
                try:
                    p = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(Path(__file__).with_name("build_model_atlas.py")),
                            "--root",
                            str(root),
                        ],
                        cwd=root,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=120,
                        creationflags=(
                            subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                        ),
                    )
                    if p.returncode:
                        state["error"] = (p.stderr or p.stdout)[-2000:]
                    print(p.stdout[-2000:], flush=True)
                except Exception as e:
                    state["error"] = str(e)
                finally:
                    with lock:
                        state["building"] = False
            stop.wait(1)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(assets), **kwargs)

        def log_message(self, *args):
            pass

        def send_json(self, obj, code=200):
            payload = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path == "/api/status":
                model = (
                    json.loads(modelpath.read_text(encoding="utf-8"))
                    if modelpath.exists()
                    else {}
                )
                with lock:
                    s = dict(state)
                current = signature(root)
                s.update(
                    service="cirm_model_atlas",
                    current_signature=current,
                    generated_signature=model.get("signature"),
                    generated_at=model.get("generated_at"),
                    stale=current != model.get("signature"),
                    model_status=model.get("status", "pending"),
                    alerts=model.get("alerts", []),
                    watching=True,
                )
                return self.send_json(s)
            if u.path == "/api/model":
                if not modelpath.exists():
                    return self.send_json({"status": "pending"}, 503)
                return self.send_json(json.loads(modelpath.read_text(encoding="utf-8")))
            if u.path == "/api/source":
                path = urllib.parse.parse_qs(u.query).get("path", [""])[0]
                if path not in tracked(root):
                    return self.send_json({"error": "文件不在模型追踪白名单"}, 403)
                file = (root / path).resolve()
                if not file.is_relative_to(root):
                    return self.send_json({"error": "禁止目录越界"}, 403)
                return self.send_json(
                    {"path": path, "content": file.read_text(encoding="utf-8-sig")}
                )
            if u.path.startswith("/api/"):
                return self.send_json({"error": "Unknown endpoint"}, 404)
            if u.path.startswith("/legacy/"):
                legacy = root
                file = (
                    legacy / urllib.parse.unquote(u.path[len("/legacy/") :])
                ).resolve()
                if (
                    not file.is_relative_to(legacy)
                    or not file.is_file()
                    or file.suffix.lower()
                    not in (".html", ".svg", ".png", ".pdf", ".md", ".json", ".drawio")
                    or not any(
                        part in ("docs", "output")
                        for part in file.relative_to(legacy).parts
                    )
                ):
                    return self.send_json({"error": "Not found"}, 404)
                payload = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", self.guess_type(str(file)))
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            # No directory browsing or files outside built assets.
            translated = Path(self.translate_path(self.path)).resolve()
            if not translated.is_relative_to(assets.resolve()):
                return self.send_json({"error": "Forbidden"}, 403)
            if translated.is_dir() and not (translated / "index.html").exists():
                return self.send_json({"error": "Forbidden"}, 403)
            super().do_GET()

        def do_POST(self):
            origin = self.headers.get("Origin", "")
            if (
                self.path != "/api/rebuild"
                or self.headers.get("X-Atlas-Request") != "1"
                or (
                    origin
                    and origin
                    not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
                )
            ):
                return self.send_json({"error": "Forbidden"}, 403)
            trigger.set()
            self.send_json({"queued": True})

    class ExclusiveHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = False

        def server_bind(self):
            if os.name == "nt":
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()

    try:
        http = ExclusiveHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        if open_browser:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/status", timeout=3
            ) as response:
                existing = json.load(response)
            if existing.get("service") == "cirm_model_atlas":
                webbrowser.open(f"http://127.0.0.1:{port}")
                print("Existing atlas service opened.")
                return
        raise
    thread = threading.Thread(target=watcher, daemon=True)
    thread.start()
    print(
        f"Atlas: http://127.0.0.1:{port} | auto-watch active; close this process to stop",
        flush=True,
    )
    if open_browser:
        webbrowser.open(f"http://127.0.0.1:{port}")
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        http.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--port", type=int, default=8876)
    p.add_argument("--open-browser", action="store_true")
    a = p.parse_args()
    serve(a.root.resolve(), a.port, a.open_browser)
