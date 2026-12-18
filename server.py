import json

import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from cage import FIT_PATH, build as build_fixed
from character import build


def fit(data):
    from io import BytesIO

    import mediapipe as mp
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    im.thumbnail((1500, 1500))
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, refine_landmarks=True
    ) as detector:
        result = detector.process(np.asarray(im))
    if not result.multi_face_landmarks:
        raise ValueError("No face detected. Use a well-lit frontal portrait.")
    p = np.array(
        [
            (a.x * im.width, a.y * im.height)
            for a in result.multi_face_landmarks[0].landmark
        ]
    )

    def d(i, j):
        return float(np.linalg.norm(p[i] - p[j]))

    mid = (p[468] + p[473]) / 2
    scale = 10.9 / np.linalg.norm(mid - p[152])
    w = d(234, 454) * scale / 15
    e = (d(33, 133) + d(362, 263)) * scale / 4

    def down(i):
        return (p[i, 1] - mid[1]) * scale

    values = {
        "Width": (w - 0.84) / 0.32,
        "Spacing": (d(468, 473) * scale / 2 - 2.45) / 1.3,
        "Eye size": (e / 1.22 - 0.72) / 0.56,
        "Nose width": (d(98, 327) * scale / 3.25 - 0.62) / 0.76,
        "Nose length": (down(2) - 3) / 1.8,
        "Mouth height": (down(13) - 5.6) / 1.55,
        "Lip width": (d(61, 291) * scale / 2 - 1.74) / 1.42,
        "Fullness": d(0, 17) * scale / 1.27 - 0.47,
        "Jaw": (d(172, 397) * scale / (11.5 * w) - 0.72) / 0.56,
        "Stylize": 0,
    }
    return {k: round(float(np.clip(v, 0, 1)) * 100, 1) for k, v in values.items()}


REFERENCE = Path("ref3dmodel/Betterapproach/face_aproximation.glb")


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        path = "index.html" if path == "/" else path[1:]
        if path not in (
            "index.html",
            "studio.js",
            "overlay.html",
            "overlay.js",
            "style.css",
            "node_modules/lucide/dist/umd/lucide.min.js",
        ) and not path.startswith(
            ("node_modules/three/build/", "node_modules/three/examples/jsm/")
        ):
            return self.send_error(404)
        if ".." in path or "\\" in path or not Path(path).is_file():
            return self.send_error(404)
        self.send(
            Path(path).read_bytes(),
            {
                ".js": "text/javascript",
                ".css": "text/css",
                ".html": "text/html; charset=utf-8",
            }[Path(path).suffix],
        )

    def do_POST(self):
        if (
            self.headers.get("Host")
            not in (
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            )
            or self.headers.get("X-Studio") != "1"
        ):
            return self.send_error(403)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 20_000_000:
                raise ValueError("Choose a file under 20 MB")
            data = self.rfile.read(size)
            if self.path == "/features":
                flags = {"fit": FIT_PATH.is_file(), "overlay": REFERENCE.is_file()}
                return self.send(json.dumps(flags).encode(), "application/json")
            if self.path == "/reference":
                return self.send(REFERENCE.read_bytes(), "model/gltf-binary")
            if self.path == "/fit":
                return self.send(json.dumps(fit(data)).encode(), "application/json")
            if self.path == "/validate":
                from character import expressions
                from motion import read_clip

                names = list(
                    expressions(
                        np.zeros((1, 3)), np.array(["skin"]), 0, 3, -6, 2, 0.1, 1, 0
                    )
                )
                read_clip(data.decode(), names)
                return self.send(b"{}", "application/json")
            if self.path == "/cage":
                from cage import quad_obj

                return self.send(quad_obj(json.loads(data)), "model/obj")
            if self.path != "/model":
                return self.send_error(404)
            cfg = json.loads(data)
            generator = build_fixed if cfg.get("fixed") else build
            self.send(generator(cfg, int(cfg.get("lod", 0))), "model/gltf-binary")
        except (ConnectionError, BrokenPipeError):
            pass
        except Exception as err:
            self.send_error(400, str(err))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    port = args.port
    if not 1 <= port <= 65535:
        parser.error("Port must be between 1 and 65535")
    url = f"http://127.0.0.1:{port}/"
    ThreadingHTTPServer.allow_reuse_address = False
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError:
        from urllib.request import urlopen

        if b"MetaArcane" not in urlopen(url, timeout=2).read(400):
            raise
        if not args.quiet:
            webbrowser.open(url)
        raise SystemExit(0)
    if not args.quiet:
        webbrowser.open(url)
    server.serve_forever()
