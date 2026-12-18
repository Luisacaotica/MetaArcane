from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import webbrowser, sys
import head


class Viewer(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path not in (
            "/",
            "/index.html",
            "/local/luisa/head.json",
            "/node_modules/three/build/three.module.js",
            "/node_modules/three/build/three.core.js",
            "/node_modules/three/examples/jsm/controls/OrbitControls.js",
        ):
            return self.send_error(404)
        super().do_GET()

    def do_HEAD(self):
        self.send_error(405)


server = ThreadingHTTPServer(("127.0.0.1", 8770), Viewer)
if "--quiet" not in sys.argv:
    webbrowser.open("http://127.0.0.1:8770/")
server.serve_forever()
