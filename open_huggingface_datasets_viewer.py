from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / "huggingface-datasets-viewer.html"
CATALOG = ROOT / "huggingface-datasets-summary.md"
ADDRESS = "127.0.0.1"
PORT = 8765


class ViewerHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            path = VIEWER
            content_type = "text/html; charset=utf-8"
        elif self.path == "/catalog":
            path = CATALOG
            content_type = "text/markdown; charset=utf-8"
        else:
            self.send_error(404, "Not found")
            return

        if not path.is_file():
            self.send_error(404, f"Required file not found: {path.name}")
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                self.wfile.write(chunk)

    def log_message(self, format_string, *args):
        print(f"{self.address_string()} - {format_string % args}")


def main():
    if not VIEWER.is_file():
        raise FileNotFoundError(f"Viewer file not found: {VIEWER}")
    if not CATALOG.is_file():
        raise FileNotFoundError(f"Catalog file not found: {CATALOG}")

    server = ThreadingHTTPServer((ADDRESS, PORT), ViewerHandler)
    url = f"http://{ADDRESS}:{PORT}/"
    print(f"Serving the viewer at {url}")
    print(f"Using the default catalog: {CATALOG}")
    print("Press Ctrl+C to stop the local server.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping the local viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
