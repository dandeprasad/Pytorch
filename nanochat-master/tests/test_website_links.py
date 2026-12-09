from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from scripts.website_links import crawl


class WebsiteHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/robots.txt":
            body = b"User-agent: *\nDisallow: /blocked\n"
            content_type = "text/plain"
        elif self.path == "/":
            body = (
                b'<a href="/page#top">Page</a>'
                b'<a href="/page">Duplicate</a>'
                b'<a href="https://outside.example/link">External</a>'
                b'<a href="/blocked">Blocked</a>'
            )
            content_type = "text/html"
        elif self.path == "/page":
            body = b'<a href="/leaf">Leaf</a>'
            content_type = "text/html"
        elif self.path == "/leaf":
            body = b"No links"
            content_type = "text/html"
        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        pass


def test_crawl_collects_internal_and_external_links_but_only_visits_origin():
    server = ThreadingHTTPServer(("127.0.0.1", 0), WebsiteHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        start_url = f"http://127.0.0.1:{server.server_port}/"
        links, page_count = crawl(start_url, max_pages=10, delay=0, timeout=2)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

    assert links == {
        f"http://127.0.0.1:{server.server_port}/page",
        f"http://127.0.0.1:{server.server_port}/leaf",
        f"http://127.0.0.1:{server.server_port}/blocked",
        "https://outside.example/link",
    }
    assert page_count == 3
