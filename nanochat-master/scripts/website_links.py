"""Collect HTTP(S) links from pages on the starting website."""

import argparse
from collections import deque
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from urllib.request import (
    HTTPRedirectHandler,
    Request,
    build_opener,
)


USER_AGENT = "NanochatLinkCrawler/1.0"
DEFAULT_MAX_PAGES = 1000
MAX_RESPONSE_BYTES = 5 * 1024 * 1024
MAX_ROBOTS_BYTES = 1024 * 1024


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"a", "area"}:
            for name, value in attrs:
                if name == "href" and value:
                    self.links.append(value)
                    break


def origin_for(url: str) -> tuple[str, str, int] | None:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.hostname:
        return None

    try:
        port = parts.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, parts.hostname.lower(), port


def normalize_url(value: str, base_url: str) -> str | None:
    absolute_url = urljoin(base_url, value.strip())
    parts = urlsplit(absolute_url)
    origin = origin_for(absolute_url)
    if origin is None or parts.username is not None or parts.password is not None:
        return None

    scheme, hostname, port = origin
    authority_host = f"[{hostname}]" if ":" in hostname else hostname
    default_port = 443 if scheme == "https" else 80
    authority = authority_host if port == default_port else f"{authority_host}:{port}"
    return urlunsplit((scheme, authority, parts.path or "/", parts.query, ""))


class SameOriginRedirectHandler(HTTPRedirectHandler):
    def __init__(self, origin: tuple[str, str, int]) -> None:
        super().__init__()
        self.origin = origin

    def redirect_request(self, request, response, code, message, headers, new_url):
        if origin_for(new_url) != self.origin:
            raise HTTPError(
                new_url,
                code,
                "cross-origin redirect refused",
                headers,
                response,
            )
        return super().redirect_request(
            request, response, code, message, headers, new_url
        )


def read_robots(
    start_url: str,
    opener,
    timeout: float,
) -> RobotFileParser:
    origin = origin_for(start_url)
    assert origin is not None
    robots_url = urljoin(start_url, "/robots.txt")
    parser = RobotFileParser(robots_url)

    try:
        request = Request(robots_url, headers={"User-Agent": USER_AGENT})
        with opener.open(request, timeout=timeout) as response:
            if origin_for(response.geturl()) != origin:
                raise RuntimeError("robots.txt redirected outside the starting origin")
            content = response.read(MAX_ROBOTS_BYTES + 1)
            if len(content) > MAX_ROBOTS_BYTES:
                raise RuntimeError("robots.txt exceeds the 1 MiB size limit")
            parser.parse(content.decode("utf-8", errors="replace").splitlines())
    except HTTPError as error:
        if error.code not in {404, 410}:
            raise RuntimeError(f"Could not read robots.txt: {error}") from error
        parser.parse([])
    except (OSError, URLError, HTTPException) as error:
        raise RuntimeError(f"Could not read robots.txt: {error}") from error

    return parser


def fetch_html(url: str, opener, timeout: float, origin: tuple[str, str, int]):
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(request, timeout=timeout) as response:
        if origin_for(response.geturl()) != origin:
            raise RuntimeError("redirected outside the starting origin")
        if response.headers.get_content_type() not in {
            "text/html",
            "application/xhtml+xml",
        }:
            return None

        content = response.read(MAX_RESPONSE_BYTES + 1)
        if len(content) > MAX_RESPONSE_BYTES:
            raise RuntimeError("page exceeds the 5 MiB size limit")
        charset = response.headers.get_content_charset() or "utf-8"
        try:
            html = content.decode(charset, errors="replace")
        except LookupError as error:
            raise RuntimeError(
                f"page declares an unknown character encoding: {charset}"
            ) from error
        return response.geturl(), html


def crawl(
    start_url: str,
    max_pages: int = DEFAULT_MAX_PAGES,
    delay: float = 0.5,
    timeout: float = 10.0,
) -> tuple[set[str], int]:
    start_url = normalize_url(start_url, start_url)
    if start_url is None:
        raise ValueError("start URL must be an HTTP or HTTPS URL without credentials")
    origin = origin_for(start_url)
    assert origin is not None

    opener = build_opener(SameOriginRedirectHandler(origin))
    robots = read_robots(start_url, opener, timeout)
    queue = deque([start_url])
    queued = {start_url}
    visited: set[str] = set()
    links: set[str] = set()

    while queue and len(visited) < max_pages:
        url = queue.popleft()
        if not robots.can_fetch(USER_AGENT, url):
            print(f"Skipping robots.txt-disallowed page: {url}", file=sys.stderr)
            continue
        if visited and delay:
            time.sleep(delay)
        visited.add(url)

        try:
            page = fetch_html(url, opener, timeout, origin)
        except (HTTPError, URLError, OSError, HTTPException, RuntimeError) as error:
            print(f"Could not fetch {url}: {error}", file=sys.stderr)
            continue
        if page is None:
            continue

        page_url, html = page
        parser = LinkParser()
        parser.feed(html)
        for href in parser.links:
            link = normalize_url(href, page_url)
            if link is None:
                continue
            links.add(link)
            if origin_for(link) == origin and link not in queued and link not in visited:
                queue.append(link)
                queued.add(link)

    return links, len(visited)


def positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def nonnegative_float(value: str) -> float:
    try:
        result = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a non-negative number") from error
    if result < 0 or result == float("inf") or result != result:
        raise argparse.ArgumentTypeError("must be a non-negative finite number")
    return result


def positive_float(value: str) -> float:
    result = nonnegative_float(value)
    if result == 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect links from a website, following same-origin pages."
    )
    parser.add_argument("url", help="Starting HTTP or HTTPS URL")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Write one link per line to this file (default: print to stdout)",
    )
    parser.add_argument(
        "--max-pages",
        type=positive_int,
        default=DEFAULT_MAX_PAGES,
        help=f"Maximum pages to visit (default: {DEFAULT_MAX_PAGES})",
    )
    parser.add_argument(
        "--delay",
        type=nonnegative_float,
        default=0.5,
        help="Seconds to wait between page requests (default: 0.5)",
    )
    parser.add_argument(
        "--timeout",
        type=positive_float,
        default=10.0,
        help="Per-request timeout in seconds (default: 10)",
    )
    args = parser.parse_args()

    try:
        links, page_count = crawl(
            args.url,
            max_pages=args.max_pages,
            delay=args.delay,
            timeout=args.timeout,
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    output = "\n".join(sorted(links))
    if args.output:
        args.output.write_text(output + ("\n" if output else ""), encoding="utf-8")
        print(
            f"Found {len(links)} links across {page_count} pages; "
            f"saved to {args.output}",
            file=sys.stderr,
        )
    else:
        if output:
            print(output)
        print(
            f"Found {len(links)} links across {page_count} pages.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
