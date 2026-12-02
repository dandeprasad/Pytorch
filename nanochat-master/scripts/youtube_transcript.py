"""Fetch publicly available captions for a YouTube video."""

import argparse
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


DEFAULT_VIDEO_URL = "https://www.youtube.com/watch?v=_rK6xMswqJs"
VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")


def extract_video_id(value: str) -> str:
    """Accept a YouTube URL or an 11-character video ID."""
    if VIDEO_ID_PATTERN.fullmatch(value):
        return value

    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if host == "youtu.be" or host.endswith(".youtu.be"):
        video_id = parsed.path.strip("/").split("/")[0]
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if parsed.path == "/watch":
            video_ids = parse_qs(parsed.query).get("v", [])
            video_id = video_ids[0] if video_ids else ""
        else:
            path_parts = parsed.path.strip("/").split("/")
            video_id = (
                path_parts[1]
                if len(path_parts) == 2 and path_parts[0] in {"embed", "shorts", "live"}
                else ""
            )
    else:
        video_id = ""

    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError(f"Not a supported YouTube video URL or ID: {value}")
    return video_id


def format_timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def format_transcript(transcript, output_format: str) -> str:
    if output_format == "json":
        return json.dumps(
            {
                "video_id": transcript.video_id,
                "language": transcript.language,
                "language_code": transcript.language_code,
                "is_generated": transcript.is_generated,
                "snippets": transcript.to_raw_data(),
            },
            ensure_ascii=False,
            indent=2,
        )

    if output_format == "srt":
        entries = []
        for index, snippet in enumerate(transcript, start=1):
            start = format_timestamp(snippet.start)
            end = format_timestamp(snippet.start + snippet.duration)
            entries.append(f"{index}\n{start} --> {end}\n{snippet.text}")
        return "\n\n".join(entries)

    return " ".join(snippet.text for snippet in transcript)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch available captions for a YouTube video."
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=extract_video_id,
        default=DEFAULT_VIDEO_URL,
        help="YouTube video URL or 11-character ID",
    )
    parser.add_argument(
        "--languages",
        default="en",
        help="Comma-separated language codes in preference order (default: en)",
    )
    parser.add_argument(
        "--format",
        choices=("text", "srt", "json"),
        default="text",
        help="Output format (default: text)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="Write output to a file instead of stdout"
    )
    args = parser.parse_args()

    languages = [language.strip() for language in args.languages.split(",") if language.strip()]
    if not languages:
        parser.error("--languages must contain at least one language code")

    transcript = YouTubeTranscriptApi().fetch(args.video, languages=languages)
    output = format_transcript(transcript, args.format)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
        print(f"Transcript saved to {args.output}")
    else:
        print(output)


if __name__ == "__main__":
    main()
