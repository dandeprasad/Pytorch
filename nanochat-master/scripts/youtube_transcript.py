"""Fetch publicly available captions for YouTube videos."""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    IpBlocked,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)


DEFAULT_VIDEO_URL = "https://www.youtube.com/watch?v=7u3RtUpeJcU&pp=0gcJCbIIAYcqIYzv"
DEFAULT_OUTPUT_PATH = (
    Path(__file__).resolve().parent.parent / "transcripts" / "youtube_transcript.txt"
)
DEFAULT_CSV_OUTPUT_DIR = DEFAULT_OUTPUT_PATH.parent / "ytb"
VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")
INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}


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


def title_to_filename(title: str) -> str:
    filename = INVALID_FILENAME_CHARS.sub("_", title).rstrip(" .")
    if not filename:
        raise ValueError("CSV titles must contain at least one filename-safe character")
    if filename.split(".", maxsplit=1)[0].upper() in WINDOWS_RESERVED_NAMES:
        filename = f"_{filename}"
    return filename


def read_csv_videos(csv_path: Path) -> list[tuple[str, str, str]]:
    entries = []
    filenames = set()
    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"Title", "URL"}.issubset(reader.fieldnames):
            raise ValueError("CSV must contain 'Title' and 'URL' columns")

        for row_number, row in enumerate(reader, start=2):
            title = (row.get("Title") or "").strip()
            url = (row.get("URL") or "").strip()
            if not title or not url:
                raise ValueError(f"CSV row {row_number} must contain a title and URL")

            filename = title_to_filename(title)
            filename_key = filename.casefold()
            if filename_key in filenames:
                raise ValueError(
                    f"CSV row {row_number} creates a duplicate output filename: {filename}"
                )
            filenames.add(filename_key)
            entries.append((title, extract_video_id(url), filename))

    return entries


def report(message: str) -> None:
    encoding = sys.stdout.encoding or "utf-8"
    printable_message = message.encode(
        encoding, errors="backslashreplace"
    ).decode(encoding)
    print(printable_message)


def run_csv(
    entries: list[tuple[str, str, str]],
    output_dir: Path,
    languages: list[str],
    output_format: str,
    delay: float,
    overwrite: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    extension = {"text": "txt", "srt": "srt", "json": "json"}[output_format]
    failures = []
    saved = 0
    skipped = 0

    try:
        for index, (title, video_id, filename) in enumerate(entries):
            output_path = output_dir / f"{filename}.{extension}"
            if output_path.exists() and not overwrite:
                skipped += 1
                report(f"Skipping existing transcript: {output_path}")
                continue

            try:
                transcript = YouTubeTranscriptApi().fetch(video_id, languages=languages)
            except (NoTranscriptFound, TranscriptsDisabled, VideoUnavailable) as error:
                failures.append((title, video_id, type(error).__name__, str(error)))
                report(f"No transcript available for {title!r}: {type(error).__name__}")
            except IpBlocked:
                report("YouTube blocked requests from this IP; stopping the batch.")
                raise
            else:
                output_path.write_text(
                    format_transcript(transcript, output_format) + "\n",
                    encoding="utf-8",
                )
                saved += 1
                report(f"Transcript saved to {output_path}")

            if delay and index < len(entries) - 1:
                time.sleep(delay)
    finally:
        failure_path = output_dir / "failures.csv"
        with failure_path.open("w", encoding="utf-8", newline="") as failure_file:
            writer = csv.writer(failure_file)
            writer.writerow(("Title", "Video ID", "Error", "Details"))
            writer.writerows(failures)

    report(
        f"CSV batch finished: saved={saved}, already_present={skipped}, "
        f"unavailable={len(failures)}. Failure details: {failure_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch available captions for YouTube videos or a CSV batch."
    )
    parser.add_argument(
        "videos",
        nargs="*",
        type=extract_video_id,
        help="One or more YouTube video URLs or 11-character IDs",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="CSV file with 'Title' and 'URL' columns",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for CSV mode (default: transcripts/ytb)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds to wait between CSV requests (default: 1)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing title-named transcripts in CSV mode",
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
        "-o",
        "--output",
        type=Path,
        help="Output file for a single video (default: transcripts/youtube_transcript.txt)",
    )
    args = parser.parse_args()

    languages = [language.strip() for language in args.languages.split(",") if language.strip()]
    if not languages:
        parser.error("--languages must contain at least one language code")

    if args.delay < 0:
        parser.error("--delay must be zero or greater")

    if args.csv:
        if args.videos or args.output:
            parser.error("--csv cannot be combined with positional videos or --output")
        try:
            entries = read_csv_videos(args.csv)
        except ValueError as error:
            parser.error(str(error))
        run_csv(
            entries,
            args.output_dir or DEFAULT_CSV_OUTPUT_DIR,
            languages,
            args.format,
            args.delay,
            args.overwrite,
        )
        return

    if args.output_dir or args.overwrite:
        parser.error("--output-dir and --overwrite can only be used with --csv")

    videos = args.videos or [extract_video_id(DEFAULT_VIDEO_URL)]
    if len(videos) > 1 and args.output:
        parser.error("--output can only be used with a single video")

    extension = {"text": "txt", "srt": "srt", "json": "json"}[args.format]
    for video_id in videos:
        transcript = YouTubeTranscriptApi().fetch(video_id, languages=languages)
        output = format_transcript(transcript, args.format)
        if len(videos) == 1:
            output_path = args.output or DEFAULT_OUTPUT_PATH
        else:
            output_path = DEFAULT_OUTPUT_PATH.parent / f"{video_id}.{extension}"
        output_path.write_text(output + "\n", encoding="utf-8")
        report(f"Transcript saved to {output_path}")


if __name__ == "__main__":
    main()
