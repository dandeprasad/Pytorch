import csv
import io
import sys

import pytest

pytest.importorskip("youtube_transcript_api")

from scripts import youtube_transcript
from youtube_transcript_api import TranscriptsDisabled


def test_read_csv_videos_uses_title_and_sanitizes_filename(tmp_path):
    csv_path = tmp_path / "ytb.csv"
    csv_path.write_text(
        "\ufeffTitle,Channel,URL\n"
        '"Goa: story?","Example","https://www.youtube.com/watch?v=aaaaaaaaaaa"\n',
        encoding="utf-8",
    )

    assert youtube_transcript.read_csv_videos(csv_path) == [
        ("Goa: story?", "aaaaaaaaaaa", "Goa_ story_")
    ]


def test_run_csv_saves_by_title_and_reports_missing_transcript(tmp_path, monkeypatch):
    class Snippet:
        text = "sample caption"

    class Transcript:
        def __iter__(self):
            return iter((Snippet(),))

    class FakeApi:
        def fetch(self, video_id, languages):
            if video_id == "bbbbbbbbbbb":
                raise TranscriptsDisabled(video_id)
            return Transcript()

    monkeypatch.setattr(youtube_transcript, "YouTubeTranscriptApi", FakeApi)
    output_dir = tmp_path / "transcripts"

    youtube_transcript.run_csv(
        [
            ("Goa: story?", "aaaaaaaaaaa", "Goa_ story_"),
            ("No captions", "bbbbbbbbbbb", "No captions"),
        ],
        output_dir,
        ["te"],
        "text",
        delay=0,
        overwrite=False,
    )

    transcript_path = output_dir / "Goa_ story_.txt"
    assert transcript_path.read_text(encoding="utf-8") == "sample caption\n"
    with (output_dir / "failures.csv").open(encoding="utf-8", newline="") as failure_file:
        failures = list(csv.DictReader(failure_file))
    assert [(failure["Title"], failure["Error"]) for failure in failures] == [
        ("No captions", "TranscriptsDisabled")
    ]


def test_report_escapes_titles_for_legacy_console(monkeypatch):
    output = io.BytesIO()
    stream = io.TextIOWrapper(output, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)

    youtube_transcript.report("Transcript saved to తెలుగు.txt")
    stream.flush()

    assert b"\\u" in output.getvalue()
