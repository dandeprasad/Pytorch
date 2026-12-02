"""Transcribe local audio files and optionally add Devanagari-script candidates."""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Cue:
    start: float
    end: float
    text: str
    is_candidate: bool = False


def format_timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def has_devanagari(text: str) -> bool:
    return any("\u0900" <= character <= "\u097f" for character in text)


def transcribe_file(
    source: Path,
    language: str,
    translate_to_english: bool,
    model_name: str,
    device: str,
    compute_type: str | None,
    cuda_libs: Path | None,
    scan_devanagari: bool,
    scan_seconds: int,
) -> tuple[Path, Path]:
    if cuda_libs:
        if not cuda_libs.is_dir():
            raise FileNotFoundError(f"CUDA library directory not found: {cuda_libs}")
        cuda_dll_directory = os.add_dll_directory(str(cuda_libs.resolve()))
        os.environ["PATH"] = str(cuda_libs.resolve()) + os.pathsep + os.environ["PATH"]
    else:
        cuda_dll_directory = None

    try:
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency. Install with: "
            "python -m uv sync --extra cpu --extra audio-transcript"
        ) from error

    if compute_type is None:
        compute_type = "int8_float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute_type)

    task = "translate" if translate_to_english else "transcribe"
    mode = "English translation" if translate_to_english else f"transcription ({language})"
    print(f"Creating {mode} for {source}...", flush=True)
    main_segments, main_info = model.transcribe(
        str(source),
        language=language,
        task=task,
        beam_size=3,
        vad_filter=True,
    )
    cues = [
        Cue(segment.start, segment.end, segment.text.strip())
        for segment in main_segments
        if segment.text.strip()
    ]
    print(
        f"Main output complete; model language confidence "
        f"{main_info.language_probability:.0%}.",
        flush=True,
    )

    if scan_devanagari:
        audio = decode_audio(str(source), sampling_rate=16000)
        duration = len(audio) / 16000
        window_count = (int(duration) + scan_seconds - 1) // scan_seconds
        print(
            f"Scanning {window_count} audio windows for Devanagari-script candidates...",
            flush=True,
        )
        for window_index, start in enumerate(range(0, int(duration), scan_seconds), start=1):
            end = min(start + scan_seconds, duration)
            audio_window = audio[int(start * 16000) : int(end * 16000)]
            segments, info = model.transcribe(
                audio_window,
                beam_size=3,
                vad_filter=True,
            )
            for segment in segments:
                text = segment.text.strip()
                if has_devanagari(text):
                    cues.append(
                        Cue(
                            start + segment.start,
                            start + segment.end,
                            text,
                            is_candidate=True,
                        )
                    )
            if window_index % 20 == 0 or window_index == window_count:
                print(
                    f"Scanned {window_index}/{window_count} windows; "
                    f"found {sum(cue.is_candidate for cue in cues)} candidate cues.",
                    flush=True,
                )

    cues.sort(key=lambda cue: (cue.start, cue.is_candidate))
    suffix = "-english-transcript" if translate_to_english else "-transcript"
    text_path = source.with_name(f"{source.stem}{suffix}.txt")
    srt_path = source.with_name(f"{source.stem}{suffix}.srt")

    text_lines = []
    srt_blocks = []
    for index, cue in enumerate(cues, start=1):
        prefix = "[Devanagari candidate - verify] " if cue.is_candidate else ""
        text_lines.append(f"[{format_timestamp(cue.start)[:-4]}] {prefix}{cue.text}")
        srt_blocks.append(
            f"{index}\n"
            f"{format_timestamp(cue.start)} --> {format_timestamp(cue.end)}\n"
            f"{prefix}{cue.text}"
        )

    text_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    srt_path.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    print(
        f"Saved {len(cues)} cues ({sum(cue.is_candidate for cue in cues)} marked candidates):\n"
        f"  {text_path}\n"
        f"  {srt_path}",
        flush=True,
    )
    del cuda_dll_directory
    return text_path, srt_path


def collect_audio_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".mp3":
            raise ValueError(f"Expected an MP3 file: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    files = sorted(path.rglob("*.mp3") if recursive else path.glob("*.mp3"))
    if not files:
        raise FileNotFoundError(f"No MP3 files found in {path}")
    return files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe MP3 files, optionally translating the speech to English."
    )
    parser.add_argument("input", type=Path, help="An MP3 file or a folder of MP3 files")
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When input is a folder, also search its subfolders",
    )
    parser.add_argument(
        "--language",
        default="te",
        help="Language code for the main transcript (default: te)",
    )
    parser.add_argument(
        "--translate-to-english",
        action="store_true",
        help=(
            "Translate the main speech to English. Devanagari candidates are added "
            "alongside the translation and marked for review."
        ),
    )
    parser.add_argument(
        "--model",
        help=(
            "Faster-whisper model name (default: large-v3-turbo for transcription, "
            "medium for English translation)"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Inference device (default: cpu)",
    )
    parser.add_argument(
        "--compute-type",
        help="Override the model compute type (defaults to int8 on CPU, int8_float16 on CUDA)",
    )
    parser.add_argument(
        "--cuda-libs",
        type=Path,
        help="Directory containing CUDA/cuDNN DLLs, needed on Windows if not already on PATH",
    )
    parser.add_argument(
        "--no-devanagari-scan",
        action="store_true",
        help="Skip the automatic Devanagari candidate scan",
    )
    parser.add_argument(
        "--scan-seconds",
        type=int,
        default=30,
        help="Seconds per automatic language-detection window (default: 30)",
    )
    args = parser.parse_args()

    if args.scan_seconds <= 0:
        parser.error("--scan-seconds must be a positive number")

    try:
        files = collect_audio_files(args.input, args.recursive)
        for index, source in enumerate(files, start=1):
            if len(files) > 1:
                print(f"\n[{index}/{len(files)}]", flush=True)
            model_name = args.model or (
                "medium" if args.translate_to_english else "large-v3-turbo"
            )
            transcribe_file(
                source=source,
                language=args.language,
                translate_to_english=args.translate_to_english,
                model_name=model_name,
                device=args.device,
                compute_type=args.compute_type,
                cuda_libs=args.cuda_libs,
                scan_devanagari=not args.no_devanagari_scan,
                scan_seconds=args.scan_seconds,
            )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
