# Transcript workflows

This guide covers the transcript tools in this project:

- `scripts.youtube_transcript` fetches captions YouTube already provides.
- `scripts.audio_transcript` transcribes an MP3 locally and can translate Telugu speech
  into English.

Run the commands below in PowerShell from the `nanochat-master` project directory (the
directory containing `pyproject.toml`).

## 1. One-time setup

Install the CPU version and both optional transcript tools:

```powershell
python -m pip install --user uv
python -m uv sync --extra cpu --extra audio-transcript --extra youtube-transcript
```

If `uv` is already installed, the first command is not needed. For CUDA, use `--extra gpu`
instead of `--extra cpu` if your CUDA and PyTorch setup is configured.

The speech model is downloaded the first time it is used, so that first run needs internet
access and additional disk space.

## 2. Choose the task

### A. Get captions already available for a YouTube video

Use the YouTube URL or video ID:

```powershell
python -m scripts.youtube_transcript "https://www.youtube.com/watch?v=VIDEO_ID" `
    --languages en --format text --output transcript.txt
```

Other useful output formats are `srt` and `json`:

```powershell
python -m scripts.youtube_transcript "https://www.youtube.com/watch?v=VIDEO_ID" `
    --languages te --format srt --output transcript-te.srt
python -m scripts.youtube_transcript "https://www.youtube.com/watch?v=VIDEO_ID" `
    --languages en,te --format json --output transcript.json
```

`--languages` is a preference list: the script fetches one matching transcript, not every
available language. If YouTube has no captions for the video, use the audio workflow below
with an MP3 you have permission to transcribe.

### B. Transcribe a Telugu MP3 in Telugu

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\content_chaganti.mp3" `
    --language te
```

This creates these files beside the MP3:

- `content_chaganti-transcript.txt`
- `content_chaganti-transcript.srt`

The script defaults to Telugu (`te`) and the `large-v3-turbo` model. Change the language
for other audio, for example `--language en` for English or `--language hi` for Hindi.

### C. Translate Telugu speech into English, retaining detected Devanagari lines

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\content_chaganti.mp3" `
    --language te --translate-to-english
```

This creates:

- `content_chaganti-english-transcript.txt`
- `content_chaganti-english-transcript.srt`

Translation uses the `medium` model by default. When the automatic scan produces
Devanagari-script text, the script adds it as a separate line marked
`[Devanagari candidate - verify]`; it does not replace the English translation.

**Important:** Devanagari script does not prove that the words are Sanskrit. The model
can render Telugu speech in Devanagari, and it can miss Sanskrit passages. Review the
marked lines against the audio. The translation is machine-generated and may need editing.

### D. Process a folder of MP3s

Process every MP3 directly inside a folder:

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\audio-folder" `
    --language te --translate-to-english
```

Include MP3s in its subfolders with `--recursive`:

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads" `
    --recursive --language te --translate-to-english
```

Each audio file gets its own `.txt` and `.srt` beside the original MP3. Progress and the
output paths are printed in the terminal.

## 3. CPU, GPU, and speed

CPU is the default and needs no CUDA setup:

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\audio.mp3" `
    --language te --translate-to-english --device cpu
```

Long recordings can take a long time on CPU. To use an NVIDIA GPU:

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\audio.mp3" `
    --language te --translate-to-english --device cuda
```

The GPU command requires compatible CUDA/cuDNN DLLs to be installed and discoverable on
Windows. If the DLLs are in a directory that is not on `PATH`, provide that directory:

```powershell
python -m scripts.audio_transcript "D:\Chromedownloads\audio.mp3" `
    --language te --translate-to-english --device cuda `
    --cuda-libs "D:\path\to\cuda-libraries"
```

To select a model explicitly, add `--model medium` or another faster-whisper model name.
The default is `large-v3-turbo` for transcription and `medium` for English translation.

## 4. Optional settings

- Skip the Devanagari scan if you only need the main transcript/translation:
  `--no-devanagari-scan`
- Change the automatic scan window size (default 30 seconds):
  `--scan-seconds 20`
- View all command options:

```powershell
python -m scripts.audio_transcript --help
python -m scripts.youtube_transcript --help
```

## Troubleshooting

- **Missing dependency:** run the one-time `uv sync` command above from this project
  directory.
- **CUDA library error** (for example, `cublas64_12.dll` not found): install compatible
  CUDA/cuDNN runtime libraries or use `--device cpu`.
- **No captions available on YouTube:** the YouTube tool only fetches existing captions;
  it does not transcribe audio. Use the local MP3 workflow instead.
- **No MP3 files found:** check the folder path, file extension, and whether
  `--recursive` is needed.
