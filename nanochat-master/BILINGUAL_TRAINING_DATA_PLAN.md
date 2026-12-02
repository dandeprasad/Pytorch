# Bilingual training data plan

This plan describes how to prepare Telugu, English, and confirmed Sanskrit material
from transcripts for tokenizer training, base-model training, and supervised fine-tuning
(SFT).

## Guiding principle

Keep one reviewed, aligned source dataset, then derive separate datasets for each training
stage. Do not use raw ASR transcripts or unverified Devanagari-script candidates as
ground-truth training text.

The generated English translations and Devanagari candidates are useful drafts, not
verified labels. Devanagari script alone does not establish that text is Sanskrit.
Preserve confirmed Sanskrit in its original script; have a qualified speaker review
Sanskrit passages and translations.

## 1. Canonical source records

Store one record per utterance, verse, or coherent passage. Keep source IDs and timestamps
so every translation or transcription can be traced back to the audio.

Example JSONL record:

```json
{"source_id":"lecture_001","start":1170.2,"end":1182.8,"telugu":"తెలుగు మూల వాక్యం...","english":"English translation...","sanskrit_original":"Confirmed Sanskrit, if present...","review_status":"reviewed"}
```

Suggested fields:

| Field | Purpose |
|---|---|
| `source_id` | Identifies the recording or source |
| `start`, `end` | Audio timestamps in seconds |
| `telugu` | Reviewed Telugu transcription; empty if not applicable |
| `english` | Reviewed English translation; empty if not applicable |
| `sanskrit_original` | Confirmed Sanskrit in its original script; empty if absent or unconfirmed |
| `review_status` | For example `raw_asr`, `needs_review`, or `reviewed` |

Keep raw recognizer output in a separate location. Do not silently convert scripts,
replace uncertain words with guesses, or mix review notes into training text.

## 2. Tokenizer corpus

The tokenizer corpus is plain text: it teaches the tokenizer how text is represented,
not how to answer questions. Include reviewed examples in Telugu and English, plus
confirmed Sanskrit in the original script. Keep punctuation and Unicode intact.

Do not include timestamps, JSON field names, SRT cue numbers, review labels, or
unverified candidates. Keep the corpus representative of the languages and scripts the
model is expected to process.

Repository constraint: [`scripts/tok_train.py`](./scripts/tok_train.py) currently reads
text from the Parquet pretraining data iterator. It does not read a standalone transcript
or JSONL file. To use a custom tokenizer corpus, explicitly add a corpus reader/iterator
or package the corpus into the Parquet input the trainer consumes.

Train the tokenizer before base training and keep the tokenizer fixed for all later
training stages. A checkpoint trained with a different tokenizer is not interchangeable.

## 3. Base-training corpus

Base training uses plain-text documents. Derive one document per coherent utterance,
verse, or passage. Include only reviewed text. A document can be Telugu, English, or
confirmed Sanskrit; optionally create aligned bilingual documents when both reviewed
versions are available.

Example documents:

```text
తెలుగు మూల వాక్యం...
```

```text
English translation...
```

```text
Confirmed Sanskrit in its original script...
```

Keep documents independent rather than joining a whole recording into one very long
string. Keep source and language metadata in a sidecar manifest or Parquet columns if the
training loader does not consume those fields.

Repository constraint: [`nanochat/dataset.py`](./nanochat/dataset.py) reads Parquet
shards with a `text` column from its configured data directory. Its current split
convention reserves the last sorted Parquet file for validation. Do not copy transcript
shards into the active pretraining directory without intentionally managing the train
and validation split. Split by recording/source, not by adjacent chunks, so near-duplicate
passages from one lecture do not leak across train and validation.

For general language capability, mix this domain corpus with broad, high-quality
general-language data instead of training only on one or a few lectures.

## 4. SFT conversation dataset

SFT examples must teach a desired interaction. Store conversations as JSONL records with
a `messages` array. Use alternating `user` and `assistant` messages, and make the
assistant content a reviewed target response.

Example:

```json
{"messages":[{"role":"user","content":"Translate this Telugu passage into English, preserving the confirmed Sanskrit verse in its original script: తెలుగు మూల వాక్యం..."},{"role":"assistant","content":"English translation...\n\nSanskrit: confirmed original verse..."}]}
```

Useful reviewed task types include:

- Telugu passage to English translation
- English passage to Telugu translation, if verified
- Explanation of a passage, with the original Sanskrit preserved when requested
- Questions and answers about the lecture
- Identification of Telugu versus confirmed Sanskrit passages

Do not make an ASR transcript the assistant target unless it has been checked. Do not
invent question-answer pairs or claim that a Devanagari candidate is Sanskrit without
review.

Repository constraint: [`nanochat/tokenizer.py`](./nanochat/tokenizer.py) renders
conversations using the `messages` format and applies the loss mask to assistant
responses. [`scripts/chat_sft.py`](./scripts/chat_sft.py) currently assembles built-in
task datasets; it does not yet load a custom JSONL transcript dataset. Supporting this
corpus for SFT therefore requires a small custom task/dataset loader and adding it to the
training mixture.

## 5. Leakage, quality, and provenance

- Keep all text from a source recording in one split. Do not put one segment in training
  and another segment from the same recording in validation.
- Preserve `source_id`, time range, original transcript, translation, and review status
  outside the plain-text base-training view.
- Deduplicate repeated passages and remove ASR hallucinations, speaker labels, and
  transcription artifacts.
- Track how much reviewed training text exists in each language and script. A small
  corpus can teach domain vocabulary, but it is not enough by itself to create broad
  Telugu/English competence.
- Validate Unicode round-trips and inspect samples from every derived dataset before
  training.

## 6. End-to-end workflow

1. Generate draft Telugu/English transcript files from audio.
2. Review Telugu transcription, English translation, and Sanskrit separately against
   the recording; mark uncertain spans.
3. Store reviewed aligned passages in the canonical JSONL format above.
4. Split by source recording into train and validation partitions.
5. Derive the tokenizer text corpus from reviewed Telugu, English, and confirmed
   Sanskrit.
6. Derive base-training Parquet documents with the required `text` column and an
   intentional validation shard.
7. Derive SFT JSONL conversations with reviewed assistant answers.
8. Wire the tokenizer corpus and custom SFT loader into the repository where needed.
9. Train the tokenizer, then base model, then SFT model. Keep the tokenizer and data
   manifests associated with the resulting checkpoints.
10. Inspect samples, per-language metrics, and held-out examples before treating a model
    as useful.

## 7. Repository format summary

| Stage | Desired data view | Current repository input |
|---|---|---|
| Tokenizer training | Clean reviewed text in all target scripts | Parquet iterator; no standalone transcript reader |
| Base training | Plain-text documents | Parquet shards with a `text` column |
| SFT | Reviewed conversations with `messages` and alternating roles | Built-in task mixture; custom transcript loader not yet present |

This plan covers dataset organization. The repository still needs implementation work to
ingest the custom tokenizer corpus and SFT JSONL records.
