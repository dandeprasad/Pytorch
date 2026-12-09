# Kaggle Telugu dataset candidates

Screened the 364 results on Kaggle search for [`telugu in:datasets`](https://www.kaggle.com/search?q=telugu+in%3Adatasets), across all 19 result pages, on 2026-12-06. This is a shortlist of results that appear potentially useful for Telugu text, speech, OCR, translation, or language tasks. It is not a claim that the datasets are complete, usable, or legally redistributable.

**No Kaggle datasets have been downloaded as part of this review.** The search cards and descriptions were used for screening; size, actual file contents, access requirements, licenses, and data quality still need to be checked on each dataset page before downloading.

## Highest-priority candidates

| Dataset | Potential use / screening note |
|---|---|
| [Telugu NLP (`sudalairajkumar/telugu-nlp`)](https://www.kaggle.com/datasets/sudalairajkumar/telugu-nlp) | The Kaggle source identified by the Hugging Face `community-datasets/telugu_books` loader. This is the missing external TeluguBooks corpus; inspect archive contents and license. |
| [Telugu Sampada Classics](https://www.kaggle.com/datasets/telugusampada/telugu-sampada-classics) | Listing describes public-domain Telugu literature. Verify the source texts and rights per item. |
| [FineWeb-2 Telugu (Telu + Latn)](https://www.kaggle.com/datasets/archlegend/fineweb2-telugu) | Recent web-text corpus; likely large. Check size, deduplication, and source/license terms. |
| [Plaintext Wikipedia (Telugu)](https://www.kaggle.com/datasets/ffatty/plaintext-wikipedia-full-telugu) | Recent Telugu Wikipedia text dump. Check size and overlap with other Wikipedia exports. |
| [Telugu Wikipedia Articles (`shubhamjain27`)](https://www.kaggle.com/datasets/shubhamjain27/telugu-wikipedia-articles) | Listing says about 90k cleaned articles. Likely overlaps other Telugu Wikipedia datasets below. |
| [Telugu corpus: news and stories](https://www.kaggle.com/datasets/chinthasaicharan/telugu-corpus) | A text corpus described as Telugu news and stories; inspect sources and overlap with existing news data. |
| [Samanantar](https://www.kaggle.com/datasets/mathurinache/samanantar) | Large multilingual parallel-corpus candidate that includes Telugu; useful for translation. Likely requires selecting the Telugu language pair. |
| [BPCC English-to-Telugu](https://www.kaggle.com/datasets/monicasusan/bpcc-english-to-telugu) | Parallel text candidate; check whether it is a distinct subset or a repackaging of BPCC. |
| [English-to-Telugu translation pairs (`pavanreddy6`)](https://www.kaggle.com/datasets/pavanreddy6/english-to-telugu-translation) | Translation candidate; verify pair count, source, and quality. |
| [Telugu-English Translation Corpus (`thalaiva910`)](https://www.kaggle.com/datasets/thalaiva910/telugu-english-translation-corpus) | Translation candidate; inspect direction, content, and overlap with Samanantar. |
| [Telugu Dialect Dataset: Telangana and Andhra](https://www.kaggle.com/datasets/saisathvik1/telugu-dialect-dataset-telangana-and-andhra) | Regional dialect resource. Listing says the text is romanized rather than in Telugu script. |
| [Telugu MultiTask Instruct 77K](https://www.kaggle.com/datasets/gollanarendar/telugu-multitask-instruct-77k) | Instruction-tuning candidate; inspect task mix, provenance, synthetic-data proportion, and license. |
| [TeQuAD Telugu QA](https://www.kaggle.com/datasets/ranran1726/tequad-telugu-question-answering-dataset) | Recent question-answering dataset; inspect the passages, annotation quality, and license. |
| [Chandassu](https://www.kaggle.com/datasets/boddusripavan111/chandassu) | Telugu prosody / metrical poetry, a specialized resource distinct from general poems. |
| [Telugu Podcast ASR](https://www.kaggle.com/datasets/infobayai/audio-podcast-telugu) | Audio/speech-recognition candidate. Check audio size, transcript availability, speaker permissions, and license. |
| [Telugu Emotion Speech](https://www.kaggle.com/datasets/jettysowmith/telugu-emotion-speech) | Speech and emotion labels; inspect consent, speakers, labels, and actual audio contents. |
| [Telugu Handwritten Characters](https://www.kaggle.com/datasets/bhaveshkarapu/handwritten-telugu-characters) | Handwriting / OCR candidate. Check character coverage, image format, and labels. |
| [Telugu Scene Text IIIT](https://www.kaggle.com/datasets/gottumukkalamadhuri/telugu-scene-text-iiit) | Scene-text OCR candidate; a separate validation listing is also present. Check whether the validation files are included here. |
| [Telugu Manus 5K](https://www.kaggle.com/datasets/yvenkatasriramreddy/telugu-manus-5k) | Recent manuscript-related candidate; inspect whether it contains images, transcriptions, or both. |

## Other candidates worth checking

### Text, books, reference material, and corpora

- [Telugu Wikipedia Articles (`disisbig`)](https://www.kaggle.com/datasets/disisbig/telugu-wikipedia-articles) — older export; compare with the cleaned 90k-article listing above.
- [Telugu Wikipedia data (`asrsaiteja`)](https://www.kaggle.com/datasets/asrsaiteja/telugu-wikipedia-data) — another article dump; likely overlapping.
- [Telugu books (`vishnugandavarapu`)](https://www.kaggle.com/datasets/vishnugandavarapu/telugu-books) — inspect contents and source rights.
- [Telugu Chandamama Books](https://www.kaggle.com/datasets/harishml/telugu-chandamama-books) — listing describes a Telugu book OCR dataset; check copyright and transcription alignment.
- [STEM textbooks in Telugu](https://www.kaggle.com/datasets/infobayai/stem-textbook-telugu) — textbook text candidate; check source, license, and size.
- [Non-STEM textbooks in Telugu](https://www.kaggle.com/datasets/infobayai/non-stem-textbook-telugu) — listing text is ambiguous; confirm that the files actually contain Telugu before considering it.
- [Telugu Bible JSON/XML](https://www.kaggle.com/datasets/shyamtgr/telugu-bible-dataset-json-format) — structured religious text; verify translation/source rights.
- [Telugu constitution text](https://www.kaggle.com/datasets/viralbarodia/gujarati-and-telugu-constitutions-in-txt-format) — possible public/legal text resource; inspect contents and licensing.
- [Telugu news dataset (`saidineshpola`)](https://www.kaggle.com/datasets/saidineshpola/telugu-news-dataset) — article/headline text candidate.
- [Telugu newspaper data](https://www.kaggle.com/datasets/shubhamjain27/telugu-newspaperdata) — news classification candidate.
- [Telugu corpus (`tailender`)](https://www.kaggle.com/datasets/tailender/telugunews) — title suggests Telugu news; description on the result card was sparse.
- [Telugu vocabulary](https://www.kaggle.com/datasets/raghunandan9605/telugu-vocab) and [Telugu WordNet](https://www.kaggle.com/datasets/laharikethu/wordnet-te) — lexical resources; inspect format and coverage.
- [Telugu tokenizer](https://www.kaggle.com/datasets/raghunandan9605/telugu-tokenizer) — tokenizer-related files; determine whether this is data, code, or a model artifact.
- [Telugu idioms and proverbs](https://www.kaggle.com/datasets/aryanrahultandon/multilingual-idioms-indian) — multilingual collection with a Telugu component.
- [Telugu short forms](https://www.kaggle.com/datasets/samridhikakkar/telugu-shortform) and [short-form audio](https://www.kaggle.com/datasets/samridhikakkar/telugu-shortform-audio) — recent resources; verify whether these are text, audio, or paired.
- [Telugu religious dataset](https://www.kaggle.com/datasets/nairsaanvi/telugu-religious-dataset) — inspect contents and provenance.
- [Telugu MultiTask Instruct 77K](https://www.kaggle.com/datasets/gollanarendar/telugu-multitask-instruct-77k) — also listed in the priority section because it may add instruction data.

### Translation and multilingual NLP

- [English-to-Telugu translation (`klu2000030172`)](https://www.kaggle.com/datasets/klu2000030172/english-telugu-translation-dataset)
- [English-to-Telugu dataset (`annepuhyndhavi`)](https://www.kaggle.com/datasets/annepuhyndhavi/english-to-telugu-dataset)
- [English/Telugu parallel corpus (`sachithasenthilkumar`)](https://www.kaggle.com/datasets/sachithasenthilkumar/adaption-en-te-translation-pairs)
- [Telugu-to-English machine translation (`mvschamanth`)](https://www.kaggle.com/datasets/mvschamanth/telugu-to-english-machine-translation)
- [Dravidian languages and English parallel corpus](https://www.kaggle.com/datasets/cs21b1034psaivenkat/parallel-corpus-of-dravidian-languages-and-english)
- [Hindi-Telugu sentence pairs](https://www.kaggle.com/datasets/vukkembhuvan/hindi-telugu-pair-sentences)
- [Telugu-Tamil travel translation and reasoning](https://www.kaggle.com/datasets/yasaswiprathipati/adaption-telu-3af4e574-e7b6-449b-ab7b-49b0ebc17fbb)
- [Medical terminology English-Telugu translations](https://www.kaggle.com/datasets/rajeshdatalab/medical-terminology-english-telugu-translation-set) — listing claims 2,000 human-verified terms; verify this on the dataset page.
- [English-Telugu words](https://www.kaggle.com/datasets/yohananmamdana/englishteluguwords)
- [Multilingual Indic sentiment analysis](https://www.kaggle.com/datasets/kaiwalyaatulraut/multilingual-indic-sentiment-analysis-dataset) — includes Telugu reviews.
- [Telugu sentiment analysis tweets](https://www.kaggle.com/datasets/dinu15/sentiment-analysis-telugu-tweet)
- [Telugu code-mixed hate speech](https://www.kaggle.com/datasets/saipanda9/telugu-codemixed-hate-speech)
- [Telugu word misspelling detection/correction](https://www.kaggle.com/datasets/ayyappanmarimuthu/telugu-word-misspelling-detection-and-correction)
- [Telugu NER (`ravichandrachintam`)](https://www.kaggle.com/datasets/ravichandrachintam/ner-telugu) and [NER for Telugu (`rayalasarath`)](https://www.kaggle.com/datasets/rayalasarath/ner-for-telugu) — compare these with [APTFiNER](https://www.kaggle.com/datasets/prachuryyakaushik/aptfiner) and [SampurNER](https://www.kaggle.com/datasets/prachuryyakaushik/sampurner), both multilingual NER candidates that include Telugu.
- [Telugu QA (`karthikeya14`)](https://www.kaggle.com/datasets/karthikeya14/telugu-qa)
- [Telugu medical corpus](https://www.kaggle.com/datasets/pardhukatakam/telugu-medical-corpus) — domain-specific; verify source and whether it is real, synthetic, or translated.

### Speech, audio, and TTS

- [Telugu call-center audio](https://www.kaggle.com/datasets/infobayai/audio-call-center-telugu)
- [Telugu read speech](https://www.kaggle.com/datasets/samridhikakkar/telugu-read-speech)
- [Telugu audio files](https://www.kaggle.com/datasets/samridhikakkar/telugu-audio-files)
- [Telugu ASR (`anvitamanne`)](https://www.kaggle.com/datasets/anvitamanne/telugu-asr)
- [Telugu ASR (`gottumukkalamadhuri`)](https://www.kaggle.com/datasets/gottumukkalamadhuri/xlsr-5-epochs-telugu-asr)
- [Indic Audio Telugu](https://www.kaggle.com/datasets/shivanipara/indic-audio-telugu)
- [IIIT spoken-language datasets](https://www.kaggle.com/datasets/sizlingdhairya1/iiit-spoken-language-datasets)
- [IISc LEAP-NISP L2](https://www.kaggle.com/datasets/kunalkumarsahoo/iisc-leap-nisp-l2)
- [DASEE speech corpora](https://www.kaggle.com/datasets/abigailcopiaco/daseedataset)
- [Combined Telugu speech clips](https://www.kaggle.com/datasets/nikjames/combined-dataset) — result description says clips from OpenSLR and Mozilla Common Voice; likely overlaps existing public speech corpora.
- [Agriculture audio in Telugu](https://www.kaggle.com/datasets/gparipurna/agri-audio-dataset-telugu) and [Telugu agriculture WAV data](https://www.kaggle.com/datasets/gparipurna/agri-dataset-telugu-wav)
- [Telugu TTS dataset (`eswaravardhan`)](https://www.kaggle.com/datasets/eswaravardhan/telugu-tts-dataset)
- [Telugu female TTS](https://www.kaggle.com/datasets/skywalker290/telugu-f) and [Telugu male TTS](https://www.kaggle.com/datasets/skywalker290/telugu-m)
- [SYSPIN Telugu male/female speech](https://www.kaggle.com/datasets/mer31506/syspin-telugu-male-female-hc)

### OCR, handwriting, and visual-language data

- [Telugu 6-vowel handwritten dataset](https://www.kaggle.com/datasets/syamkakarla/telugu-6-vowel-dataset)
- [Telugu handwritten letters](https://www.kaggle.com/datasets/pavankalyand515/data-telugu-handwritten)
- [Telugu handwritten characters (`gottumukkalamadhuri`)](https://www.kaggle.com/datasets/gottumukkalamadhuri/telugu-handwritten-dataset)
- [Telugu handwritten dataset (`sarath02003`)](https://www.kaggle.com/datasets/sarath02003/telugu-handwritten)
- [Telugu handwriting (`bbrluck324001`)](https://www.kaggle.com/datasets/bbrluck324001/telugu-hw-dataset)
- [Telugu manuscript data](https://www.kaggle.com/datasets/yvenkatasriramreddy/final-telugu-manuscript-data)
- [Telugu scans: document image/text pairs](https://www.kaggle.com/datasets/amancapy/telugu-scans)
- [Telugu scene-text validation set](https://www.kaggle.com/datasets/gottumukkalamadhuri/telugu-scene-text-iiit-val)
- [Telugu scene text (`srivarshachivukula5`)](https://www.kaggle.com/datasets/srivarshachivukula5/telugu-scene-text)
- [IndicSTR12 scene-text recognition](https://www.kaggle.com/datasets/prathmeshzade/indicstr12-indic-scene-text-recognition)
- [Telugu HQA-1700 handwriting images](https://www.kaggle.com/datasets/maturipardhasaradhi/teluguhqa-1700-handwriting-images-with-ratings)
- [English/Hindi/Telugu text images](https://www.kaggle.com/datasets/akash034/english-hindi-telugu-text-images)

### Other Telugu-specific datasets

- [Telugu lyrics (`vamsipriyathamreddy`)](https://www.kaggle.com/datasets/vamsipriyathamreddy/telugu-lyrics) and [22,960 Telugu movie/private songs](https://www.kaggle.com/datasets/seshusai/22960-telugu-movie-and-private-songs) — likely overlap the Telugu songs/lyrics dataset already downloaded; check rights carefully.
- [Annamayya lyrical dataset](https://www.kaggle.com/datasets/pradeepmiriyala/annamayya-lyrical-dataset-telugu) — lyrics with genre/raga labels; check rights.
- [Telugu movie reviews](https://www.kaggle.com/datasets/boffinbot/telugu-movie-reviews) — sentiment/text candidate.
- [Telugu word and spelling resources](https://www.kaggle.com/datasets/raghunandan9605/telugu-vocab), [Telugu WordNet](https://www.kaggle.com/datasets/laharikethu/wordnet-te), and [Telugu tokenizer](https://www.kaggle.com/datasets/raghunandan9605/telugu-tokenizer).
- [Telugu dialect/emotion dataset](https://www.kaggle.com/datasets/auttribe/telugu-language-nlp-classification-dataset) — inspect whether it contains actual labeled text/audio or model outputs.
- [Telugu chatbot conversations](https://www.kaggle.com/datasets/sudheerabai1571/chatbot1) — inspect provenance, personal information, and quality.

## Search results that need extra caution

- Several results are named only `telugu`, `telugu-data`, `telugu-dataset`, or similar, with little or no description. Examples include [Lahari Kethu](https://www.kaggle.com/datasets/laharikethu/telugu), [Sriram Gugulothu](https://www.kaggle.com/datasets/sriramgugulothu/telugu), [Shivateja18](https://www.kaggle.com/datasets/shivateja18/telugu), [Arya Umesh](https://www.kaggle.com/datasets/aryaumesh/telugu), [Dharavath Ramsingh](https://www.kaggle.com/datasets/dharavathramsingh/telugu), [Padakanti Sai Prasad](https://www.kaggle.com/datasets/padakantisaiprasad5/telugu), and [Guttula Swamy](https://www.kaggle.com/datasets/guttulaswamy/telugu). Treat these as **inspect manually**, not download-ready recommendations.
- Results with `finetuned`, `model`, `checkpoint`, or `ckpt` in the name may be model weights rather than source data. They are excluded from the main candidate recommendations unless the dataset page proves they contain useful raw training data.
- Numerous search hits only mention Telugu in a multilingual list or in unrelated descriptions (movies, businesses, sports, etc.); they were not treated as Telugu-language data candidates.
- A cluster of `jayarajmaitreyaa/adaption-telugu-*` listings advertises domain-specific medical, emergency, agriculture, and public-service reasoning data. Inspect provenance, synthetic-data generation, factual safety, and intended use before considering these.

## Already downloaded / likely overlaps

The following are already present from the Hugging Face downloads and should be checked for duplication before downloading Kaggle copies:

- Telugu news: `SuryaKrishna02/aya-telugu-news-articles`; likely overlap with some Kaggle Telugu news/newspaper listings.
- Telugu songs/lyrics: `Akashpalli/Telugu_songs_lyrics`; likely overlap with general lyric datasets.
- Telugu TTS: `arpit-tiwari/syspin-telugu-tts`; compare against Kaggle SYSPIN/TTS copies.
- Telugu books: the Hugging Face `community-datasets/telugu_books` repository is only a loader/README. The Kaggle `sudalairajkumar/telugu-nlp` corpus is the identified external data source and is **not downloaded yet**.

## Before downloading

1. Open the Kaggle dataset page and record its current total download size and file list.
2. Check the dataset's license and source permissions, especially for books, news, songs, audio, and scraped web data.
3. Check whether Kaggle login/API credentials are required and whether the download is still available.
4. Compare contents and checksums with the datasets already stored under `E:\huggingface_datasets\telugu`.
5. Prioritize smaller, clearly licensed, non-duplicate datasets first; audio, OCR images, and web corpora may be large.
