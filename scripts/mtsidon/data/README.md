# MT-Sidon training data

This directory holds the code that produced the single-speaker training data of MT-Sidon, and it says where the
rest of the training data comes from. MT-Sidon is trained on mixtures of one to four speakers. The training data
has five roots:

| Root | Speech | Records | Recipe |
| --- | --- | --- | --- |
| telephone conversations | CallHome (German, English, Japanese, Spanish, Mandarin) and Fisher English, restored with Sidon v0.1 | two-speaker conversation windows of 120 s | [`../../dialoguesidon2/data/README.md`](../../dialoguesidon2/data/README.md), "The base root"; writer name `dialogue_24k_120s` |
| OpenYap-1k | per-speaker tracks of two-party conversations, restored with Sidon v0.1 | the same | the same README, "OpenYap-1k"; writer name `openyap_24k_120s` |
| Basis Conversations 1500 | per-speaker tracks of 2-28-party conversations, one pair per window, restored with Sidon v0.1 | the same | the same README, "Basis Conversations 1500"; writer name `basis_24k_120s` |
| single-speaker, eight corpora | LibriTTS-R, VCTK, EARS, JVS, Expresso, BibleTTS, Hi-Fi-CAPTAIN and JSUT; clean speech, not restored | one-speaker samples of 30 s | this directory: `run/single.sh` |
| single-speaker, FLEURS-R | FLEURS-R, training split; one utterance per sample | one-speaker samples of 30 s | this directory: `run/single.sh fleurs` |

The three conversation roots are exactly the training shards that the DialogueSidon2 data recipes make, and nothing
is added to them here. The fourth root of that README (SIM, simulated two-speaker conversations) is not used.
Validation reads the `valid` shards of OpenYap-1k and of Basis Conversations 1500 and no single-speaker shards.

The training cuts the conversation records into 30 s segments and stacks segments of different conversations into
mixtures of one to four speakers (`config/data/mtsidon.yaml`). The single-speaker roots give it samples that hold
one speaker for certain: read and acted speech of known speakers, and single utterances.

```
scripts/mtsidon/data/
  single/     the single-speaker pipeline
    index_corpora.py       index of the seven corpora other than LibriTTS-R
    screen_expresso.py     gate screen of Expresso's conversations
    produce_monologues.py  the eight corpora: produce, verify, pack
    produce_utterances.py  FLEURS-R
    degrade.py             the degradation of one track
    pause_types.py/.json   the pause settings of a chunk of speech
    units.py               levels, speech runs, speech units, rendering of a track
  run/        single.sh (sources ../../dialoguesidon2/data/run/env.sh)
```

Paths in this README are relative to `scripts/mtsidon/data/`, except `config/`, `src/` and `tests/` at the top of
the repository and paths that start with `../`.

## Sampling shares in training

One number u ~ U(0, 1) is drawn per training sample (`single_speaker_sources` in `config/data/mtsidon.yaml`):

| u | Share | Sample |
| --- | --- | --- |
| u < 0.10 | 10 % | a single-speaker sample of one of the eight corpora, the corpus drawn in proportion to its weight |
| 0.10 ≤ u < 0.25 | 15 % | a single-speaker FLEURS-R sample |
| otherwise | 75 % | the next stacked mixture of the three conversation roots (one to four speakers) |

The eight weights and the share of the 10 % that each corpus gets:

| Source | Weight | Share |
| --- | --- | --- |
| LibriTTS-R | 151,948 | 48.62 % |
| VCTK | 52,998 | 16.96 % |
| EARS | 51,991 | 16.64 % |
| JVS | 47,975 | 15.35 % |
| Expresso | 3,412 | 1.09 % |
| BibleTTS | 1,924 | 0.62 % |
| Hi-Fi-CAPTAIN | 1,812 | 0.58 % |
| JSUT | 436 | 0.14 % |

A corpus is drawn by its weight, not by its number of samples. The production only makes sure that every source
has at least as many samples as its weight (see "Amounts of the released data").

## Reproducibility

Unlike the conversation producer, the single-speaker production is **seeded end to end**. Every random draw comes
from a fixed seed and a name:

* the eight corpora: seed 20261201 and the chunk's key `full/p<pass>/<corpus>/<speaker>/<first>-<last utterance>`
  (or `.../ch<channel>` for a conversation channel); the order of the chunks in blocks and of the samples in the
  packed tars uses seed 0;
* FLEURS-R: seed 20261124 and the member's name in its input tar.

A rerun gives the same samples when it has the same inputs. The samples depend on:

* the indexed audio and the order of a speaker's utterances (LibriTTS-R: by chapter, paragraph and sentence; the
  other corpora: by member name);
* the names of the FLEURS-R members;
* the noise shards: their sorted paths and the order of the files inside each of them;
* `single/pause_types.json`;
* the library versions (PyTorch, torchaudio, pyroomacoustics, NumPy, SciPy), because resampling and the room
  simulation are not bit-exact across versions;
* the FFmpeg libraries and their mp3 encoder, for the tracks that the mp3 step encodes.

They do not depend on the number of tasks or processes.

Each stage writes a record of its settings and counts next to its outputs, and stops at outputs made with other
settings.

## Requirements

* The Sidon environment of this repository (`pyproject.toml`). `run/single.sh` puts `src/`, this directory and
  `../../dialoguesidon2/data/` on `PYTHONPATH`: the degradations import `sidon` and the DialogueSidon2 producer's
  functions, and the units use helpers of its simulated conversations.
* pyroomacoustics with a C++ runtime that matches its compiled extension.
* torchaudio whose FFmpeg extension loads: the shared libraries of FFmpeg 4, 5 or 6 with an mp3 encoder, and
  every library they depend on, must be found at run time (the mp3 step uses `torchaudio.io.AudioEffector`). An
  encoder error stops the run. Check the five mp3 settings before a run, from the top of the repository:
  `PYTHONPATH=src python scripts/dialoguesidon2/data/producer/preflight.py --out preflight.json`.
* soundfile, scipy, numpy.
* Noise shards: `*.tar.gz` files anywhere below `NOISE_DIR`, whose members are `.flac` or `.wav` files at any
  sample rate (the first channel is used). The released data used the noise shards of the conversation producer.
* CPUs only. No stage uses a GPU, and no corpus is restored.

`run/single.sh` sources `../../dialoguesidon2/data/run/env.sh`, which provides `PYTHON`, `PROCESSES`, `SCRATCH` and
`LOG_DIR` and sets `OMP_NUM_THREADS=1`. Keep one thread per process: the stages fork their workers.

The scripts submit no jobs; wrap each stage in your scheduler's job script. `produce` and `fleurs` can be resumed:
finished blocks and shards are skipped and unfinished ones are redone.

## The corpora

`CORPORA_DIR` holds one folder of `tar.gz` files per corpus. Members are `.wav` or `.flac` files at any sample
rate; a name may carry a further suffix, as in `<file>.wav.audio.wav`. A member's path gives its speaker, so pack
each release with its own folder structure. LibriTTS-R is read from its own directory (`LIBRITTS_DIR`), in the
layout of the simulated conversations of the DialogueSidon2 recipe.

| Corpus | Source | Licence | Input | Members used | Speaker |
| --- | --- | --- | --- | --- | --- |
| LibriTTS-R | Koizumi et al., 2023; https://www.openslr.org/141/ | CC BY 4.0 | `LIBRITTS_DIR/<subset>/data-NNNNN.tar.gz`, subsets train-clean-100, train-clean-360, train-other-500 (`../../dialoguesidon2/data/sim/pack_libritts.py` writes this layout) | `<spk>/<chapter>/<utt>.wav.audio.wav` | `<spk>` |
| VCTK | Yamagishi et al., 2019 (version 0.92) | check the dataset's licence | `vctk/data-*.tar.gz` | `<any>/<speaker>/<file>_mic1.flac`, for example `wav48_silence_trimmed/p225/p225_001_mic1.flac`; other microphones are left out | `<speaker>` |
| EARS | Richter et al., 2024 | check the dataset's licence | `ears/data-*.tar.gz` | `<speaker>/<file>.wav`, for example `p001/emo_adoration_freeform.wav`; files whose names start with `vegetative`, `nonverbal` or `melodic` are left out | `<speaker>` |
| JVS | Takamichi et al., 2020 (version 1) | check the dataset's licence | `jvs_ver1/data-*.tar.gz` | `<speaker>/parallel100/...` and `<speaker>/nonpara30/...`; whispered and falsetto speech are left out | `<speaker>` |
| Expresso | Nguyen et al., 2023 | check the dataset's licence | `expresso/data-*.tar.gz` | read speech `<a>/<b>/read/<speaker>/.../<file>.wav`, for example `expresso/audio_48khz/read/ex01/confused/base/ex01_confused_00001.wav`; stereo conversations `<a>/<b>/conversational/<pair>/<style>/<file>.wav` that pass the screen | `<speaker>`; a conversation gives each channel as one speaker |
| BibleTTS | Meyer et al., 2022 | check the dataset's licence | `bibleTTS/<language>/train/data-*.tar.gz` | every file | one per language |
| Hi-Fi-CAPTAIN | Okamoto et al., 2023; https://ast-astrec.nict.go.jp/en/release/hi-fi-captain/ | check the dataset's licence | `hifi-captain/<en-US or ja-JP>/<female or male>/<subset>/data-*.tar.gz`, the subsets whose names start with `train` | every file | the voice (per language) |
| JSUT | Takamichi et al., 2020 (version 1.1) | check the dataset's licence | `jsut_ver1.1/**/data-*.tar.gz` | every file | one |
| FLEURS-R | Ma et al., 2024; training split | check the dataset's licence | `FLEURS_DIR/data-*.tar.gz` | `<language>/.../<id>.wav`, for example `th_th/train/train/<id>.wav.audio.wav` | none: one utterance per sample |

"Check the dataset's licence" means that no licence is stated here for the corpus: read each corpus's terms before
you use it. You need to obtain every corpus yourself, and this recipe ships none of their data.

The eight corpora form eight sources. Hi-Fi-CAPTAIN's two languages are one source (`hfc`), and Expresso's read
speech and conversations are one source (`expresso`).

## Stages

`SINGLE_WORK` receives all outputs. Run the stages in this order:

```
export SINGLE_WORK=... LIBRITTS_DIR=... CORPORA_DIR=... NOISE_DIR=... FLEURS_DIR=...
bash run/single.sh index-libritts   # CPU; skip it with LIBRITTS_INDEX=<the index of run/sim.sh index>
bash run/single.sh screen           # CPU, decodes Expresso's conversations
bash run/single.sh index            # CPU, decodes every utterance of the seven corpora
TASK=0 TASKS=4 bash run/single.sh produce    # CPU; once per task: TASK=0..3
bash run/single.sh verify
bash run/single.sh pack
TASK=0 TASKS=2 bash run/single.sh fleurs     # CPU; once per task: TASK=0,1
bash run/single.sh fleurs-check
```

The released data was made with 4 `produce` tasks and 2 `fleurs` tasks of 32 processes each (`PROCESSES=32`), and
`pack` with 8 processes (`PACK_PROCESSES`, the default). The numbers of tasks and processes do not change the
samples; use one `TASKS` value for all tasks of a run.

1. **index-libritts** (`../../dialoguesidon2/data/sim/index_libritts.py run|merge`). The index of the simulated
   conversations: per utterance the edge trim, the active level and the trimmed 24 kHz samples. Only its rows
   marked usable are used. Writes `$SINGLE_WORK/libritts_index/`.
2. **screen** (`single/screen_expresso.py`). An Expresso conversation is stereo at 48 kHz with one speaker per
   channel, and each channel is gated: it is digital zero while its speaker is silent. Per file the stage
   measures:
   * `zero_share`: per channel, the share of 10 ms frames that are exactly zero;
   * `both_open_share`: the share of frames in which neither channel is all zero;
   * `rho_both_open`: the peak normalised cross-correlation of the channels (16 kHz, 150-3,800 Hz 4th-order
     band-pass, lags within 50 ms) over the frames where both are open, on at most 60 s of them; NaN with under
     1 s of such frames;
   * `edges`: per channel, for zero runs of at least 50 ms, the share whose neighbouring frame is within 20 dB of
     the channel's 95th-percentile frame level (`cut_share`: the frame before the run; `onset_share`: the frame
     after it).

   Writes `$SINGLE_WORK/expresso_screen.json`. The index applies the thresholds below.
3. **index** (`single/index_corpora.py run`). Every kept utterance is mixed to mono, resampled to 24 kHz, set to
   an active level of -26 dBFS (peaks above 0.99 scaled down) and stored as int16. A kept conversation keeps its
   two channels, each levelled by itself. Writes `$SINGLE_WORK/corpora_index/` (`index.tsv`, `summary.json`,
   `pcm/`, `rows/`). A folder with an `index.tsv` is closed: build a changed index in a new folder.
4. **produce** (`single/produce_monologues.py produce`). Renders the blocks of one task to
   `$SINGLE_WORK/parts/<source>/<block>.tar` and `<block>.json` (see "How a chunk becomes samples").
5. **verify** (`single/produce_monologues.py verify`). Writes `$SINGLE_WORK/verify_report.json` and exits 1 on any
   problem. It checks that:
   * every index row is in exactly one chunk per pass, and no audio is listed twice;
   * every block is done, and every unit was placed in full;
   * each corpus lost at most 1 % of its utterances (no unit found) and at most 1 % of its placed speech (in
     dropped samples);
   * no speaker with at least 2 s placed per pass is without samples;
   * every source has at least as many samples as its weight.
6. **pack** (`single/produce_monologues.py pack`). Runs verify's check, then writes each source's samples in a
   fixed random order to tars of equal size: `$SINGLE_WORK/shards/single/<source>/mf-<source>-NNNNN.tar`,
   `manifest.tsv` (sample, tar, speaker, seconds of speech) and, last, `_packed.json`. A source gets 256 x k tars
   of about 200 samples, at most 768: the training reads with 256 readers (32 processes x 8 workers), and each
   reader needs its own tars of every source. The parts are not needed after `pack`.
7. **fleurs** (`single/produce_utterances.py`). One tar per input shard:
   `$SINGLE_WORK/shards/fleursr/<shard>.tar`, with a manifest `<shard>.tsv` and the counts `<shard>.json`.
8. **fleurs-check** (`single/produce_utterances.py --check`). Exits 1 unless every input shard has its three
   files, no other tar is there, every utterance was written or dropped for too little speech, and the headers of
   every tar give the counted samples with exactly their three members.

Give the training the eight folders `$SINGLE_WORK/shards/single/<source>` as the eight `choices` of the first
single-speaker source, in the order of `config/data/mtsidon.yaml`, and `$SINGLE_WORK/shards/fleursr` as the second
source.

### How a chunk becomes samples

A **chunk** is about 240 s of consecutive utterances of one speaker, in the index's order (a speaker's last chunk
under 60 s joins the one before it), or one channel of an Expresso conversation. A source is rendered in several
**passes** over all its chunks. Each pass draws its own pause type, pauses and degradations, so a small corpus
gives many differently degraded samples of the same speech. Per source and pass the chunks are shuffled and
grouped into blocks of 16; task t of n renders every n-th block from block t.

1. **Pause type** (`single/pause_types.py`). With probability 0.8 one of the 5,900 listed types of
   `pause_types.json` is drawn by its weight, otherwise a type from broad ranges. A type says:
   * the pause that separates two speech units: 0.2, 0.3, 0.45, 0.6 or 1.0 s;
   * the longest pause kept inside a read utterance: none, 0.3 or 0.15 s (longer pauses are shortened to 50-100 %
     of this value);
   * the longest unit: 15, 6 or 3 s (longer speech runs are split at their quietest 100 ms);
   * the pause between two units in the record: exponential with a mean of 0.1-4 s (log-uniform in the broad
     ranges), of which a share of 0-50 % is replaced by lapses of 2-15 s; at least 0.05 s.
2. **Units**. A read speaker's utterances are joined with 1 s of silence. Their speech runs, joined across gaps
   shorter than the type's unit pause up to the type's longest unit, are the units. A conversation channel gives
   its speech runs as units. Speech is measured by energy: 10 ms frames above max(95th percentile - 30 dB,
   -55 dBFS), runs merged across gaps under 0.3 s, at least 0.15 s long, padded by 0.1 s.
3. **Records** of 120 s. The units follow one another from a random unit on, each once, separated by pauses drawn
   from the type. A record starts after at most 2 s of silence. A unit cut by a record's end continues at the
   start of the next record (with a 50 ms fade-out at the cut). The chunk's last record is filled up with the
   chunk's units once more, unless the chunk has under 60 s of units: noise and clipping are set from the whole
   record, so a mostly empty record would be degraded differently. The repeats are not counted as coverage.
4. **Type acceptance**. A type that spreads the chunk over r records is kept with probability 1 / r; otherwise
   another type is drawn (at most 500 draws). Types with long pauses need more records, and this keeps each
   type's share of the records at its draw probability.
5. **Degradation** of each record (next section), then the mixture gain.
6. **Samples**. The record is cut into four samples of 30 s. A sample whose clean target has under 1 s of speech
   is dropped. A record whose units are all digital zero is not rendered.

FLEURS-R (`single/produce_utterances.py`) has no speaker ids, so a sample holds one utterance. The utterance is
mixed to mono, resampled to 24 kHz, set to an active level of -26 dBFS (peak at most 0.99), cut to 30 s and placed
at a random offset in 30 s of silence. It is then degraded as one track of 30 s and dropped when its clean target
has under 1 s of speech.

### Degradations

`single/degrade.py` degrades one track with the chain of the conversation producer
(`../../dialoguesidon2/data/producer/degradations.py`, its legacy functions, imported from there). The track is
upsampled to 48 kHz, high-passed at 50 Hz and peak-normalised to 0.9. Each step is then applied with probability
0.5, in this order:

| Step | Parameters |
| --- | --- |
| reverberation | pyroomacoustics shoebox, RT60 ~ U(0.1, 1.0) s, sides U(2, 20) m, random source and microphone positions; the clean target becomes the direct path |
| additive noise | one noise file, repeated to the track's length, at SNR ~ U(-5, 20) dB |
| band limitation | through 8, 16, 22.05, 24, 44.1 or 48 kHz |
| clipping | lower quantile U(0, 0.1), upper quantile U(0.9, 1.0), over the samples that are not digital zero |
| mp3 | qscale 10, 8, 4, 2 or 1 |
| packet loss | 3 packets of U(20, 200) ms per 10 s |

The clean target and the degraded track are brought back to 24 kHz and each peak-normalised to 0.9. The
**mixture** is the degraded track times one gain, r ~ U(0.3, 0.7) times U(-5, 5) dB, scaled down when its peak
would pass 0.99 (over the whole record for the eight corpora). Clean target and mixture are therefore at different
levels, as the targets and mixtures of the conversation records are.

Five things differ from the conversation producer:

* **Seeds**: Python's `random` and PyTorch are seeded per track, so a track's degradation depends only on its
  seed, its audio and the noise files.
* **Packet loss** works on a copy of the degraded signal, so it never zeroes the clean target (the legacy
  function writes in place; see "Differences from the current `src/sidon/data/preprocess` code" in the
  DialogueSidon2 README).
* **Clipping** takes its quantiles over the samples that are not digital zero. A track of single-speaker units is
  digital zero between them. A speaker who talks in under about 10 % of a track has a 0.9 quantile of 0 over the
  whole track, and the producer's clipping would silence it.
* **Noise** is one whole file per track, taken in a seeded order: a random shard, a random skip of 0-15 files,
  then up to 4 files in the shard's order. The producer draws random crops through a shuffled stream.
* **mp3**: an encoder error stops the run. The producer's function returns the track unchanged on such an error.

The length alignment of the legacy band limitation and of the legacy mp3 step is kept: the degraded track may
shift or lose a few samples at its end, and it is padded or cut to the input length.

### Constants

| Constant | Value | Where |
| --- | --- | --- |
| seed of the eight corpora / of FLEURS-R | 20261201 / 20261124 | `SEED` |
| seed of the block order and of the packed order | 0 | `ORDER_SEED` |
| chunk length; shortest last chunk | 240 s; 60 s | `CHUNK_S`, `MIN_CHUNK_S` |
| chunks per block | 16 | `BLOCK` |
| passes: LibriTTS-R, VCTK, EARS, JVS | 2, 8, 4, 14 | `PASSES` |
| passes: Expresso, BibleTTS, Hi-Fi-CAPTAIN, JSUT | 1 | `PASSES` |
| record; sample | 120 s; 30 s | `units.WINDOW_S`, `units.PIECE` |
| silence before a record's first unit | U(0, 2) s | `LEAD_S` |
| least speech in a sample's target | 1.0 s | `MIN_ACTIVE_S` |
| active level of an utterance; peak cap | -26 dBFS; 0.99 | `units.LEVEL_DBFS` |
| share of types from the broad ranges | 0.2 | `pause_types.json` `broad_share` |
| Expresso screen: largest `cut_share` and `onset_share` of either channel | 0.05 | `screen_expresso.EDGE_MAX` |
| Expresso screen: largest `rho_both_open` (NaN passes) | 0.0304 | `screen_expresso.RHO_MAX` |
| verify: utterances without a unit; placed speech in dropped samples, per corpus | 1 %; 1 % | `LIMITS` |
| verify: placed speech per pass from which a speaker must have a sample | 2 s | `EMPTY_SPEAKER_S` |
| verify: fewest samples per source | its sampling weight | `MIN_SAMPLES` |
| packed tars per source | 256 x k of about 200 samples, at most 768 | `SLOTS`, `TAR_SAMPLES`, `MAX_TARS` |

The passes are the fewest that reach each source's weight in samples, with a margin taken from a trial run. The
Expresso correlation threshold is the largest value that was measured between channels of different recordings,
which cannot carry each other.

### Shard format

Every sample has three members, in the eight corpora's tars and in FLEURS-R's:

| Member | Content | Format |
| --- | --- | --- |
| `targets.flac` | the clean target | 24 kHz, 1 channel, PCM_16, 720,000 frames |
| `mixture.flac` | the degraded track times the mixture gain | 24 kHz, mono, PCM_16, 720,000 frames |
| `meta.json` | see below | JSON |

Keys are `mf-<source>-p<pass>-<block>-<n>` for the eight corpora and `fr-<shard>-<n>` for FLEURS-R. The training
loader (`decode_rendered` in `src/sidon/mtsidon/data.py`) reads the three members and, of `meta.json`, the field
`active`.

Fields of `meta.json` (lists have one entry per speaker, so one entry here):

| Field | Content |
| --- | --- |
| `n`, `active` | 1, `[true]` |
| `seconds`, `runs` | the measured speech in the target: its seconds and its runs (start, end in s) |
| `planned` | the spans in which units were placed (start, end in s within the sample) |
| `chain`, `seeds` | the degradation steps that were applied, and the track's seed |
| `weights`, `weights_scope` | the mixture gain; `record` (one gain per 120 s record) or `piece` (FLEURS-R) |
| `record`, `piece` | the record's name and the number of the sample in it (0-3; 0 for FLEURS-R) |
| `speakers` | `<corpus>:<speaker>`, `expresso_conv:<file>:ch<channel>` or `fleursr:<language>:<id>` |
| `timing`, `degradation`, `clip` | `full-coverage` or `single-utterance`; `per-speaker`; `speech-quantiles` |
| `type`, `events`, `type_attempts`, `chunk`, `counted_spurts` | eight corpora only: the pause type and its number of draws, the number of placed units, the chunk's key, and the placed units that count as coverage |
| `lang` | FLEURS-R only: the language folder |

## Amounts of the released data

The eight corpora, as indexed and as packed (40,917 chunks over all passes, 488,830 samples, 4,073.6 h of 30 s
samples):

| Source | Index | Speakers | Indexed hours | Passes | Samples | Tars | Speech hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LibriTTS-R | 354,729 utterances (after the edge trim) | 2,311 | 552.18 | 2 | 217,740 | 768 | 1,050.71 |
| EARS | 15,943 utterances | 107 | 96.35 | 4 | 70,132 | 256 | 319.46 |
| VCTK | 44,455 utterances | 110 | 41.62 | 8 | 68,403 | 256 | 224.29 |
| JVS | 12,997 utterances | 100 | 26.22 | 14 | 55,984 | 256 | 270.36 |
| BibleTTS | 127,231 utterances, 6 languages (Akuapem Twi, Asante Twi, Ewe, Hausa, Lingala, Yoruba) | 6 | 357.64 | 1 | 54,684 | 256 | 274.80 |
| Hi-Fi-CAPTAIN | 26,792 English and 37,714 Japanese utterances | 2 + 2 | 28.70 + 45.18 | 1 | 12,852 | 256 | 62.04 |
| Expresso | 11,615 read utterances and 284 of 339 conversations | 4, and 568 conversation channels | 11.26, and 25.36 of conversations (two channels each) | 1 | 7,023 | 256 | 34.22 |
| JSUT | 7,696 utterances | 1 | 10.27 | 1 | 2,012 | 256 | 9.12 |

Speech hours are the measured speech in the clean targets; the rest of a sample is pause. In the released data,
88 LibriTTS-R and 28 JVS utterances (counted over all passes) gave no unit, and three LibriTTS-R speakers (2085,
4071, 5688) have no sample: each has under 2 s of placed speech per pass.

FLEURS-R: 483 input shards, 248,118 utterances with 879.63 h of audio; 248,075 samples written (2,067.3 h of 30 s
samples, 559.77 h of speech), 43 utterances dropped for too little speech, none longer than 30 s.

## Differences from the runs that produced the data

The planning, the rendering and the parameters are unchanged. These things differ:

* **Fixed settings**: the original scripts took the seeds, the least speech per sample, the sources to render and
  a share of FLEURS-R utterances to keep as options. The released data used the values that are fixed here (all
  eight sources, every FLEURS-R utterance). Diagnostic steps that wrote no samples (an estimate of the samples
  per pass, and reports of how often the units were used) are not included.
* **Pause types**: the original read the types from the record of a turn-taking model, of which a one-speaker
  sample uses the pause values only. `single/pause_types.json` holds those values of every listed type, the
  weights, the share of broad types and three reference profiles. The model's other values are still drawn and
  dropped, in the original order, so the random stream of a chunk is the one of the original.
* **One-speaker code**: the planning and rendering of a one-speaker record are written out by themselves
  (`single/units.py`, `single/produce_monologues.py`); the original called more general functions.
* **`meta.json`**: the released samples carry two more fields with constant values (`scene`, `room`), and their
  `type` field lists every value of the turn-taking model. The training reads neither.
* **Inputs as arguments**: the indexes, the corpora, the noise shards and the outputs are arguments instead of
  fixed paths. The settings record of the parts (`_settings.json`) names the files of this recipe, so parts of
  the original runs are not accepted: start from empty work directories.
* **Corpora index**: the released data's index was built with an earlier revision of the index script. The
  revision here adds checks (a tar without rows stops the merge, the stored audio must have the length of its
  rows, a run stops when no tar finishes within an hour) and writes every file through a temporary name. The
  rows, their order and the audio are the same.
* **Expresso screen**: the original screen also estimated the direction and delay of leakage and ran control
  pairs of channels from different recordings, from which the correlation threshold comes. Only the measurements
  that decide which conversations are kept are included, and the threshold ships as a number.
* **Job scripts**: the scheduler scripts are not included. The original jobs set `OMP_NUM_THREADS=1`, as
  `run/env.sh` does.

## Equivalence checks

The checks below cover the index stages and the seeded draws, not the audio of the samples.

### On the real corpora

Two index stages were run on the real corpora and compared with the released data's index.

| Part | What ran | Compared with | Result |
| --- | --- | --- | --- |
| Expresso screen | `screen_expresso.py` on all 339 conversation files | every measure of every file against the original report; the kept files against the conversations of the released data's index | identical; 284 kept, the same files |
| corpora index | `index_corpora.one_tar` on 11 tars: Expresso (4 tars with 13 kept conversations), VCTK, EARS, JVS, JSUT, Hi-Fi-CAPTAIN (English and Japanese) and BibleTTS | the rows and the stored audio of these tars in the released data's index | identical |

### On the metadata of the released data

Seeded draws were compared with index tables, `meta.json` members, manifests and summaries of the released data,
without decoding audio. "Port's functions" means that the functions of this directory were called on the released
data's tables. "Restated draws" means that a check script repeated the draws as the code here makes them.

| Part | Compared with the released data | How | Result |
| --- | --- | --- | --- |
| work list | chunks over all passes (40,917) and blocks per source, from the released data's two indexes; for 216 samples of all eight sources, the block that holds the sample's chunk against the block in the sample's key | port's functions (`Speakers`, `work_list`, `blocks`, `chunk_key`, `index_rows`) | identical |
| pause types | the first type draw of the chunks of 46 samples whose type was kept at the first draw (34 listed and 12 broad types), all six values | port's functions (`pause_types.draw_type` with the shipped table) | identical |
| seeds, mixture gains, steps applied | 116 samples of four sources and 40 FLEURS-R samples | restated draws | identical |
| packing | the tar and the place of every sample of JSUT, Expresso, Hi-Fi-CAPTAIN and VCTK against the released manifests | restated draws, with the port's `tar_count` and `ORDER_SEED` | identical |

### Not verified

* `verify` and `pack` on real parts. The packing order was compared by restated draws only.
* A whole production (all blocks and shards).
* The LibriTTS-R index: it was not rerun here. It is `../../dialoguesidon2/data/sim/index_libritts.py`, which
  that recipe compared with the original (identical).
* `index_corpora.py merge` on the real corpora, and the tars of the index that were not rerun (798 of 809).
* `run/single.sh`: it has no counterpart in the original runs and was syntax-checked only.
* Other library versions than those of the original runs.

## Tests

```
PYTHONPATH=src python -m unittest discover -s tests -p 'test_mtsidon_data_single.py'
```

The tests use synthetic data only: small corpora in the layouts above, a LibriTTS-R index, FLEURS-R-like shards
and one noise shard. They cover:

* the Expresso screen and its rule;
* the corpora index: the members and speakers each corpus's rule chooses, levels, the row order, and the faults
  that stop a merge;
* the work list: chunks, passes, blocks and tasks;
* the pause types: the shipped table, the draw's determinism and the acceptance by the number of records;
* the plan of a chunk's records: every unit once, the fill of the last record, a unit cut by a record's end;
* a chunk's samples: exact repetition for one seed, the three members, and the shapes the training loader gives
  them (`decode_rendered`, when `sidon` can be imported);
* `produce` in two tasks, `verify` and its faults, `pack` (every sample once, equal tars, manifest order, a second
  packing);
* the FLEURS-R production, its rerun and its check;
* the noise order and the clipping of a sparse track.

The stage tests replace the degradation chain by a stub. The tests of the chain itself need pyroomacoustics and
are skipped when it cannot be loaded. They cover seeded repetition, packet loss that leaves the target whole, the
mp3 step (it encodes) and the stop at an encoder error. The tests that apply the mp3 step are skipped when
torchaudio cannot encode mp3.

## Licences and attribution

* **Conversation roots**: see "Licences and attribution" in the DialogueSidon2 README. CallHome and Fisher need
  your own LDC licences. Basis Conversations 1500 and anything derived from it must not be redistributed.
* **LibriTTS-R**: Koizumi et al., 2023, CC BY 4.0.
* **VCTK** (Yamagishi et al., 2019), **EARS** (Richter et al., 2024), **JVS** and **JSUT** (Takamichi et al.,
  2020), **Expresso** (Nguyen et al., 2023), **BibleTTS** (Meyer et al., 2022), **Hi-Fi-CAPTAIN** (Okamoto et al.,
  2023) and **FLEURS-R** (Ma et al., 2024): check each dataset's licence. You need to obtain each corpus under its
  own terms, and this recipe ships none of their data.
* **`single/pause_types.json`**: parameters of a turn-taking model. What it is derived from:
  * the listed types are parameter sets that were drawn at random from the broad ranges and kept, with a weight,
    when simulated conversations made with them matched timing statistics (silence, overlap, speaker dominance,
    switches and backchannels per minute) of conversation windows of the AMI Meeting Corpus, of the restored
    CallHome and Fisher conversations and of OpenYap-1k;
  * two of the three reference profiles are four event probabilities each, fitted to AMI and to the CallHome and
    Fisher conversations; the third holds the CallHome defaults of the FastMSS conversation simulator (Polok et
    al.), whose exponential pause model the types follow.

  The file holds no audio, no transcripts and no value of a single conversation.
* **Noise**: the noise recordings are not part of this repository; use them under their own licences.
