"""The single-speaker training records of MT-Sidon (see the README of scripts/mtsidon/data).

* units: levels, speech runs, the units of one speaker's speech and the rendering of a planned track;
* pause_types: the per-chunk pause settings (pause_types.json);
* degrade: the per-track degradation chain and the making of one record's samples;
* screen_expresso: the gate screen of Expresso's improvised conversations;
* index_corpora: the index and PCM cache of the seven corpora read from tar.gz files;
* produce_monologues: the eight corpora's samples (produce, verify, pack);
* produce_utterances: the FLEURS-R samples, one utterance per sample.

Entry points put this directory's parent and scripts/dialoguesidon2/data on sys.path, so these modules are imported
as `single.<name>` and the shared DialogueSidon2 helpers as `sim.base` and `producer.degradations`.
"""
