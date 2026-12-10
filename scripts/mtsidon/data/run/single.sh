#!/bin/bash
# The single-speaker training shards of MT-Sidon, stage by stage. Every stage is CPU only.
#
#   bash run/single.sh STAGE
#
# Stages, in order:
#   index-libritts  index LibriTTS-R's three train subsets ($LIBRITTS_INDEX) with the simulated conversations'
#                   scripts/dialoguesidon2/data/sim/index_libritts.py; skip it when that index already exists and
#                   set LIBRITTS_INDEX to it
#   screen          gate screen of Expresso's conversations ($SINGLE_WORK/expresso_screen.json)
#   index           index the other seven corpora ($SINGLE_WORK/corpora_index); decodes every utterance
#   produce         render the blocks of task $TASK of $TASKS of the eight corpora ($SINGLE_WORK/parts); run every
#                   task, each on its own machine or one after another, with one TASKS value for the whole run
#   verify          coverage check of the parts ($SINGLE_WORK/verify_report.json); exits 1 on any problem
#   pack            verify again, then pack each source into equal tars ($SINGLE_WORK/shards/single/<source>)
#   fleurs          render task $TASK of $TASKS of FLEURS-R ($SINGLE_WORK/shards/fleursr), one tar per input shard
#   fleurs-check    check the FLEURS-R shards against the input shards; exits 1 on any problem
#
# Variables: SINGLE_WORK (required), LIBRITTS_DIR (index-libritts), CORPORA_DIR (screen, index), NOISE_DIR (produce,
# fleurs), FLEURS_DIR (fleurs, fleurs-check), LIBRITTS_INDEX (default $SINGLE_WORK/libritts_index), TASK (default 0),
# TASKS (default 1), PACK_PROCESSES (default 8), plus those of scripts/dialoguesidon2/data/run/env.sh.
# The parts ($SINGLE_WORK/parts) are not needed after pack.
MT_DATA_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$MT_DATA_DIR/../../dialoguesidon2/data/run/env.sh"
stage=${1:?usage: $0 index-libritts|screen|index|produce|verify|pack|fleurs|fleurs-check}
require SINGLE_WORK
SINGLE="$MT_DATA_DIR/single"
libritts_index=${LIBRITTS_INDEX:-$SINGLE_WORK/libritts_index}
corpora_index="$SINGLE_WORK/corpora_index"
task=${TASK:-0}
tasks=${TASKS:-1}
processes=$(data_processes)
# The degradations import sidon from src/, and the scripts import each other from the two data directories.
export PYTHONPATH="$REPO_DIR/src:$DATA_DIR:$MT_DATA_DIR${PYTHONPATH:+:$PYTHONPATH}"
indexes=(--libritts-index "$libritts_index" --corpora-index "$corpora_index")
data_log "single_$stage"
case "$stage" in
  index-libritts)
    require LIBRITTS_DIR
    "$PYTHON" "$DATA_DIR/sim/index_libritts.py" --libritts "$LIBRITTS_DIR" --out "$libritts_index" run \
      --processes "$processes"
    "$PYTHON" "$DATA_DIR/sim/index_libritts.py" --libritts "$LIBRITTS_DIR" --out "$libritts_index" merge
    ;;
  screen)
    require CORPORA_DIR
    "$PYTHON" "$SINGLE/screen_expresso.py" --expresso "$CORPORA_DIR/expresso" \
      --out "$SINGLE_WORK/expresso_screen.json" --processes "$processes"
    ;;
  index)
    require CORPORA_DIR
    "$PYTHON" "$SINGLE/index_corpora.py" run --corpora "$CORPORA_DIR" --screen "$SINGLE_WORK/expresso_screen.json" \
      --out "$corpora_index" --processes "$processes"
    ;;
  produce)
    require NOISE_DIR
    "$PYTHON" "$SINGLE/produce_monologues.py" produce "${indexes[@]}" --noise "$NOISE_DIR" \
      --parts "$SINGLE_WORK/parts" --task "$task" --tasks "$tasks" --processes "$processes"
    ;;
  verify)
    "$PYTHON" "$SINGLE/produce_monologues.py" verify "${indexes[@]}" --parts "$SINGLE_WORK/parts" \
      --report "$SINGLE_WORK/verify_report.json"
    ;;
  pack)
    "$PYTHON" "$SINGLE/produce_monologues.py" pack "${indexes[@]}" --parts "$SINGLE_WORK/parts" \
      --out "$SINGLE_WORK/shards/single" --processes "${PACK_PROCESSES:-8}"
    ;;
  fleurs)
    require NOISE_DIR FLEURS_DIR
    "$PYTHON" "$SINGLE/produce_utterances.py" --fleurs "$FLEURS_DIR" --noise "$NOISE_DIR" \
      --out "$SINGLE_WORK/shards/fleursr" --task "$task" --tasks "$tasks" --processes "$processes"
    ;;
  fleurs-check)
    require FLEURS_DIR
    "$PYTHON" "$SINGLE/produce_utterances.py" --fleurs "$FLEURS_DIR" --out "$SINGLE_WORK/shards/fleursr" --check
    ;;
  *)
    echo "Unknown stage $stage" >&2
    exit 2
    ;;
esac
echo "single $stage finished at $(date -Is)"
