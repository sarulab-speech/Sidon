#!/usr/bin/env bash
# Package a trained MT-Sidon model: the release checkpoint (model.safetensors + config.json) read by
# python -m sidon.mtsidon.infer. The diarizer's weights are not part of a release. The script reloads the release to
# check it against the checkpoint, which needs the diarizer's .nemo file: DIARIZER, else the hub's copy (downloaded).
# CPU is enough.
#
#   CHECKPOINT=runs/mtsidon/.../final.ckpt OUTPUT_DIR=release [DIARIZER=models/Nemotron-3-Diarization.nemo] \
#     bash scripts/mtsidon/export.sh
set -euo pipefail
: "${CHECKPOINT:?the MT-Sidon training checkpoint}"
: "${OUTPUT_DIR:?the release directory to write}"

python -m sidon.mtsidon.release --checkpoint "$CHECKPOINT" --out "$OUTPUT_DIR" ${DIARIZER:+--diarizer "$DIARIZER"}
