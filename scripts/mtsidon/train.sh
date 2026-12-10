#!/usr/bin/env bash
# Train MT-Sidon (fully fine-tuned w2v-BERT 2.0 with speaker kernels and a readout head) on mixtures of one to four
# speakers, with the SSL-VAE stage checkpoint, its latent statistics and the diarizer's .nemo file. The released
# model: 4 nodes x 8 GPUs, 8 mixtures of 30 s per GPU, 100k steps.
#
#   VAE_CHECKPOINT=runs/ssl_vae/.../final.ckpt STATISTICS=runs/latent_statistics.pt \
#   DIARIZER=models/Nemotron-3-Diarization.nemo \
#   TRAIN_URLS=/data/fisher_callhome/train,/data/openyap/train,/data/basis/train \
#   VAL_URLS=/data/openyap/valid,/data/basis/valid \
#   CORPUS_URLS=$S/libritts_r,$S/vctk,$S/ears,$S/jvs,$S/expresso,$S/bibletts,$S/hifi_captain,$S/jsut \
#   FLEURS_URLS=$S/fleurs_r OUTPUT_DIR=runs/mtsidon \
#     bash scripts/mtsidon/train.sh [extra Hydra overrides]
#
# ($S: the single-speaker shard root.) CORPUS_URLS lists one shard directory per corpus, in the order of the weights
# of config/data/mtsidon.yaml. Every single-speaker directory needs at least GPUs x workers shards
# (data.datamodule.num_workers, 8 by default).
# Multi-node (run on every node; the defaults expect NNODES=4):
#   NNODES=4 NODE_RANK=<0..3> MASTER_ADDR=<host of rank 0> MASTER_PORT=29500 bash scripts/mtsidon/train.sh
# Resume with the extra override train.ckpt_path=<checkpoint>. The result is
# $OUTPUT_DIR/<run>/version_*/checkpoints/final.ckpt; package it with scripts/mtsidon/export.sh.
set -euo pipefail
: "${VAE_CHECKPOINT:?the SSL-VAE stage checkpoint}"
: "${STATISTICS:?the latent statistics file}"
: "${DIARIZER:?Nemotron-3-Diarization.nemo}"
: "${TRAIN_URLS:?comma-separated conversation shard directories}"
: "${VAL_URLS:?comma-separated validation shard directories}"
: "${CORPUS_URLS:?comma-separated single-speaker shard directories, one per corpus}"
: "${FLEURS_URLS:?comma-separated FLEURS-R shard directories}"
OUTPUT_DIR=${OUTPUT_DIR:-runs/mtsidon}
GPUS_PER_NODE=${GPUS_PER_NODE:-8}
NNODES=${NNODES:-4}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
export TOKENIZERS_PARALLELISM=false HYDRA_FULL_ERROR=1

IFS=, read -ra corpora <<< "$CORPUS_URLS"
if (( ${#corpora[@]} != 8 )); then
  echo "CORPUS_URLS needs 8 directories (one per corpus of config/data/mtsidon.yaml), not ${#corpora[@]}" >&2
  exit 1
fi
sources=("data.datamodule.single_speaker_sources.1.urls=[$FLEURS_URLS]")
for i in "${!corpora[@]}"; do
  sources+=("data.datamodule.single_speaker_sources.0.choices.$i.urls=[${corpora[$i]}]")
done

torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node="$GPUS_PER_NODE" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  -m sidon.mtsidon.train \
  "model.cfg.vae_checkpoint=$VAE_CHECKPOINT" "model.cfg.statistics_path=$STATISTICS" \
  "model.cfg.diarizer.checkpoint=$DIARIZER" \
  "data.datamodule.train_urls=[$TRAIN_URLS]" "data.datamodule.val_urls=[$VAL_URLS]" "${sources[@]}" \
  "train.trainer.devices=$GPUS_PER_NODE" "train.trainer.num_nodes=$NNODES" \
  "train.logger.save_dir=$OUTPUT_DIR" "hydra.run.dir=$OUTPUT_DIR/hydra" \
  "$@"
