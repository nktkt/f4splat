#!/bin/bash
# Train F4Splat with two-view setting
# Separate models for RE10K and ACID

set -e

NUM_GPUS=${NUM_GPUS:-8}
DATA_ROOT=${DATA_ROOT:-"./data"}
DATASET=${1:-"re10k"}  # "re10k" or "acid"
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/twoview_${DATASET}"}

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29501 \
    -m f4splat.train \
    --dataset "$DATASET" \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --max-iterations 18750 \
    --lr 2e-4 \
    --batch-images 128 \
    --image-size 256 \
    --two-view \
    --seed 42
