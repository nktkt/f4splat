#!/bin/bash
# Evaluate F4Splat on RE10K or ACID

set -e

CHECKPOINT=${1:?"Usage: $0 <checkpoint_path> [dataset]"}
DATASET=${2:-"re10k"}
DATA_ROOT=${DATA_ROOT:-"./data"}
OUTPUT_DIR=${OUTPUT_DIR:-"./eval_output/${DATASET}"}

python -m f4splat.eval \
    --checkpoint "$CHECKPOINT" \
    --dataset "$DATASET" \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --image-size 256 \
    --n-views 8 16 24 \
    --batch-size 1
