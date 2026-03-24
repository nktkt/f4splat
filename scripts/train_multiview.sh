#!/bin/bash
# Train F4Splat with multi-view setting on RealEstate10K
# Uses 8 GPUs with DDP

set -e

NUM_GPUS=${NUM_GPUS:-8}
DATA_ROOT=${DATA_ROOT:-"./data"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs/multiview_re10k"}

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    -m f4splat.train \
    --dataset re10k \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --max-iterations 15000 \
    --lr 2e-4 \
    --batch-images 24 \
    --image-size 256 \
    --seed 42
