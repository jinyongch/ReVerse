#!/bin/bash

TORCHRUN="${TORCHRUN:-torchrun}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 "$TORCHRUN" \
    --nproc_per_node=1 \
    --standalone \
    test.py \
    --backbone ViViT \
    --dataset "REVERSE" \
    --amp \
    --batch_size 4 \
    --temporal_size 32 \
    --max_duration 10 \
    "$@"
