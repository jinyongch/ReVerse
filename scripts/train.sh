#!/bin/bash

TORCHRUN="${TORCHRUN:-torchrun}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 "$TORCHRUN" \
    --nproc_per_node=1 \
    --standalone \
    train.py \
    --project "REVERSE" \
    --backbone ViViT \
    --dataset "REVERSE" \
    --epochs 50 \
    --batch_size 8 \
    --temporal_size 32 \
    --max_duration 10 \
    --lr 3e-5 \
    --weight_decay 0.01 \
    --optimizer adamw \
    --scheduler cosine \
    --amp \
    "$@"
