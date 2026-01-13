#!/bin/bash

export PYTHONPATH=$(pwd)

CATEGORIES=(
  cloth
  grab_cube
  grab_cup
  grab_pencil
  grab_to_plate
  pull_plate
  push_box
  push_plate
  roll
  writing
)

GPUS=(4 5 6 7)

for i in "${!CATEGORIES[@]}"; do
    CATEGORY="${CATEGORIES[$i]}"
    GPU="${GPUS[$((i % ${#GPUS[@]}))]}"
    echo ">>> Launching CATEGORY=$CATEGORY on GPU=$GPU"

    CUDA_VISIBLE_DEVICES=$GPU \
    CATEGORY=$CATEGORY \
    python src/wan2_trainer_p1_with_first_frame.py --config=configs/train_p1.yaml --seed=1342 &
done

wait  # 等待所有任务完成
