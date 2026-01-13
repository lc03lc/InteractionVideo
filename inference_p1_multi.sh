#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="/raid/workspace1/lc/HumanAndRobot/Datasets/HumanAndRobot_split_category"
MODEL_P1_ROOT="/raid/workspace1/lc/HumanAndRobot/Output_Model/p1_first"
OUT_ROOT="/raid/workspace1/lc/HumanAndRobot/Output_Inference/test/p1_first"
INFER_SCRIPT="src/wan2_inference_p1.py"
CONFIG_PATH="configs/train_p1.yaml"
CUDA_ID="0"
NUM_FRAMES=150
STEPS=50
STEP_CKPT="step=5000.ckpt"

mkdir -p "$OUT_ROOT"
export PYTHONPATH="$(pwd)"

count=0
for A_dir in "$DATASET_ROOT"/*/; do
  A_name="$(basename "$A_dir")"
  robot_dir="$A_dir/robot"
  [[ -d "$robot_dir" ]] || { echo "[SKIP] $A_name: no robot dir"; continue; }

  mapfile -t txts < <(find "$robot_dir" -maxdepth 1 -type f -name '*.txt' | sort)
  [[ ${#txts[@]} -gt 0 ]] || { echo "[SKIP] $A_name: no txt"; continue; }

  # 随机挑一个
  prompt_file="${txts[$RANDOM % ${#txts[@]}]}"
  prompt="$(tr '\n' ' ' < "$prompt_file" | tr -s '[:space:]' ' ')"
  [[ -n "$prompt" ]] || prompt="$(basename "$prompt_file" .txt | tr '_' ' ')"

  lora_ckpt="$MODEL_P1_ROOT/$A_name/human_to_robot_p1_${A_name}/checkpoints/$STEP_CKPT"
  [[ -f "$lora_ckpt" ]] || { echo "[SKIP] $A_name: no ckpt $lora_ckpt"; continue; }

  out_dir="$OUT_ROOT/$A_name"
  mkdir -p "$out_dir"

  echo "[RUN] A=$A_name"
  CUDA_VISIBLE_DEVICES="$CUDA_ID" python "$INFER_SCRIPT" \
    --config "$CONFIG_PATH" \
    --lora_ckpt "$lora_ckpt" \
    --prompts "$prompt" \
    --output_dir "$out_dir" \
    --num_frames "$NUM_FRAMES" \
    --steps "$STEPS"

  count=$((count+1))
  [[ $count -ge 10 ]] && break
done

echo "完成，共运行 $count 个子目录。"
