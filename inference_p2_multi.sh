#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

# ========= 可配置区域 =========
export PYTHONPATH="$(pwd)"
PYTHON=python
INFER_PY=src/wan2_inference_p2_with_first_frame.py

MODEL_ID="/raid/share_model/Wan2.2-TI2V-5B-Diffusers"
COND_LORA="/raid/workspace1/lc/HumanAndRobot/Output_Model/p2_first_2/writing/human_to_robot_p2_writing/checkpoints_cond/step=20000.ckpt"  # 固定
DATA_ROOT="/raid/workspace1/lc/HumanAndRobot/Datasets/HumanAndRobot_split_category"
P1_ROOT="/raid/workspace1/lc/HumanAndRobot/Output_Model/p1_first"
OUT_ROOT="/raid/workspace1/lc/HumanAndRobot/Output_Inference/test/p2_first_2"

HEIGHT=224
WIDTH=416
NUM_FRAMES=150
FPS=30
GUIDANCE=5.0

# 要用的 GPU 列表（按需改）
GPUS=(4 5 6 7)
# ============================

mkdir -p "$OUT_ROOT"

# 是否有 shuf（用于随机抽样）
have_shuf=0
command -v shuf >/dev/null 2>&1 && have_shuf=1

gpu_count=${#GPUS[@]}
job_idx=0

# 统计
total_jobs=0
skipped_a=0

# 遍历每个 A 类别
while IFS= read -r -d '' A_DIR; do
  A_NAME="$(basename "$A_DIR")"
  HUMAN_DIR="$A_DIR/human"
  ROBOT_DIR="$A_DIR/robot"

  # 取一个 prompt txt
  PROMPT_FILE="$(find "$ROBOT_DIR" -maxdepth 1 -type f -name '*.txt' | head -n 1 || true)"
  if [[ -z "${PROMPT_FILE:-}" || ! -f "$PROMPT_FILE" ]]; then
    echo "[WARN] [$A_NAME] 未找到 prompt txt，跳过该类别。"
    ((skipped_a++)) || true
    continue
  fi
  PROMPT="$(tr '\n' ' ' < "$PROMPT_FILE" | sed 's/"/\\"/g')"

  # 在 human/ 挑 3 个视频
  if [[ $have_shuf -eq 1 ]]; then
    mapfile -t VIDEOS < <(find "$HUMAN_DIR" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.avi' -o -iname '*.mkv' \) | shuf | head -n 3)
  else
    mapfile -t VIDEOS < <(find "$HUMAN_DIR" -maxdepth 1 -type f \( -iname '*.mp4' -o -iname '*.mov' -o -iname '*.avi' -o -iname '*.mkv' \) | sort | head -n 3)
  fi
  if [[ ${#VIDEOS[@]} -eq 0 ]]; then
    echo "[WARN] [$A_NAME] human/ 下未找到视频，跳过该类别。"
    ((skipped_a++)) || true
    continue
  fi

  # p1 ckpt：/p1/<A>/human_to_robot_p1_<A>/checkpoints/step=5000.ckpt
  # P1_CKPT="$P1_ROOT/$A_NAME/human_to_robot_p1_${A_NAME}/checkpoints/step=5000.ckpt"
  P1_CKPT="/raid/workspace1/lc/HumanAndRobot/Output_Model/p1_first_all/human_to_robot_p1_all_/checkpoints/step=20000.ckpt"

  P1_ARGS=()
  if [[ -f "$P1_CKPT" ]]; then
    P1_ARGS=(--p1_model "$P1_CKPT")
  else
    echo "[WARN] [$A_NAME] p1 ckpt 不存在：$P1_CKPT，将不加载 p1 LoRA。"
  fi

  OUT_CAT_DIR="$OUT_ROOT/$A_NAME"
  mkdir -p "$OUT_CAT_DIR"

  # 为该类别的每个视频创建一个作业
  for V in "${VIDEOS[@]}"; do
    BASE="$(basename "$V")"
    STEM="${BASE%.*}"
    OUT_PATH="$OUT_CAT_DIR/${STEM}_out.mp4"

    # 修正后的 first_frame 路径：<A_DIR>/first_frame/<同名>.png（不包含 human）
    FIRST_FRAME_DIR="$A_DIR/first_frame"
    FIRST_FRAME_PATH="$FIRST_FRAME_DIR/${STEM}.png"

    if [[ ! -f "$FIRST_FRAME_PATH" ]]; then
      echo "[WARN] [$A_NAME] 缺少首帧 PNG：$FIRST_FRAME_PATH，跳过该视频 $BASE。"
      continue
    fi

    GPU="${GPUS[$((job_idx % gpu_count))]}"
    ((job_idx++)) || true
    ((total_jobs++)) || true

    echo ">>> [GPU $GPU] [$A_NAME] $BASE → $OUT_PATH"

    ( CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$INFER_PY" \
        --model_id "$MODEL_ID" \
        --cond_video "$V" \
        --prompt "$PROMPT" \
        "${P1_ARGS[@]}" \
        --cond_lora_ckpt "$COND_LORA" \
        --height "$HEIGHT" --width "$WIDTH" --num_frames "$NUM_FRAMES" --fps "$FPS" --guidance_scale "$GUIDANCE" \
        --out "$OUT_PATH" \
        --first_frame "$FIRST_FRAME_PATH"
    ) &

    while [[ $(jobs -pr | wc -l) -ge $gpu_count ]]; do
      wait -n || true
    done
  done

done < <(find "$DATA_ROOT" -mindepth 1 -maxdepth 1 -type d -print0)

wait

echo "[DONE] 全部完成。总作业数: $total_jobs，跳过类别: $skipped_a"
echo "输出目录：$OUT_ROOT"
