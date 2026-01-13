#!/usr/bin/env bash
set -euo pipefail

# === 基本设置（按需修改） ===
export PYTHONPATH="$(pwd)"
BASE_CONFIG="configs/train_p2_all.yaml"
SEED=1342
CUDA_DEVICES="6,7"

# 步数策略：第1轮2000，之后每轮 +2000
BASE_MAX_STEPS=2000
STEP_INCREMENT=2000

# 训练顺序
CATEGORIES=(
  # cloth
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

# 目录工具函数（与 YAML 模板一致）
base_dir_for_category () {
  local cat="$1"
  echo "/raid/workspace1/lc/HumanAndRobot/Output_Model/p2/${cat}/human_to_robot_p2_${cat}"
}

# 查找“最合适”的 ckpt（优先选步数最大的；兼容 checkpoints_cond / checkpoints）
find_best_ckpt_for_category () {
  local cat="$1"
  local base; base="$(base_dir_for_category "${cat}")"
  local -a search_dirs=("${base}/checkpoints_cond" "${base}/checkpoints")
  local best=""
  local best_step=-1

  for d in "${search_dirs[@]}"; do
    [[ -d "$d" ]] || continue
    shopt -s nullglob
    for f in "$d"/*.ckpt; do
      [[ -e "$f" ]] || continue
      local fname; fname="$(basename "$f")"
      local step=-1
      if [[ "$fname" =~ step=([0-9]+)\.ckpt$ ]]; then
        step="${BASH_REMATCH[1]}"
      elif [[ "$fname" == "last.ckpt" ]]; then
        step=2147483647  # 兜底视为“最大”
      fi
      if (( step > best_step )); then
        best_step="$step"
        best="$f"
      fi
    done
    shopt -u nullglob
  done

  [[ -n "$best" ]] && { echo "$best"; return 0; }
  return 1
}

# 生成临时覆盖 config：仅把 training.max_steps 改为给定值
make_overridden_config () {
  local in_cfg="$1"
  local out_cfg="$2"
  local new_steps="$3"
  mkdir -p "$(dirname "$out_cfg")"
  # 只替换行首（含缩进）的 max_steps: <数字>
  sed -E "s/^([[:space:]]*max_steps:[[:space:]]*)[0-9]+/\\1${new_steps}/" "$in_cfg" > "$out_cfg"
}

echo "Using BASE_CONFIG=${BASE_CONFIG}, SEED=${SEED}, CUDA_VISIBLE_DEVICES=${CUDA_DEVICES}"
echo "Plan: max_steps = 500, 1000, 1500, ..."
echo "Training categories: ${CATEGORIES[*]}"
echo

TMP_CFG_DIR=".run_configs_p2"
mkdir -p "${TMP_CFG_DIR}"

for i in "${!CATEGORIES[@]}"; do
  category="${CATEGORIES[$i]}"
  export CATEGORY="${category}"

  # 本轮步数：500 + i*500
  max_steps=$(( BASE_MAX_STEPS + i * STEP_INCREMENT ))

  # 生成覆盖 config（不改原文件）
  ov_cfg="${TMP_CFG_DIR}/train_p2_${category}_max=${max_steps}.yaml"
  make_overridden_config "${BASE_CONFIG}" "${ov_cfg}" "${max_steps}"

  # 组装 ckpt 参数
  if [[ ${i} -eq 0 ]]; then
    ckpt_cli=(--ckpt_path "")
    echo "[$(date '+%F %T')] Start ${category}: max_steps=${max_steps} (FIRST, empty --ckpt_path)"
  else
    prev_category="${CATEGORIES[$((i-1))]}"
    prev_ckpt="$(find_best_ckpt_for_category "${prev_category}")" || {
      echo "ERROR: Previous LoRA for '${prev_category}' not found under $(base_dir_for_category "${prev_category}")"
      exit 1
    }
    ckpt_cli=(--ckpt_path "${prev_ckpt}")
    echo "[$(date '+%F %T')] Start ${category}: max_steps=${max_steps}, using prev ckpt:"
    echo "  ${prev_ckpt}"
  fi

  # 启动训练
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
  python src/wan2_trainer_p2_with_first_frame.py \
    --config="${ov_cfg}" \
    --seed="${SEED}" \
    "${ckpt_cli[@]}"

  # 训练结束后，找找本轮产出的最新 ckpt（供下一轮使用）
  produced_ckpt="$(find_best_ckpt_for_category "${category}")" || true
  if [[ -n "${produced_ckpt}" ]]; then
    echo "[$(date '+%F %T')] Done ${category}. Found ckpt:"
    echo "  ${produced_ckpt}"
  else
    echo "WARNING: No checkpoint found for ${category} under $(base_dir_for_category "${category}")"
  fi

  echo
done

echo "All categories finished."
