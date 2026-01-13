export PYTHONPATH=$(pwd)

CAT=(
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

export CATEGORY=${CAT[0]}
export CATEGORY_PRE=${CAT[0]}
export STEPS=${1000}

CUDA_VISIBLE_DEVICES=4 python src/wan2_trainer_p2_with_first_frame.py \
  --config=configs/train_p2.yaml \
  --seed=1342 \
  --ckpt_path "/raid/workspace1/lc/HumanAndRobot/Output_Model/p2/${CATEGORY_PRE}/human_to_robot_p2_${CATEGORY_PRE}/checkpoints_cond/step=500.ckpt"