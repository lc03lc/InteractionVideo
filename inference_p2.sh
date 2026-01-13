export PYTHONPATH=$(pwd)

# CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_p2.py \
#   --model_id /raid/share_model/Wan2.2-TI2V-5B-Diffusers \
#   --cond_video /raid/workspace1/lc/HumanAndRobot/Datasets/HumanAndRobot_split_category/pull_plate/human/003.mp4 \
#   --prompt "The mechanical arm grabs a cube" \
#   --height 224 --width 416 --num_frames 150 --fps 30 \
#   --p1_r_text 64 --p1_r_transf 64 \
#   --num_inference_steps 50 --guidance_scale 3.0 \
#   --flow_shift 5.0 \
#   --p1_model /raid/workspace1/lc/HumanAndRobot/Output_Model/p1/pull_plate/human_to_robot_p1_pull_plate/checkpoints/step=1000.ckpt \
#   --cond_lora /raid/workspace1/lc/HumanAndRobot/Output_Model/p2/pull_plate/human_to_robot_p2_pull_plate/checkpoints_cond/step=5000.ckpt \
#   --device cuda \
#   --output /raid/workspace1/lc/HumanAndRobot/Output_Inference/test/p2/out.mp4

CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_p2_with_first_frame.py \
  --model_id /raid/share_model/Wan2.2-TI2V-5B-Diffusers \
  --cond_video /raid/workspace1/lc/HumanAndRobot/Datasets/HumanAndRobot_split_category/grab_pencil/human/010.mp4 \
  --prompt "The mechanical arm fold grab pencil" \
  --p1_model /raid/workspace1/lc/HumanAndRobot/Output_Model/p1_droid/human_to_robot_p1_droid/checkpoints/step=20000.ckpt \
  --cond_lora_ckpt /raid/workspace1/lc/HumanAndRobot/Output_Model/p2_first_2/writing/human_to_robot_p2_writing/checkpoints_cond/step=20000.ckpt \
  --height 224 --width 416 --num_frames 150 --fps 30 --guidance_scale 5.0 \
  --out /raid/workspace1/lc/HumanAndRobot/Output_Inference/test/p2/out.mp4 \
  --first_frame /raid/workspace1/lc/HumanAndRobot/Datasets/HumanAndRobot_split_category/grab_pencil/first_frame/010.png