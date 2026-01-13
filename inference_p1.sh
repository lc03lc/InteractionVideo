export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=6 python src/wan2_inference_p1.py \
  --config configs/train_p1_droid.yaml \
  --lora_ckpt /raid/workspace1/lc/HumanAndRobot/Output_Model/p1_droid/human_to_robot_p1_droid/checkpoints/step=10000.ckpt \
  --prompts "The footage shows a close-up view of a moving car driving on a road. The perspective seems dynamic, with motion emphasizing speed and movement. The video focuses on the vehicle’s details, road surface, and a sense of forward motion." \
  --output_dir /raid/workspace1/lc/HumanAndRobot/Output_Inference/test/p1_droid \
  --num_frames 150 \
  --steps 50
