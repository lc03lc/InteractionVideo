export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=4,5 python src/wan2_trainer_plus.py --config=./configs/train_config.yaml --seed=1342
CUDA_VISIBLE_DEVICES=4 python src/wan2_trainer_plus.py --config=./configs/5B_ff.yaml --seed=1342
CUDA_VISIBLE_DEVICES=5 python src/wan2_trainer_plus.py --config=./configs/5B_no_ff.yaml --seed=1342
CUDA_VISIBLE_DEVICES=4 python src/wan2_trainer_plus.py --config=./configs/newdata_5B_no_ff.yaml --seed=1332
CUDA_VISIBLE_DEVICES=4 python src/wan2_trainer_plus.py --config=./configs/mix_5B.yaml --seed=1332
CUDA_VISIBLE_DEVICES=4 python src/wan2_trainer_plus.py --config=./configs/mix_5B_ff.yaml --seed=1932
CUDA_VISIBLE_DEVICES=5 python src/wan2_trainer_plus.py --config=./configs/mix_5B_ff_with_keypoint.yaml --seed=1832 --ckpt_path=/raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_with_keypoint/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt

CUDA_VISIBLE_DEVICES=0 python src/wan2_trainer_plus.py --config=./configs/H2R_5B_ff_keypoint_iclr.yaml --seed=1832
CUDA_VISIBLE_DEVICES=1 python src/wan2_trainer_plus.py --config=./configs/newdata_5B_ff_keypoint_iclr.yaml --seed=1832
CUDA_VISIBLE_DEVICES=2 python src/wan2_trainer_plus.py --config=./configs/newdata_5B_ff_iclr.yaml --seed=1832


CUDA_VISIBLE_DEVICES=3 python src/wan2_trainer_plus.py --config=./configs/newdata_14B_iclr.yaml --seed=1832


conda activate robot_lc
cd /raid/workspace1/lc/HumanAndRobot/InteractionVideo
export PYTHONPATH=$(pwd)
