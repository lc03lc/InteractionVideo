export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=4,5 python src/wan2_trainer_p1_with_first_frame.py \
  --config=configs/train_p1_all.yaml \
  --seed=1420