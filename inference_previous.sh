export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=configs/inference_config.yaml --seed=1234 \