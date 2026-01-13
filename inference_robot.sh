export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=6 python src/wan2_inference_plus.py --config=configs/5B_ff_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/HumanAndRobot_5B_ff_0910/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=configs/5B_no_ff_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/HumanAndRobot_5B_noff_0910/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt


CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=configs/newdata_5B_no_ff_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_plus.py --config=configs/14B_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/HumanAndRobot_14B_0910/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt

CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=configs/mix_5B_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_2/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt
CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_plus.py --config=configs/mix_5B_ff_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_2/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt

CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_plus.py --config=configs/mix_5B_ff_with_keypoint_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_with_keypoint/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=17000.ckpt


CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=configs/tttestset_i.yaml --seed=1734 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt


CUDA_VISIBLE_DEVICES=3 python src/wan2_inference_plus.py --config=./configs/mix_5B_i.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_3/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt
CUDA_VISIBLE_DEVICES=6 python src/wan2_inference_plus.py --config=./configs/mix_5B_ff_i.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_3/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt
CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=./configs/mix_5B_ff_with_keypoint_i.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_with_keypoint_2/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=37000.ckpt


CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=./configs/newdata_5B_ff_notxt_i.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_ff_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=8000.ckpt
CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=./configs/newdata_5B_ff_i_iclr.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_ff_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=8000.ckpt
CUDA_VISIBLE_DEVICES=1 python src/wan2_inference_plus.py --config=./configs/newdata_5B_ff_keypoint_i_iclr.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_ff_keypoint_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=8000.ckpt

CUDA_VISIBLE_DEVICES=0 python src/wan2_inference_plus.py --config=./configs/H2R_5B_ff_keypoint_i_iclr.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_ff_keypoint_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=8000.ckpt
CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=./configs/H2R_5B_ff_notxt_i_iclr.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/HumanAndRobot_5B_ff_0910/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt

CUDA_VISIBLE_DEVICES=1 python src/wan2_inference_plus.py --config=./configs/tmp.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/HumanAndRobot_5B_noff_0910/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=./configs/tmp2.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=./configs/tmp3.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/mix_5B_ff_3/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=20000.ckpt


CUDA_VISIBLE_DEVICES=0 python src/wan2_inference_plus.py --config=./configs/newdata_14B_1.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt
CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_plus.py --config=./configs/newdata_14B_2.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt
CUDA_VISIBLE_DEVICES=6 python src/wan2_inference_plus.py --config=./configs/newdata_14B_3.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt
CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=./configs/newdata_14B_4.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt
CUDA_VISIBLE_DEVICES=1 python src/wan2_inference_plus.py --config=./configs/newdata_14B_5.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt
CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=./configs/newdata_14B_6.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=1000.ckpt

CUDA_VISIBLE_DEVICES=3 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/newdata_5B_no_ff_badcase.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/newdata_14B_no_ff_badcase.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt

CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/newdata_5B_no_ff_newtest.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=3 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/newdata_14B_no_ff_newtest.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_14B_iclr/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt

CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/newdata_14B_no_ff_badcase.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/step=18000.ckpt


CUDA_VISIBLE_DEVICES=0 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/step=18000.ckpt
CUDA_VISIBLE_DEVICES=1 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1_2.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/step=18000.ckpt
CUDA_VISIBLE_DEVICES=2 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1_3.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/step=18000.ckpt

conda activate robot_lc
cd /raid/workspace1/lc/HumanAndRobot/InteractionVideo
export PYTHONPATH=$(pwd)

CUDA_VISIBLE_DEVICES=4 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=5 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1_2.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt
CUDA_VISIBLE_DEVICES=7 python src/wan2_inference_plus.py --config=/raid/workspace1/lc/HumanAndRobot/InteractionVideo/configs/_badcase1_3.yaml --seed=1832 --ckpt_path /raid/workspace1/lc/HumanAndRobot/Output_Model/newdata_5B_no_ff/use_DiffSynth-1e4-condition-lora-mask-v1/checkpoints/step=5000.ckpt