# FastWAM

Official codebase for **Fast-WAM: Do World Action Models Need Test-time Future Imagination?**

[![English](https://img.shields.io/badge/README-English-111111.svg)](./README.md)
[![中文](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-d14836.svg)](./README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2603.16666-b31b1b.svg)](https://arxiv.org/abs/2603.16666)
[![Project Page](https://img.shields.io/badge/Project_Page-Fast--WAM-2ea44f.svg)](https://yuantianyuan01.github.io/FastWAM/)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-f7c843)](https://huggingface.co/yuanty/fastwam)
[![Hugging Face Dataset - LIBERO](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset%20LIBERO-f7c843)](https://huggingface.co/datasets/yuanty/LIBERO-fastwam)
[![Hugging Face Dataset - RoboTwin](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset%20RoboTwin-f7c843)](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam)

This repository contains the training and evaluation code for FastWAM on LIBERO / RoboTwin.

## What's New

FastWAM is now faster, better suited to large-scale datasets, and more flexible
for research. This update brings substantially faster training and inference,
native LeRobot v3.0 support, and a new model that can switch between acting with
and without future imagination.

### ⚡ Approximately 2x faster inference

End-to-end FastWAM inference is now approximately **2x faster**, including text
encoding and VAE encoding:

- **NVIDIA H20:** 470 ms → 210 ms
- **NVIDIA RTX 4090:** 190 ms → 110 ms

The accelerated path is enabled by default for LIBERO with
`EVALUATION.compile_action_infer=true`. We gratefully acknowledge
[PR #43](https://github.com/yuantianyuan01/FastWAM/pull/43) for proposing the
optimization ideas that inspired this work. Existing checkpoints remain fully
compatible with the accelerated inference path.

### 🚀 Approximately 10% faster training

FastWAM training is approximately **10% faster on NVIDIA H20 GPUs**. The new
training path combines a compiled denoising core with batched VAE encoding and
a lightweight CUDA Graph backend. Enable denoising compilation with:

```bash
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4 \
  model.compile_training_denoise=true
```

Both cached text embeddings and on-the-fly T5 encoding are supported. The
latter skips text-cache preprocessing and is more convenient, at the cost of
approximately 10% lower training throughput.

### 📦 Native LeRobot 2.1 and 3.0 support

FastWAM now supports both **LeRobot 2.1 and LeRobot 3.0** datasets. LeRobot 3.0's
chunked parquet and video layout scales better to large datasets, with faster
data loading and dataset-statistics computation as the dataset grows.

Download the released LeRobot 3.0 LIBERO dataset from
[Hugging Face](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) and select
the v3.0 data config:

```bash
huggingface-cli download yuanty/LIBERO-fastwam \
  --repo-type dataset \
  --include "lerobot_v30/**" \
  --local-dir ./data

python scripts/train.py task=libero_uncond_2cam224_1e-4 \
  data=libero_2cam_lerobot_v30
```

For another LeRobot 3.0 dataset, copy
`configs/data/libero_2cam_lerobot_v30.yaml`, update `train.dataset_dirs`, and
select the new config with `data=<config_name>`. Existing LeRobot 2.1 configs
continue to work unchanged.

### 🧠 Optional IDM: one model, two thinking modes

Optional IDM is a new FastWAM variant that supports **two inference modes in a
single model**:

- **IDM mode:** imagine the future video first, then predict actions.
- **First-frame mode (Fast-WAM):** skip test-time future imagination and predict
  actions directly from the current observation.

Download the released Optional IDM checkpoint from
[Hugging Face](https://huggingface.co/yuanty/fastwam):

```bash
huggingface-cli download yuanty/fastwam \
  libero_optional_idm_2cam224.pt \
  libero_optional_idm_2cam224_dataset_stats.json \
  --local-dir ./checkpoints/fastwam_release
```

Train the optional-IDM variant once:

```bash
bash scripts/train_zero1.sh 8 task=libero_optional_idm_2cam224_1e-4
```

Then choose either inference mode at evaluation time without retraining, making
it easy to study when future imagination helps:

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_optional_idm_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_optional_idm_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_optional_idm_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=1.0 \
  +EVALUATION.action_infer_mode=idm \
  MULTIRUN.num_gpus=8
```

Replace `idm` with `first_frame` to use the Fast-WAM inference mode.

The released checkpoint, trained with action scheduler shift `1.0`, achieves
the following success rates on the full LIBERO benchmark (40 tasks, 50 episodes
per task):

| Inference mode | Spatial | Goal | Object | Long | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| IDM | 99.0% | 98.6% | 99.6% | 97.0% | **98.55%** |
| First-frame (Fast-WAM) | 98.2% | 97.8% | 99.2% | 95.8% | **97.75%** |

### Other improvements

- The action scheduler shift now defaults to `1.0` for both training and
  evaluation; shifts from `1.0` to `3.0` perform similarly in our experiments.
  When evaluating the original released checkpoints, set
  `EVALUATION.sigma_shift=5.0` to reproduce the original setting.
- Upgraded LIBERO evaluation with persistent model workers, dynamic task
  scheduling, bad-GPU quarantine, failure recovery, and resumable results.
- Optimized action-only inference for IDM and Optional IDM: `infer_action`
  returns actions and video latents directly, while VAE decoding is performed
  only by `infer_joint` when video output is requested, eliminating redundant
  computation in action-only deployments.

## Index

- [File Structure](#file-structure)
- [Environment Setup](#environment-setup)
- [Model Preparation](#model-preparation)
- [Dataset Download](#dataset-download)
- [Inference with Released Checkpoints](#inference-with-released-checkpoints)
- [Training](#training)
- [Inference with Your Trained Checkpoints](#inference-with-your-trained-checkpoints)
- [Cloud Inference Service (WebSocket)](#cloud-inference-service-websocket)
- [Acknowledgements](#acknowledgements)
- [BibTeX](#bibtex)

## File Structure

```text
FastWAM/
├── configs/
│   ├── data/                 # Dataset configs (LIBERO, RoboTwin, etc.)
│   ├── model/                # Model architecture and component configs
│   └── task/                 # Task-level configs (training task names)
├── scripts/
│   ├── train.py
│   ├── serve.py              # WebSocket inference service entrypoint
│   ├── serve_dev.sh          # Minimal dev launcher (foreground, task + hydra passthrough)
│   ├── serve_deploy.sh       # Deployment launcher (vars, file checks, background, PID/readyz)
│   ├── train_zero1.sh        # Deepspeed zero1 training entrypoint
│   ├── preprocess_action_dit_backbone.py  # Preprocess ActionDiT backbone before training
│   └── precompute_text_embeds.py  # Precompute T5 text embedding cache before training
├── experiments/
│   ├── libero/
│   │   └── run_libero_manager.py
│   └── robotwin/
│       └── run_robotwin_manager.py
├── src/fastwam/              # Core code
├── runs/                     # Training outputs (ckpt, logs)
├── checkpoints/              # Pretrained or external checkpoints
├── data/                     # Data directory
└── evaluate_results/         # Inference / evaluation results
```

## Environment Setup

```bash
conda create -n fastwam python=3.10 -y
conda activate fastwam
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

## Model Preparation

This step is required before both training and inference.

Step 1: set the Wan model directory first (opional, default `./checkpoints`):

```bash
mkdir -p checkpoints
export DIFFSYNTH_MODEL_BASE_PATH="$(pwd)/checkpoints"
```

Step 2: pre-generate the ActionDiT backbone (interpolated from Wan22 DiT):

```bash
# uncond (fastwam)
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda \
  --dtype bfloat16
```

## Dataset Download

### LIBERO

The preprocessed LIBERO dataset used by Fast-WAM is available at:

- https://huggingface.co/datasets/yuanty/LIBERO-fastwam

Download all compressed files first, then extract them all:

```bash
mkdir -p data/libero_mujoco3.3.2
cd data/libero_mujoco3.3.2

# Run after downloading all 4 tar.gz files
for f in *.tar.gz; do
  tar -xzf "$f"
done
```

The extracted directory structure should be:

```text
data/libero_mujoco3.3.2/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

### RoboTwin

The preprocessed RoboTwin dataset used by Fast-WAM is available at:

- https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam

Download all split archive files first, then concatenate and extract:

```bash
mkdir -p data/robotwin2.0
cd data/robotwin2.0

# Run after downloading all robotwin2.0.tar.gz.part-* files
cat robotwin2.0.tar.gz.part-* | tar -xzf -
```

The extracted directory structure should be:

```text
data/robotwin2.0/
└── robotwin2.0/
    ├── data/
    ├── meta/
    └── videos/
```

If you also keep:

```text
data/robotwin2.0/dataset_stats.json
```

in the root directory, it can be used directly as the statistics file for the current configs in this repo. You can also recompute it.

## Inference with Released Checkpoints

The released checkpoints and their corresponding dataset stats are available on [Hugging Face](https://huggingface.co/yuanty/fastwam).

Optional: download released checkpoints and dataset stats from Hugging Face:

```bash
pip install -U huggingface_hub

huggingface-cli download yuanty/fastwam \
  libero_uncond_2cam224.pt \
  libero_uncond_2cam224_dataset_stats.json \
  libero_optional_idm_2cam224.pt \
  libero_optional_idm_2cam224_dataset_stats.json \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir ./checkpoints/fastwam_release
```

After downloading, the local directory is expected to contain:

```text
checkpoints/fastwam_release/
├── libero_uncond_2cam224.pt
├── libero_uncond_2cam224_dataset_stats.json
├── libero_optional_idm_2cam224.pt
├── libero_optional_idm_2cam224_dataset_stats.json
├── robotwin_uncond_3cam_384.pt
└── robotwin_uncond_3cam_384_dataset_stats.json
```

Before running the `LIBERO` benchmark, install the official LIBERO environment first
from the [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO).
Then run this final step:

```bash
pip install mujoco==3.3.2
```

The `mujoco` environment should ideally stay consistent with the LIBERO data version.

We have already copied the `RoboTwin` evaluation-related code into `third_party/RoboTwin`.
You still need to follow the official RoboTwin instructions from the
[RoboTwin repository](https://github.com/RoboTwin-Platform/RoboTwin) to finish environment installation and download the required assets, then create the policy symlink:

```bash
ln -sfn "$(pwd)/experiments/robotwin/fastwam_policy" "$(pwd)/third_party/RoboTwin/policy/fastwam_policy"
```

Optional: evaluate released LIBERO checkpoint:

The released `LIBERO` / `RoboTwin` evaluation managers default to `8` GPUs
(`MULTIRUN.num_gpus=8` in `configs/sim_libero.yaml` and `configs/sim_robotwin.yaml`).
If you want to evaluate with fewer GPUs, pass a smaller value such as
`MULTIRUN.num_gpus=4`.

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_uncond_2cam224_1e-4 \
  ckpt=./checkpoints/fastwam_release/libero_uncond_2cam224.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/libero_uncond_2cam224_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 \
  MULTIRUN.num_gpus=8
```

Optional: evaluate released RoboTwin checkpoint:

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_uncond_3cam_384_1e-4 \
  ckpt=./checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt \
  EVALUATION.dataset_stats_path=./checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
  EVALUATION.sigma_shift=5.0 \
  MULTIRUN.num_gpus=8
```

For faster RoboTwin evaluation, we have enabled `EVALUATION.skip_get_obs_within_replan=true` in [`configs/sim_robotwin.yaml`](./configs/sim_robotwin.yaml).
This skips RGB rendering while consecutively executing an action chunk within one replan window, which speeds up evaluation but makes the saved video look very low-FPS.
Set it to `false` if you want to save a fully rendered video.

**Note:** We evaluate with **unseen** instructions, following Motus. [Lingbot-VA](https://github.com/Robbyant/lingbot-va/blob/661d52a59dc634a650efcd10a79d06bbb17ea81f/evaluation/robotwin/eval_polict_client_openpi.py#L308) uses **seen** instructions instead. You can try `EVALUATION.instruction_type=seen` to use **seen** instructions, which should theoretically improve performance by one or two points.

## Training

### 1) Precompute T5 embedding cache before training

Use `scripts/precompute_text_embeds.py` to precompute embeddings for each training task:

```bash
# LIBERO
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4

# RoboTwin
python scripts/precompute_text_embeds.py task=robotwin_uncond_3cam_384_1e-4
```

For multi-GPU:

```bash
torchrun --standalone --nproc_per_node=8 scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
```

### 2) Training (using `fastwam` as an example)

When running a new task for the first time, set `pretrained_norm_stats` in the corresponding `configs/data/*.yaml` to `null` first.
After one training run, a `dataset_stats.json` file will be generated in the current run directory (for example, `runs/{task_name}/{run_id}/dataset_stats.json`).
You can then update `pretrained_norm_stats` to that file path for subsequent runs.

```bash
# LIBERO
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4

# RoboTwin
bash scripts/train_zero1.sh 8 task=robotwin_uncond_3cam_384_1e-4
```

For LIBERO, we train on a single node with 8 GPUs. For RoboTwin, we use 64 GPUs to accelerate training. You can try reducing the GPU count or training epochs.

Checkpoints are large: one ZeRO-1 checkpoint is ~106 GB on disk (12 GB weights +
~94 GB optimizer state). `configs/train.yaml` keeps only the newest 2
(`keep_last_n: 2`). On long runs, stretch the save interval and/or cap the step
count:

```bash
# save every 2000 steps, keep the newest 2
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4 \
  save_every=2000 keep_last_n=2

# fixed total steps (default null = num_epochs * samples / (batch_size * GPUs))
bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4 max_steps=20000
```

Exhausted disk quota surfaces as `OSError: [Errno 122] Disk quota exceeded`
while a checkpoint is being written; see `docs/fastwam_train_zh.md` §11.

### 3) Training with delta actions

FastWAM does **not** convert actions by itself: it trains on the dataset's
`action` column as-is (after optional transforms and normalization). LIBERO
already stores delta EEF pose + absolute gripper, RoboTwin stores absolute joint
targets, and the `configs/data/autogen_*.yaml` generated for custom datasets keep
the dataset's native semantics (`delta_action_dims: null`,
`action_state_transforms: null`).

If your dataset stores **absolute** actions but your controller consumes
**incremental** ones, enable delta actions when generating the training config:

```bash
# Convert pose dims 0-5; gripper / wrench stay absolute (default)
bash scripts/train_custom.sh --dataset ./data/my_ds --gpus 8 --delta-action

# Convert only selected dims
bash scripts/train_custom.sh --dataset ./data/my_ds --gpus 8 --delta-action-dims 0,1,2

# Reference frame: first (default, state[0] = current observation) or last
bash scripts/train_custom.sh --dataset ./data/my_ds --gpus 8 \
  --delta-action --delta-action-base last
```

For an existing task config (without regenerating it), pass the same flags with
`--task`; the launcher appends the Hydra override for you:

```bash
bash scripts/train_custom.sh --task my_task --gpus 8 --delta-action

# equivalent manual override (`++` adds the key if the config predates it)
bash scripts/train_zero1.sh 8 task=my_task \
  ++data.train.processor.delta_action_dims=[0,1,2,3,4,5]
```

What `--delta-action` does:

- `FastWAMProcessor` prepends a `RelativeActionTransform`: the selected action
  dims become `action - state_reference` (per-dim linear subtraction; the default
  `first` reference is `state[..., :1]`, the current observation).
- The selected dims are also written into `delta_action_dim_mask`, so padded
  action steps are zeroed in delta space.
- Normalization statistics are computed in **delta space**. Do not reuse a
  `dataset_stats.json` produced from absolute actions.
- At inference, `examples/infer_custom.py` and the WebSocket serving engine call
  the transform's `backward`, converting predicted deltas back to absolute
  actions before sending them to the robot.

Notes and caveats:

- `delta_action_dim_mask` alone is **not** a conversion switch; it only zeroes
  padded timesteps. Real absolute→delta conversion requires `delta_action_dims`
  (or an explicit `action_state_transforms` entry).
- The conversion is a per-dim linear subtraction, so Euler-angle rotation dims
  can wrap around ±π. Prefer converting position dims only
  (`--delta-action-dims 0,1,2`), or switch rotations to quaternion / rotation-6D
  before training.
- `delta_action_dims` cannot be combined with an `action_state_transforms` entry
  that changes the action dimension.
- As an alternative to `--delta-action`, configure `RelativePoseTransform` (7-D
  `xyz + quaternion` pose) or `RelativeJointTransform` (joint angles) under
  `action_state_transforms` in `configs/data/*.yaml`. These expect a specific
  layout and are not enabled by default.

See `docs/custom_data_tutorial_zh.md` and `docs/fastwam_train_zh.md` for the
full CLI reference.

## Inference with Your Trained Checkpoints

The `mujoco` environment should ideally stay consistent with the LIBERO data version. Then run LIBERO evaluation:

```bash
# LIBERO
python experiments/libero/run_libero_manager.py task={task_name} ckpt={ckpt_path}
```

We have already copied the `RoboTwin` evaluation-related code into `third_party/RoboTwin`.
You still need to follow the official RoboTwin instructions from the
[RoboTwin repository](https://github.com/RoboTwin-Platform/RoboTwin).
Finish installation and download the required assets, then create the policy symlink:

```bash
ln -sfn "$(pwd)/experiments/robotwin/fastwam_policy" "$(pwd)/third_party/RoboTwin/policy/fastwam_policy"
```

Then run RoboTwin evaluation:

```bash
python experiments/robotwin/run_robotwin_manager.py task={task_name} ckpt={ckpt_path}
```

Common `task_name` examples:

```text
libero_uncond_2cam224_1e-4
robotwin_uncond_3cam_384_1e-4
```

## Cloud Inference Service (WebSocket)

Run FastWAM as a long-lived cloud service and let a robot send observations over
WebSocket (`ws://` / `wss://`) instead of loading the model on the edge:

```bash
pip install -e '.[serving]'
python scripts/serve.py \
  task=mydata_uncond_2cam224_1e-4 \
  serving.ckpt=/path/to/weights.pt \
  serving.dataset_stats_path=/path/to/dataset_stats.json

# or use the deployment launcher (validates files, sets GPU, optional background/token)
CKPT=/path/to/weights.pt DATASET_STATS=/path/to/dataset_stats.json \
TASK=mydata_uncond_2cam224_1e-4 GPU=0 PORT=8765 \
  bash scripts/serve_deploy.sh

# minimal dev launcher: `<task>` first, remaining args go to hydra
CKPT=/path/to/weights.pt DATASET_STATS=/path/to/dataset_stats.json \
  bash scripts/serve_dev.sh mydata_uncond_2cam224_1e-4 serving.num_inference_steps=8

# reference client
python examples/ws_client.py --synthetic --prompt "pick up the cube" --repeat 10
```

Each binary frame is one msgpack map; images are raw JPEG/PNG bytes and the
response is an action chunk (`[action_horizon, action_dim]`). See
[docs/fastwam_infer-serving_ws_api_zh.md](docs/fastwam_infer-serving_ws_api_zh.md) for the full protocol,
configuration and deployment guide.

## Acknowledgements

The RoboTwin evaluation code in this repository is adapted from the official [RoboTwin repository](https://github.com/RoboTwin-Platform/RoboTwin). We thank the RoboTwin team for releasing their codebase and assets.

## BibTeX

If you find our work helpful, please consider citing:

```bibtex
@article{yuan2026fastwam,
  title={Fast-WAM: Do World Action Models Need Test-time Future Imagination?},
  author={Tianyuan Yuan and Zibin Dong and Yicheng Liu and Hang Zhao},
  journal={arXiv preprint arXiv:2603.16666},
  year={2026},
  url={https://arxiv.org/abs/2603.16666}
}
```
