# NeMo RL: A Scalable and Efficient Post-Training Library

[![CICD NeMo RL](https://github.com/NVIDIA-NeMo/RL/actions/workflows/cicd-main.yml/badge.svg?branch=main&event=schedule)](https://github.com/NVIDIA-NeMo/RL/actions/workflows/cicd-main.yml)
[![GitHub Stars](https://img.shields.io/github/stars/NVIDIA-NeMo/RL.svg?style=social&label=Star&cacheSeconds=14400)](https://github.com/NVIDIA-NeMo/RL/stargazers/)

NeMo RL is an open-source post-training library for reinforcement learning and related training methods on language models and vision language models. It runs on a single GPU or on clusters with thousands of GPUs, and it covers model sizes from small research models to models above 100B parameters.

[Documentation](https://docs.nvidia.com/nemo/rl/latest/index.html) | [Discussions](https://github.com/NVIDIA-NeMo/RL/discussions/categories/announcements) | [Contributing](https://github.com/NVIDIA-NeMo/RL/blob/main/CONTRIBUTING.md)

## Table of Contents

- [News](#news)
- [Overview](#overview)
  - [Training Backends](#training-backends)
  - [Generation Backends](#generation-backends)
- [Features](#features)
- [Quick Start](#quick-start)
  - [Bare-Metal Quick Start](#bare-metal-quick-start)
- [Prerequisites](#prerequisites)
- [GRPO](#grpo)
  - [GRPO Single Node](#grpo-single-node)
  - [GRPO Multi-node](#grpo-multi-node)
  - [GRPO Qwen2.5-32B](#grpo-qwen25-32b)
  - [GRPO Multi-Turn](#grpo-multi-turn)
- [Distillation](#distillation)
- [On-policy Distillation](#on-policy-distillation)
  - [On-policy Distillation Single Node](#on-policy-distillation-single-node)
  - [On-policy Distillation Multi-node](#on-policy-distillation-multi-node)
- [X-Token Off-Policy Distillation](#x-token-off-policy-distillation)
  - [X-Token Off-Policy Distillation Single Node](#x-token-off-policy-distillation-single-node)
  - [X-Token Off-Policy Distillation Multi-node](#x-token-off-policy-distillation-multi-node)
- [Supervised Fine-Tuning (SFT)](#supervised-fine-tuning-sft)
  - [SFT Single Node](#sft-single-node)
  - [SFT Multi-node](#sft-multi-node)
- [DPO](#dpo)
  - [DPO Single Node](#dpo-single-node)
  - [DPO Multi-node](#dpo-multi-node)
- [RM](#rm)
  - [RM Single Node](#rm-single-node)
  - [RM Multi-node](#rm-multi-node)
- [Evaluation](#evaluation)
  - [Convert Model Format (Optional)](#convert-model-format-optional)
  - [Run Evaluation](#run-evaluation)
- [Set Up Clusters](#set-up-clusters)
- [Tips and Tricks](#tips-and-tricks)
- [Citation](#citation)
- [Contributing](#contributing)
- [Licenses](#licenses)

### Support Matrix

| Algorithms | Single Node | Multi-node |
|-|-|-|
| [GRPO](#grpo) | [GRPO Single Node](#grpo-single-node) | [GRPO Multi-node](#grpo-multi-node): [GRPO Qwen2.5-32B](#grpo-qwen25-32b), [GRPO Multi-Turn](#grpo-multi-turn) |
| [On-policy Distillation](#on-policy-distillation) | [Distillation Single Node](#on-policy-distillation-single-node) | [Distillation Multi-node](#on-policy-distillation-multi-node) |
| [X-Token Off-Policy Distillation](#x-token-off-policy-distillation) | [X-Token Off-Policy Distillation Single Node](#x-token-off-policy-distillation-single-node) | [X-Token Off-Policy Distillation Multi-node](#x-token-off-policy-distillation-multi-node) |
| [SFT](#supervised-fine-tuning-sft) | [SFT Single Node](#sft-single-node) | [SFT Multi-node](#sft-multi-node) |
| [DPO](#dpo) | [DPO Single Node](#dpo-single-node) | [DPO Multi-node](#dpo-multi-node) |
| [RM](#rm) | [RM Single Node](#rm-single-node) | [RM Multi-node](#rm-multi-node) |

## News

* [06/12/2026] [Minimax-M3](https://github.com/NVIDIA-NeMo/RL/tree/minimax-m3) Day 0 support by NeMo RL. More details on the [accuracy verifications](https://github.com/NVIDIA-NeMo/RL/blob/minimax-m3/docs/guides/minimax-m3.md). Thank you [vLLM for the shoutout](https://x.com/vllm_project/status/2065445062423826534).
* [06/04/2026] [Nemotron-3-Ultra](https://research.nvidia.com/labs/nemotron/Nemotron-3-Ultra/) was trained with NeMo-RL. Follow [this guide](https://github.com/NVIDIA-NeMo/RL/blob/ultra-v3/docs/guides/nemotron-3-ultra.md) to explore the post-training recipe.
* [04/30/2026] [Release v0.6.0!](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.6.0)
    * Sglang backend, Muon Optimizer, Speculative Decoding, Yarn long-context training, Chunked Cross Entropy Loss, top-p/top-k training.
    * Newly published SWE RL release benchmark demonstrating a long-context, multi-step RL rollout. See the performance numbers [here](https://docs.nvidia.com/nemo/rl/latest/about/performance-summary.html#gb200-bf16-benchmarks) with the accompanying recipe and scripts [here](https://github.com/NVIDIA-NeMo/RL/pull/2327).
    * Release runs coming soon.
* [04/06/2026] New Model Support
    * Added support for [Qwen3.5](https://huggingface.co/collections/Qwen/qwen35) dense and MoE models (LLM and VLM) for GRPO training.
    * Added support for [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) for GRPO training.
    * Recipes: [grpo-qwen3.5-9b-1n8g-megatron.yaml](/examples/configs/recipes/llm/grpo-qwen3.5-9b-1n8g-megatron.yaml), [grpo-qwen3.5-35ba3b-2n8g-megatron-ep16tp2cp2.yaml](/examples/configs/recipes/llm/grpo-qwen3.5-35ba3b-2n8g-megatron-ep16tp2cp2.yaml), [grpo-glm47-flash-4n8g-automodel.yaml](/examples/configs/recipes/llm/grpo-glm47-flash-4n8g-automodel.yaml)
* [03/12/2026] GDPO Support
    * [Group reward-Decoupled Normalization Policy Optimization (GDPO)](https://arxiv.org/abs/2601.05242) is now supported for multi-reward RL training.
    * Example: [gdpo_math_1B.yaml](/examples/configs/gdpo_math_1B.yaml)
    * Support for Async RL training.
    * Work in progress: Nemo-gym compatibility.
* [03/11/2026] [Nemotron-3-Super](https://research.nvidia.com/labs/nemotron/Nemotron-3-Super/) was post-trained with NeMo-RL. Follow [this guide](https://github.com/NVIDIA-NeMo/RL/blob/super-v3/docs/guides/nemotron-3-super.md) to reproduce the full RL training recipe.
* [02/04/2026] LoRA Support
    * LoRA SFT is supported on both [DTensor](https://github.com/NVIDIA-NeMo/RL/pull/1556) and [Megatron Core](https://github.com/NVIDIA-NeMo/RL/pull/1629) backends.
    * LoRA GRPO is supported on both [DTensor](https://github.com/NVIDIA-NeMo/RL/pull/1797) and [Megatron Core](https://github.com/NVIDIA-NeMo/RL/pull/1889) backends.
    * LoRA DPO is supported on both [DTensor](https://github.com/NVIDIA-NeMo/RL/pull/1826) and [Megatron Core](https://github.com/NVIDIA-NeMo/RL/pull/2125) backends.
    * Nano v3 LoRA recipes:
        * [sft-nanov3-30BA3B-2n8g-fsdp2-lora.yaml](examples/configs/recipes/llm/sft-nanov3-30BA3B-2n8g-fsdp2-lora.yaml)
        * [grpo-nanov3-30BA3B-2n8g-fsdp2-lora.yaml](examples/configs/recipes/llm/grpo-nanov3-30BA3B-2n8g-fsdp2-lora.yaml)
        * [grpo-nanov3-30BA3B-2n8g-megatron-lora.yaml](examples/configs/recipes/llm/grpo-nanov3-30BA3B-2n8g-megatron-lora.yaml)

<details>
<summary>Previous News</summary>

* [01/30/2026] [Release v0.5.0!](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.5.0)
    * Both linux/amd64 and linux/arm64 Docker containers are available on NGC [nvcr.io/nvidia/nemo-rl:v0.5.0](https://registry.ngc.nvidia.com/orgs/nvidia/containers/nemo-rl/tags).
    * NeMo-Gym + NeMo-RL support.
    * View the release run metrics on [Google Colab](https://colab.research.google.com/drive/1Xgg8D7mNkWnz6t2uL8BbPfPb7UTkN1H0?usp=sharing) to get a head start on your experimentation.
* [12/15/2025] NeMo-RL is the framework that trained [NVIDIA-NeMotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8). [This guide](docs/guides/models/nemotron/nemotron-3-nano.md) provides reproducible instructions for the post-training process.
* [10/10/2025] DAPO Algorithm Support
  NeMo RL now supports [Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)](https://arxiv.org/pdf/2503.14476), which extends GRPO with Clip-Higher, Dynamic Sampling, Token-Level Policy Gradient Loss, and Overlong Reward Shaping for more stable and efficient RL training. See the [DAPO guide](docs/guides/dapo.md) for more details.
* [9/27/2025] [FP8 Quantization in NeMo RL](https://github.com/NVIDIA-NeMo/RL/discussions/1216)
* [9/25/2025] On-policy Distillation
    * Student generates on-policy sequences and aligns logits to a larger teacher via KL, achieving near-larger-model quality at lower cost than RL. See [On-policy Distillation](#on-policy-distillation).
* [12/1/2025] [Release v0.4.0!](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.4.0)
    * First release with official NGC Container [nvcr.io/nvidia/nemo-rl:v0.4.0](https://registry.ngc.nvidia.com/orgs/nvidia/containers/nemo-rl/tags).
    * View the release run metrics on [Google Colab](https://colab.research.google.com/drive/1u5lmjHOsYpJqXaeYstjw7Qbzvbo67U0v?usp=sharing) to get a head start on your experimentation.
* [9/30/2025] [Accelerated RL on GCP with NeMo RL!](https://discuss.google.dev/t/accelerating-reinforcement-learning-on-google-cloud-using-nvidia-nemo-rl/269579/4)
* [8/15/2025] [NeMo-RL: Journey of Optimizing Weight Transfer in Large MoE Models by 10x](https://github.com/NVIDIA-NeMo/RL/discussions/1189)
* [7/31/2025] [NeMo RL V0.3: Scalable and Performant Post-training with NeMo RL via Megatron Core](https://github.com/NVIDIA-NeMo/RL/discussions/1161)
* [7/25/2025] [Release v0.3.0!](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.3.0)
    * [v0.3.0 Announcement](https://github.com/NVIDIA-NeMo/RL/discussions/1161)
    * View the release run metrics on [Google Colab](https://colab.research.google.com/drive/15kpesCV1m_C5UQFStssTEjaN2RsBMeZ0?usp=sharing) to get a head start on your experimentation.
* [5/14/2025] [Reproduce DeepscaleR with NeMo RL!](docs/guides/grpo-deepscaler.md)
* [5/14/2025] [Release v0.2.1!](https://github.com/NVIDIA-NeMo/RL/releases/tag/v0.2.1)
    * View the release run metrics on [Google Colab](https://colab.research.google.com/drive/1o14sO0gj_Tl_ZXGsoYip3C0r5ofkU1Ey?usp=sharing) to get a head start on your experimentation.

</details>

## Overview

NeMo RL is part of the [NVIDIA NeMo Framework](https://github.com/NVIDIA-NeMo). It is built to make reinforcement learning methods for multimodal models (large language models, vision language models, and similar) easier to run and easier to scale. The same code base supports small experiments on one GPU and multi-GPU, multi-node deployments, which keeps research prototypes and production runs on comparable footing.

![NeMo RL Architecture Diagram](https://raw.githubusercontent.com/NVIDIA-NeMo/RL/refs/heads/main/docs/assets/RL_diagram.png)

What you can expect:

- A modular design, so components can be swapped or extended without rewriting the surrounding code.
- Resource management built on Ray, which handles scheduling across different hardware configurations.
- PyTorch-only code paths, so research prototypes stay readable and hackable.
- Megatron Core support for large models and long context lengths, with the usual parallelism techniques.
- Hugging Face integration for pre-trained models, tokenizers, and datasets.
- Documentation with worked examples, including design documents that explain the architecture.

Refer to the [design documents](https://github.com/NVIDIA-NeMo/RL/tree/main/docs/design-docs) for more details on the architecture and design philosophy.

### Training Backends

NeMo RL supports more than one training backend, so you can pick the one that fits your model size and hardware:

- **DTensor**: PyTorch distributed training with improved memory efficiency. It covers PyTorch-native tensor parallelism (TP), sequence parallelism (SP), pipeline parallelism (PP), context parallelism (CP), and FSDP2 (Fully Sharded Data Parallel, version 2).
- [**Megatron**](https://github.com/NVIDIA-NeMo/Megatron-Bridge): NVIDIA's training framework for scaling to large models, with 6D parallelism.

The training backend is selected from your YAML configuration. For backend selection, configuration, and examples, see the [Training Backends documentation](docs/about/backends.md).

### Generation Backends

Rollout (generation) also has more than one backend:

- [**vLLM**](https://github.com/vllm-project/vllm): a high-throughput, memory-efficient inference and serving engine.
- [**Megatron**](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/inference): a Megatron-native inference backend that avoids converting weights between training and inference.

For backend selection, configuration, and examples, see the [backends documentation](docs/about/backends.md).

## Features

Available now, or planned for v0.7:

Planned:

- Improved native performance for PyTorch-only models.
- Improved large MoE (Mixture of Experts) performance for both Megatron Core training and generation.
- Resiliency: fault tolerance and auto-scaling support.
- On-policy cross-tokenizer distillation: cross-tokenizer support for the on-policy (MOPD) recipe. Today MOPD is same-tokenizer; cross-tokenizer xToken is off-policy.
- New models: Qwen3-Next, Minimax.

Available:

- **X-Token Off-Policy Distillation**: distillation across mismatched student and teacher tokenizers via a precomputed projection matrix.
- **Muon Optimizer**: support for this optimizer in SFT and RL.
- **Megatron Inference**: faster Megatron inference, with no weight conversion step.
- **SGLang Inference**: SGLang rollout support.
- **Speculative Decoding**: for rollout acceleration and training.
- **New Models**: Nemotron-Super, Qwen3.5, GLM Flash-4.7.
- **Algorithms**: GDPO, plus LoRA support for GRPO and DPO.
- **Distributed Training**: Ray-based infrastructure.
- **Environment Support and Isolation**: multi-environment training and dependency isolation between components.
- **Worker Isolation**: process isolation between RL actors, so global state is not a concern.
- **Learning Algorithms**: GRPO/GSPO/DAPO, SFT (with LoRA), DPO, and on-policy distillation.
- **Multi-Turn RL**: multi-turn generation and training for tool use, games, and similar settings. See the [sliding puzzle example](examples/run_grpo_sliding_puzzle.py) and the [GRPO guide](docs/guides/grpo.md).
- **Advanced Parallelism with DTensor**: PyTorch FSDP2, TP, CP, and SP through NeMo AutoModel.
- **Larger Models with Longer Sequences**: Megatron Core parallelism (TP/PP/CP/SP/EP/FSDP) through NeMo Megatron Bridge.
- **Sequence Packing**: available in both DTensor and Megatron Core, which matters for training throughput.
- **Fast Generation**: vLLM backend for rollout.
- **Hugging Face Integration**: out of the box on the DTensor path, with checkpoint conversion for the Megatron path through Megatron Bridge.
- **End-to-End FP8 Low-Precision Training**: Megatron Core FP8 training and FP8 vLLM generation.
- **Vision Language Models (VLM)**: SFT and GRPO on VLMs.
- **Async RL**: asynchronous rollouts and replay buffers for off-policy training, including a fully asynchronous GRPO.
- **Nemo-Gym Integration**: RL environment integration.
- **GB200**: container support for GB200.

## Quick Start

> [!TIP]
> **Recommended:** use the pre-built NGC container to skip manual system dependency setup. The container ships with CUDA, cuDNN, vLLM, and SGLang already installed.
>
> ```sh
> docker pull nvcr.io/nvidia/nemo-rl:latest
> git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
> cd nemo-rl
> # export HF_TOKEN=hf_...                        # required for gated models (e.g. Llama)
> # export HF_HOME=~/.cache/huggingface           # model and tokenizer cache
> # export HF_DATASETS_CACHE=~/.cache/huggingface/datasets  # dataset cache
> docker run --rm -it \
>   -u root \
>   --runtime=nvidia \
>   --gpus all \
>   --shm-size=64g \
>   --ulimit memlock=-1 \
>   -v $PWD:/opt/nemo-rl \
>   -v ${HF_HOME:-$HOME/.cache/huggingface}:/hf_home \
>   -v ${HF_DATASETS_CACHE:-$HOME/.cache/huggingface/datasets}:/hf_datasets_cache \
>   -e HF_HOME=/hf_home \
>   -e HF_DATASETS_CACHE=/hf_datasets_cache \
>   -e HF_TOKEN \
>   -e WANDB_API_KEY \
>   -w /opt/nemo-rl \
>   nvcr.io/nvidia/nemo-rl:latest \
>   bash
> ```
>
> Then inside the container: `uv run python examples/run_grpo.py`
>
> See the [Installation guide](docs/about/installation.md#docker-quickstart) for details.

### Bare-Metal Quick Start

Use this quick start to get going with either the native PyTorch DTensor backend or the Megatron Core backend.

> [!NOTE]
> The two training backends are independent. You can install and use either one on its own.

For more examples and setup details, continue to the [Prerequisites](#prerequisites) section.

**Clone and create the environment** (both backends):

```sh
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl
uv venv
```

*Note:* if you previously ran without checking out the submodules, you may need to rebuild the virtual environments by setting `NRL_FORCE_REBUILD_VENVS=true`. See [Tips and Tricks](#tips-and-tricks).

**Run GRPO (DTensor)**:

```sh
uv run python examples/run_grpo.py
```

**Run GRPO (Megatron)**:

```sh
uv run examples/run_grpo.py \
--config examples/configs/grpo_math_1B_megatron.yaml
```

> [!TIP]
> **Smoke test:** to validate your install end-to-end more quickly, run the smoke recipe. It switches to GSM8K and caps the run at 10 steps:
> ```sh
> uv run examples/run_grpo.py --config examples/configs/grpo_smoke.yaml
> ```

## Prerequisites

Clone **NeMo RL**.

```sh
git clone git@github.com:NVIDIA-NeMo/RL.git nemo-rl --recursive
cd nemo-rl

# If you have already cloned without the recursive option, you can initialize the submodules recursively
git submodule update --init --recursive

# Different branches of the repo can have different pinned versions of these third-party submodules. Ensure
# submodules are automatically updated after switching branches or pulling updates by configuring git with:
# git config submodule.recurse true

# **NOTE**: this setting will not download **new** or remove **old** submodules with the branch's changes.
# You will have to run the full `git submodule update --init --recursive` command in these situations.
```

If you are using the Megatron backend on bare metal (outside of a container), you may need to install the cuDNN headers as well. Here is how you check and install them:

```sh
# Check if you have libcudnn installed
dpkg -l | grep cudnn.*cuda

# Find the version you need here: https://developer.nvidia.com/cudnn-downloads?target_os=Linux&target_arch=x86_64&Distribution=Ubuntu&target_version=20.04&target_type=deb_network
# As an example, these are the "Linux Ubuntu 20.04 x86_64" instructions
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install cudnn  # Will install cuDNN meta packages that point to the latest versions
# sudo apt install cudnn9-cuda-13  # Will install cuDNN version 9.x.x compiled for cuda 13.x (CUDA 13 is the current primary)
# sudo apt install cudnn9-cuda-13-2  # Will install cuDNN version 9.x.x compiled for cuda 13.2 specifically
```

If you run into problems installing vLLM's dependency `deep_ep` on bare metal (outside of a container), you may need to install `libibverbs-dev` as well:

```sh
sudo apt-get update
sudo apt-get install libibverbs-dev
```

For faster setup and environment isolation, the project uses [uv](https://docs.astral.sh/uv/). Follow [these instructions](https://docs.astral.sh/uv/getting-started/installation/) to install uv.

Then initialize the NeMo RL project virtual environment:

```sh
uv venv
```

> [!NOTE]
> Do not use `-p/--python`. Let `uv venv` read the version from `.python-version`, so the Python version is always the one the project prescribes.

Use `uv run` to launch all commands. It installs packages as needed and keeps your environment in sync with the lock file.

> [!IMPORTANT]
> **Bare metal only (skip if using the NeMo RL container):** if you use the Megatron backend (`--extra mcore`), set these environment variables so Transformer Engine uses the pip-installed cuDNN instead of a potentially mismatched system version:
> ```sh
> export CUDNN_HOME=.venv/lib/python3.13/site-packages/nvidia/cudnn
> export LD_LIBRARY_PATH=".venv/lib/python3.13/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"
> # Verify (should match nvidia-cudnn-cu13 version in pyproject.toml, currently 9.20.0):
> # uv run --extra mcore python -c "import transformer_engine.pytorch as te; print(te.get_cudnn_version())"
> ```
> See [docs/about/installation.md](docs/about/installation.md#configure-cudnn-for-transformer-engine-bare-metal-only) for details.

> [!NOTE]
> - It is not recommended to activate the `venv`. Use `uv run <command>` instead, so the environment is consistent across shells and sessions. Example: `uv run python examples/run_grpo.py`
> - Make sure your system has the appropriate CUDA drivers installed, and that your PyTorch version is compatible with both your CUDA setup and your hardware.
> - If you change dependencies in `pyproject.toml`, force a rebuild of the virtual environments by setting `NRL_FORCE_REBUILD_VENVS=true` the next time you launch a run.
> - **Reminder**: set `HF_HOME`, `WANDB_API_KEY`, and `HF_DATASETS_CACHE` (if needed). You also need a `huggingface-cli login` for Llama models.

## GRPO

There is a reference GRPO configuration for math benchmarks that uses the [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) dataset.

You can read about the details of the GRPO implementation [here](docs/guides/grpo.md).

### GRPO Single Node

To run GRPO on a single GPU for `Qwen/Qwen2.5-1.5B`:

```sh
# Run the GRPO math example using a 1B parameter model
uv run python examples/run_grpo.py
```

By default this uses the configuration in `examples/configs/grpo_math_1B.yaml`. You can customize parameters with command-line overrides. For example, to run on 8 GPUs:

```sh
# Run the GRPO math example using a 1B parameter model using 8 GPUs
uv run python examples/run_grpo.py \
  cluster.gpus_per_node=8
```

You can override any of the parameters listed in the YAML configuration file. For example:

```sh
uv run python examples/run_grpo.py \
  policy.model_name="meta-llama/Llama-3.2-1B-Instruct" \
  checkpointing.checkpoint_dir="results/llama1b_math" \
  logger.wandb_enabled=True \
  logger.wandb.name="grpo-llama1b_math" \
  logger.num_val_samples_to_print=10
```

The default configuration uses the DTensor training backend. There is also a config, `examples/configs/grpo_math_1B_megatron.yaml`, which is set up to use the Megatron backend out of the box.

To train using this config on a single GPU:

```sh
# Run a GRPO math example on 1 GPU using the Megatron backend
uv run python examples/run_grpo.py \
  --config examples/configs/grpo_math_1B_megatron.yaml
```

For additional details on supported backends and how to configure the training backend for your setup, refer to the [Training Backends documentation](docs/about/backends.md).

### GRPO Multi-node

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=2

# grpo_math_8b uses Llama-3.1-8B-Instruct model
COMMAND="uv run ./examples/run_grpo.py --config examples/configs/grpo_math_8B.yaml cluster.num_nodes=2 checkpointing.checkpoint_dir='results/llama8b_2nodes' logger.wandb_enabled=True logger.wandb.name='grpo-llama8b_math'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

The required `CONTAINER` can be built by following the instructions in the [Docker documentation](docs/docker.md).

#### GRPO Qwen2.5-32B

This section outlines how to run GRPO for Qwen2.5-32B with a 16k sequence length.

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=32

# Download Qwen before the job starts to avoid spending time downloading during the training loop
HF_HOME=/path/to/hf_home huggingface-cli download Qwen/Qwen2.5-32B

# Ensure HF_HOME is included in your MOUNTS
HF_HOME=/path/to/hf_home \
COMMAND="uv run ./examples/run_grpo.py --config examples/configs/grpo_math_8B.yaml policy.model_name='Qwen/Qwen2.5-32B' policy.generation.vllm_cfg.tensor_parallel_size=4 policy.max_total_sequence_length=16384 cluster.num_nodes=${NUM_ACTOR_NODES} policy.dtensor_cfg.enabled=True policy.dtensor_cfg.tensor_parallel_size=8 policy.dtensor_cfg.sequence_parallel=True policy.dtensor_cfg.activation_checkpointing=True checkpointing.checkpoint_dir='results/qwen2.5-32b' logger.wandb_enabled=True logger.wandb.name='qwen2.5-32b'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

#### GRPO Multi-Turn

Multi-turn generation and training is supported, which covers tool use, games, and similar settings. A reference example trains a model to play a Sliding Puzzle Game:

```sh
uv run python examples/run_grpo_sliding_puzzle.py
```

## Distillation

NeMo RL supports two distillation recipes:

| Recipe | Multi-teacher | Asynchronous | Policy | Loss | Tokenizer | Backend |
|---|---|---|---|---|---|---|
| MOPD | Yes | Yes | On-policy | Top-1 sampled (RL-style) | Same | Megatron |
| xToken | Yes | No (sync) | Off-policy | Full-logit (KL) | Same or different | DTensor V2 |

## On-policy Distillation

There is an example on-policy distillation experiment that uses the [DeepScaler dataset](https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview).

### On-policy Distillation Single Node

To run on-policy distillation on a single GPU using `Qwen/Qwen3-1.7B-Base` as the student and `Qwen/Qwen3-4B` as the teacher:

```sh
uv run python examples/run_distillation.py
```

Customize parameters with command-line overrides. For example:

```sh
uv run python examples/run_distillation.py \
  policy.model_name="Qwen/Qwen3-1.7B-Base" \
  teacher.model_name="Qwen/Qwen3-4B" \
  cluster.gpus_per_node=8
```

### On-policy Distillation Multi-node

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_distillation.py --config examples/configs/distillation_math.yaml cluster.num_nodes=2 cluster.gpus_per_node=8 checkpointing.checkpoint_dir='results/distill_2nodes' logger.wandb_enabled=True logger.wandb.name='distill-2nodes'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

## X-Token Off-Policy Distillation

This recipe supports off-policy distillation between a student and a teacher that **do not share a tokenizer** (cross-tokenizer, or "x-token", distillation). For example, distilling a `Qwen/Qwen3-4B` teacher into a `meta-llama/Llama-3.2-1B` student. The reference recipe trains on the ungated, CC-BY-4.0 [Nemotron-Pretraining-Specialized-v1.1](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.1) corpus (`Nemotron-Pretraining-Formal-Logic` subset).

You can read about the details of the x-token distillation implementation [here](docs/guides/xtoken-off-policy-distillation.md) and [here](https://arxiv.org/abs/2605.21699), including how the (student, teacher) projection matrix is built and how the loss modes work.

Before launching a run, build the projection matrix for your (student, teacher) tokenizer pair:

```sh
./tools/x_token/build_projection_matrix.sh \
  --student-model meta-llama/Llama-3.2-1B \
  --teacher-model Qwen/Qwen3-4B \
  --runtime-top-k 4 \
  --final-output cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt
```

> [!NOTE]
> X-token distillation runs on the DTensor V2 backend only, and the student and teacher must be colocated on the same node (teacher logits travel via CUDA IPC).

### X-Token Off-Policy Distillation Single Node

To run x-token distillation on a single node using `meta-llama/Llama-3.2-1B` as the student and `Qwen/Qwen3-4B` as the teacher:

```sh
uv run python examples/run_xtoken_off_policy_distillation.py \
  teachers.0.projection_matrix_path=cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt
```

By default this uses the configuration in `examples/configs/xtoken_off_policy_distillation.yaml`. The projection matrix path (per teacher) is the only required override. You can customize other parameters with command-line overrides. For example:

```sh
uv run python examples/run_xtoken_off_policy_distillation.py \
  teachers.0.projection_matrix_path=cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt \
  policy.model_name="meta-llama/Llama-3.2-1B" \
  teachers.0.model_name="Qwen/Qwen3-4B" \
  cluster.gpus_per_node=8
```

### X-Token Off-Policy Distillation Multi-node

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_xtoken_off_policy_distillation.py --config examples/configs/xtoken_off_policy_distillation.yaml teachers.0.projection_matrix_path='cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt' cluster.num_nodes=2 cluster.gpus_per_node=8 checkpointing.checkpoint_dir='results/xtoken_distill_2nodes' logger.wandb_enabled=True logger.wandb.name='xtoken-distill-2nodes'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

## Supervised Fine-Tuning (SFT)

There are example SFT experiments using various datasets, including [SQuAD](https://rajpurkar.github.io/SQuAD-explorer/), OpenAI format datasets (with tool calling support), and custom JSONL datasets. For details on supported datasets and configurations, see the [SFT documentation](docs/guides/sft.md).

### SFT Single Node

The default SFT configuration runs on a single GPU. To start the experiment:

```sh
uv run python examples/run_sft.py
```

This fine-tunes the `Llama3.2-1B` model on the SQuAD dataset using 1 GPU.

To use multiple GPUs on a single node, modify the cluster configuration. This also lets you increase the model and batch size:

```sh
uv run python examples/run_sft.py \
  policy.model_name="meta-llama/Meta-Llama-3-8B" \
  policy.train_global_batch_size=128 \
  sft.val_global_batch_size=128 \
  cluster.gpus_per_node=8
```

Refer to `examples/configs/sft.yaml` for a full list of parameters that can be overridden.

### SFT Multi-node

```sh
# Run from the root of NeMo RL repo
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_sft.py --config examples/configs/sft.yaml cluster.num_nodes=2 cluster.gpus_per_node=8 checkpointing.checkpoint_dir='results/sft_llama8b_2nodes' logger.wandb_enabled=True logger.wandb.name='sft-llama8b'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

## DPO

There is a sample DPO (Direct Preference Optimization) experiment that uses the [HelpSteer3 dataset](https://huggingface.co/datasets/nvidia/HelpSteer3) for preference-based training.

### DPO Single Node

The default DPO experiment is configured to run on a single GPU. To launch the experiment:

```sh
uv run python examples/run_dpo.py
```

This trains `Llama3.2-1B-Instruct` on 1 GPU.

If you have access to more GPUs, you can update the experiment accordingly. To run on 8 GPUs, update the cluster configuration and switch to an 8B Llama3.1 Instruct model:

```sh
uv run python examples/run_dpo.py \
  policy.model_name="meta-llama/Llama-3.1-8B-Instruct" \
  policy.train_global_batch_size=256 \
  cluster.gpus_per_node=8
```

Any of the DPO parameters can be customized from the command line. For example:

```sh
uv run python examples/run_dpo.py \
  dpo.sft_loss_weight=0.1 \
  dpo.preference_average_log_probs=True \
  checkpointing.checkpoint_dir="results/llama_dpo_sft" \
  logger.wandb_enabled=True \
  logger.wandb.name="llama-dpo-sft"
```

Refer to `examples/configs/dpo.yaml` for a full list of parameters that can be overridden. For an explanation of how to add your own DPO dataset, refer to the [DPO documentation](docs/guides/dpo.md).

### DPO Multi-node

For distributed DPO training across multiple nodes, modify the following script for your use case:

```sh
# Run from the root of NeMo RL repo
## number of nodes to use for your job
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_dpo.py --config examples/configs/dpo.yaml cluster.num_nodes=2 cluster.gpus_per_node=8 dpo.val_global_batch_size=32 checkpointing.checkpoint_dir='results/dpo_llama81_2nodes' logger.wandb_enabled=True logger.wandb.name='dpo-llama1b'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

## RM

There is a sample RM (reward model) experiment that uses the [HelpSteer3 dataset](https://huggingface.co/datasets/nvidia/HelpSteer3) for preference-based training.

### RM Single Node

The default RM experiment is configured to run on a single GPU. To launch the experiment:

```sh
uv run python examples/run_rm.py
```

This trains a RM based on `meta-llama/Llama-3.2-1B-Instruct` on 1 GPU.

If you have access to more GPUs, you can update the experiment accordingly. To run on 8 GPUs, update the cluster configuration:

```sh
uv run python examples/run_rm.py cluster.gpus_per_node=8
```

Refer to the [RM documentation](docs/guides/rm.md) for more information.

### RM Multi-node

For distributed RM training across multiple nodes, modify the following script for your use case:

```sh
# Run from the root of NeMo RL repo
## number of nodes to use for your job
NUM_ACTOR_NODES=2

COMMAND="uv run ./examples/run_rm.py --config examples/configs/rm.yaml cluster.num_nodes=2 cluster.gpus_per_node=8 checkpointing.checkpoint_dir='results/rm_llama1b_2nodes' logger.wandb_enabled=True logger.wandb.name='rm-llama1b-2nodes'" \
CONTAINER=YOUR_CONTAINER \
MOUNTS="$PWD:$PWD" \
sbatch \
    --nodes=${NUM_ACTOR_NODES} \
    --account=YOUR_ACCOUNT \
    --job-name=YOUR_JOBNAME \
    --partition=YOUR_PARTITION \
    --time=4:0:0 \
    --gres=gpu:8 \
    ray.sub
```

> [!NOTE]
> For GB200 systems with 4 GPUs per node, use `--gres=gpu:4` instead.

## Evaluation

Evaluation tools are included to assess model capabilities.

### Convert Model Format (Optional)

If you trained a model and saved the checkpoint in the PyTorch DCP (Distributed Checkpoint) format, convert it to the Hugging Face format before running evaluation:

```sh
# Example for a GRPO checkpoint at step 170
uv run python examples/converters/convert_dcp_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --dcp-ckpt-path results/grpo/step_170/policy/weights/ \
    --hf-ckpt-path results/grpo/hf
```

If you have a model saved in Megatron format, use the following command to convert it to Hugging Face format prior to running evaluation. This script requires Megatron Core, so launch it with the mcore extra:

```sh
# Example for a GRPO checkpoint at step 170
uv run --extra mcore python examples/converters/convert_megatron_to_hf.py \
    --config results/grpo/step_170/config.yaml \
    --megatron-ckpt-path results/grpo/step_170/policy/weights/iter_0000000 \
    --hf-ckpt-path results/grpo/hf
```

If you trained with **LoRA on the Megatron backend**, use the LoRA merger to fold the adapter weights into the base model and export a standalone Hugging Face checkpoint:

```sh
uv run --extra mcore python examples/converters/convert_lora_to_hf.py \
    --base-ckpt <path_to_base_megatron_checkpoint>/iter_0000000 \
    --adapter-ckpt <path_to_lora_adapter_checkpoint>/iter_0000000 \
    --hf-model-name <huggingface_model_name> \
    --hf-ckpt-path results/lora_merged_hf
```

> **Note:** adjust the paths according to your training output directory structure.

For an explanation of checkpointing, refer to the [Checkpointing documentation](docs/design-docs/checkpointing.md).

### Run Evaluation

Run the evaluation script with the converted model:

```sh
uv run python examples/run_eval.py generation.model_name=$PWD/results/grpo/hf
```

Run the evaluation script with custom settings:

```sh
# Example: Evaluation of DeepScaleR-1.5B-Preview on MATH-500 using 8 GPUs
#          Pass@1 accuracy averaged over 16 samples for each problem
uv run python examples/run_eval.py \
    --config examples/configs/evals/math_eval.yaml \
    generation.model_name=agentica-org/DeepScaleR-1.5B-Preview \
    generation.temperature=0.6 \
    generation.top_p=0.95 \
    generation.vllm_cfg.max_model_len=32768 \
    data.dataset_name=math500 \
    eval.num_tests_per_prompt=16 \
    cluster.gpus_per_node=8
```

> **Note:** evaluation results may vary slightly due to factors such as sampling parameters, random seed, inference engine version, and inference engine settings.

Refer to `examples/configs/evals/eval.yaml` for a full list of parameters that can be overridden. For an explanation of evaluation, refer to the [Evaluation documentation](docs/guides/eval.md).

## Set Up Clusters

For instructions on setting up and launching NeMo RL on Slurm or Kubernetes clusters, see the dedicated [Set Up Clusters](docs/cluster.md) documentation.

## Tips and Tricks

- If you forget to initialize the NeMo and Megatron submodules when cloning the repository, you may run into an error like this:

  ```sh
  ModuleNotFoundError: No module named 'megatron'
  ```

  If you see this error, there is likely an issue with your virtual environments. To fix it, first initialize the submodules:

  ```sh
  git submodule update --init --recursive
  ```

  and then force a rebuild of the virtual environments by setting `NRL_FORCE_REBUILD_VENVS=true` the next time you launch a run:

  ```sh
  NRL_FORCE_REBUILD_VENVS=true uv run examples/run_grpo.py ...
  ```

- Large amounts of memory fragmentation can occur when running models without support for FlashAttention2. If an OOM (out of memory) error occurs after a few iterations of training, it may help to tweak the allocator settings to reduce fragmentation. To do so, specify [`max_split_size_mb`](https://docs.pytorch.org/docs/2.12/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf) at **either** one of the following places:
  1. Launch training with:
  ```sh
  # This will globally apply to all Ray actors
  PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:64 uv run python examples/run_dpo.py ...
  ```
  2. Make the change more permanently by adding this flag in the training configuration:
  ```yaml
  policy:
    # ...
    dtensor_cfg:
      env_vars:
        PYTORCH_CUDA_ALLOC_CONF: "max_split_size_mb:64"
  ```

## Citation

If you use NeMo RL in your research, please cite it using the following BibTeX entry:

```bibtex
@misc{nemo-rl,
title = {NeMo RL: A Scalable and Efficient Post-Training Library},
howpublished = {\url{https://github.com/NVIDIA-NeMo/RL}},
year = {2025},
note = {GitHub repository},
}
```

## Contributing

NeMo RL would like to acknowledge the adoption and contribution by the following community partners: Google, Argonne National Labs, Atlassian, Camfer, Domyn, Future House, Inflection AI, Lila, Paypal, Pegatron, PyTorch, Radical AI, Samsung, SB Instituition, Shanghai AI Lab, Speakleash, Sword Health, TII, NVIDIA Nemotron team, and many others.

NeMo RL is the re-architected repo of [NeMo Aligner](https://github.com/NVIDIA/NeMo-Aligner), which was one of the earlier LLM reinforcement learning libraries and has inspired other open-source libraries such as [VeRL](https://github.com/volcengine/verl), [SkyRL](https://github.com/NovaSky-AI/SkyRL), and [ROLL](https://github.com/alibaba/ROLL).

Contributions are welcome. Please see the [Contributing Guidelines](https://github.com/NVIDIA-NeMo/RL/blob/main/CONTRIBUTING.md) for more information on how to get involved.

## Licenses

NVIDIA NeMo RL is licensed under the [Apache License 2.0](https://github.com/NVIDIA-NeMo/RL/blob/main/LICENSE).
