# Audio-Visual Speech Separation (AVSS) with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#how-to-use">How To Use</a> •
  <a href="#experiment-logs">Experiment Logs</a> •
  <a href="#generative-ai-disclosure">Generative AI Disclosure</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This project implements audio-visual speech separation with PyTorch for the [HSE DLA course](https://github.com/markovka17/dla). It uses a Swift-Net-based model to separate mixed speech using visual features extracted from the speakers’ mouth crops.

## Installation

### Installation with uv

The project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies.

1. Install uv using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/). On Linux or macOS, you can run:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Clone the repository with its submodules and install the project:

   ```bash
   git clone --recurse-submodules https://github.com/DogeSavior3/DLA_AVSS_project.git
   cd DLA_AVSS_project
   uv sync --locked --python 3.13
   ```

   If you already cloned the repository, run `git submodule update --init --recursive` from its root before running `uv sync`.

   uv creates `.venv` and downloads Python 3.13 if needed. It installs the locked dependencies and builds the project with the version of setuptools required by `pyproject.toml`. The build needs the submodule at `third_party/lipreading` to make the `lipreading` package importable.

   `requirements.txt` lists the direct dependencies with versions from `uv.lock`. The lockfile pins the full set of Python dependencies, including transitive dependencies, so you can reproduce the training environment with `uv sync --locked`.

### Installation with pip

With Python 3.13 installed, clone the repository and install it in a virtual environment:

```bash
git clone --recurse-submodules https://github.com/DogeSavior3/DLA_AVSS_project.git
cd DLA_AVSS_project
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The last command installs the project and exposes the `lipreading` package. pip installs `setuptools>=64` in an isolated build environment and resolves transitive runtime dependencies when installing `requirements.txt`.

## How To Use

Run the commands below from the repository root.

**If you installed with uv**, prefix the commands with `uv run`. For example:

```bash
uv run accelerate launch --config_file src/configs/accelerate/single.yaml \
  train.py --config-name YOUR_TRAIN_CONFIG
```

**If you installed with pip**, activate the virtual environment and run the commands as shown:

```bash
source .venv/bin/activate
```

### Training

If your training config reads environment variables, you may export them in your shell or copy [`.env.example`](.env.example) to `.env` and fill in the values your config uses. To load `.env` with uv, start the training command with `uv run --env-file .env accelerate launch`. With an activated virtual environment, run `set -a; source .env; set +a` in Bash or Zsh before launching training.

To train on one CUDA GPU:

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml \
  train.py --config-name YOUR_TRAIN_CONFIG
```

To train on multiple CUDA GPUs on one machine, set `--num_processes` to the number of GPUs to use:

```bash
accelerate launch --config_file src/configs/accelerate/multigpu.yaml --num_processes 2 \
  train.py --config-name YOUR_TRAIN_CONFIG
```

Training configs are in [`src/configs`](src/configs). Add Hydra overrides after the config name, for example `trainer.n_epochs=10`. Set the dataset paths in your chosen training config to match your dataset layout.

Run the audio-only Swift-Net baseline with `python train.py --config-name swiftnet_audio data_dir=/path/to/dataset`.

For the final audio-visual run, use:

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml \
  train.py --config-name swiftnet_av_final \
  data_dir=/path/to/dataset trainer.hf_repo_id=org/model
```

Use `swiftnet_av_smoke` with the same overrides for the reduced MPS run. Set `COMET_API_KEY` and authenticate with Hugging Face before running the AV profiles, or pass `trainer.hf_push_to_hub=false trainer.hf_repo_id=null` to skip Hugging Face uploads.

### Inference

The repository includes a generic dataset inference entry point. For Swift-Net evaluation, supply a Hydra config with a compatible dataset, collate function, and metrics, using [`inference.yaml`](src/configs/inference.yaml) as a starting point.

```bash
accelerate launch --config_file src/configs/accelerate/single.yaml \
  inference.py --config-name YOUR_INFERENCE_CONFIG \
  inferencer.from_pretrained=/path/to/checkpoint-best/model_weights
```

Set `inferencer.from_pretrained` to a Hugging Face model ID or a local `model_weights` directory.
The architecture, parameter count, and evaluation results of our Swift-Net model are described in [report.pdf](report.pdf).

You can try the model in Google Colab on our example or on your own data using [avss_demo.ipynb](avss_demo.ipynb).

### Evaluate separated audio

After inference, point `--data_dir` to the folder containing `mix/`, `s1/`, and `s2/`, and `--separated_dir` to the folder containing the predicted WAV files.

```bash
python calc_metrics.py --data_dir demo/audio --separated_dir demo/separated
```

The script matches the two outputs to s1 and s2 by mean SI-SNRi and saves one row per matched pair with both identifiers and all six metrics to `metrics.csv` in the repository root.

### Kaggle inference benchmark

In Kaggle, open [avss_benchmark.ipynb](avss_benchmark.ipynb), attach `mikhailkorol/avss-dataset`, enable Internet and GPU, and grant access to `GIT_TOKEN` and `HUGGINGFACE_TOKEN`. Set `REPO_BRANCH` to a published branch with the benchmark and adjust `DATA_DIR` if needed. The notebook installs dependencies, clones the repo with the lipreading submodule, loads the default weights from [`inference_demo.yaml`](src/configs/inference_demo.yaml), and saves `/kaggle/working/avss_benchmark.json`.

For a local run, install `psutil` in the inference environment and run from the repo root. Set `HF_TOKEN` for private weights, use `--checkpoint /path/to/model_weights` for local weights, or select `--device cpu` without CUDA.

```bash
python benchmark_avss.py --data-dir data/dla_dataset/dla_dataset \
  --device both --output avss_benchmark.json
```

CPU and GPU use the same single mix from the selected split (`val` in the notebook, `test` in the CLI by default) and its two mouth crops (`--mix` selects the WAV). Timings use warmed-up FP32 with file I/O and checkpoint loading outside the timer.

| Measurement | Method |
| --- | --- |
| Full pipeline (`full_pipeline`) | Starts with the mix and mouth crops in CPU memory. Includes video encoding, separation, reconstruction and device transfers. Returns audio to CPU memory. |
| SwiftNet (`separator`) | Starts with the mix and precomputed video embeddings on the target device. The reconstructed audio stays there. |
| CPU memory | Samples peak process RSS during one step, including Python and both loaded models. |
| GPU memory | Records peak memory allocated and reserved by PyTorch's CUDA allocator during one step. |
| MACs and FLOPs | A separate CPU pass with `FlopCounterMode` counts convolutions and matrix products, including LSTM and attention, at two FLOPs per MAC. The estimate excludes FFTs, normalization and elementwise operations. |

Both inference timings report mean, median and p95 latency, throughput, and real-time factor. The report also lists parameter counts and weight-file sizes.

Set `PRETTY = True` in the notebook for summary tables, or pass `--pretty` to the CLI for a text report. Both round displayed decimals to two places. The JSON file stores full-precision values.

## Experiment Logs

- [Initial experiments on Comet](https://www.comet.com/mikhail-korol/dla-avss)
- [Final experiments on Comet](https://www.comet.com/liskirill37/dla-avss)

## Generative AI Disclosure

Generative AI assisted with writing this README and the demo notebook ([`avss_demo.ipynb`](avss_demo.ipynb)), and with improving the inference benchmarking workflow. The exact model versions and original prompts are pending confirmation. See the separate [prompt log](AI_PROMPT_LOG.md) for the tasks to document. The project authors take responsibility for all issues and mistakes in the submitted work.

## Credits

- This repository is based on the [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).
- The visual feature extractor uses [Lipreading using Temporal Convolutional Networks](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks), included as a Git submodule.
- The separation model is based on Swift-Net by Sang et al. [Paper](https://arxiv.org/abs/2506.06689) · [Official implementation](https://github.com/JusperLee/Swift-Net)

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
