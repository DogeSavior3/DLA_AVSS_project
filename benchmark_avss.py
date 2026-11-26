"""Benchmark one AVSS dataset item on CPU and/or CUDA."""

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
from huggingface_hub import snapshot_download
from hydra import compose, initialize_config_dir
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from transformers import AutoModel

from src.model import register_models
from src.utils.io_audio import load_audio
from src.utils.io_utils import ROOT_PATH
from src.utils.io_video import load_video

MIB = 1024**2
CONFIG_PATH = ROOT_PATH / "src/configs/inference_demo.yaml"


def load_demo_model(checkpoint, subfolder=""):
    register_models()
    model, info = AutoModel.from_pretrained(
        checkpoint,
        subfolder=subfolder,
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        if info.get(key):
            raise ValueError(f"Checkpoint is incompatible: {key}: {info[key]}")
    if not model.config.use_video_features or model.config.n_sources != 2:
        raise ValueError(
            "The benchmark requires an audiovisual checkpoint for two sources."
        )
    return model.eval()


def load_video_extractor(checkpoint, device):
    lipreading = str(ROOT_PATH / "third_party/lipreading")
    if lipreading not in sys.path:
        sys.path.insert(0, lipreading)
    from src.video_encoder.video_encoder import VideoFeatureExtractor

    return VideoFeatureExtractor(checkpoint, device=device)


def load_sample(data_dir, split, mix_name):
    mix_dir = data_dir / "audio" / split / "mix"
    mouths_dir = data_dir / "mouths"
    if not mix_dir.is_dir() or not mouths_dir.is_dir():
        raise ValueError(f"Expected {mix_dir} and {mouths_dir} to exist.")
    if mix_name is not None and (
        Path(mix_name).name != mix_name or Path(mix_name).suffix.lower() != ".wav"
    ):
        raise ValueError("--mix must be a WAV filename in the selected split.")

    candidates = [mix_dir / mix_name] if mix_name else sorted(mix_dir.glob("*.wav"))
    for mix_path in candidates:
        speakers = mix_path.stem.split("_")
        if len(speakers) != 2 or not mix_path.is_file():
            continue
        mouths = [mouths_dir / f"{speaker}.npz" for speaker in speakers]
        if not all(path.is_file() for path in mouths):
            continue
        mix, sample_rate = load_audio(str(mix_path))
        clips = [load_video(str(path)) for path in mouths]
        if (
            clips[0].shape != clips[1].shape
            or clips[0].shape[1:] != (96, 96)
            or clips[0].shape[0] == 0
        ):
            raise ValueError(
                f"Expected two equally sized [T, 96, 96] videos for {mix_path.name}."
            )
        return mix_path.name, mix.unsqueeze(0), clips, sample_rate
    raise FileNotFoundError(
        f"No WAV with two matching mouth crops for {mix_name or mix_dir}."
    )


def find_checkpoint(settings, local_checkpoint):
    if local_checkpoint is not None:
        return local_checkpoint, {"local_path": str(local_checkpoint.resolve())}

    subfolder = settings.subfolder or ""
    local_source = ROOT_PATH / settings.from_pretrained
    if local_source.is_dir():
        checkpoint = local_source / subfolder
        return checkpoint, {"local_path": str(checkpoint.resolve())}

    prefix = f"{subfolder}/" if subfolder else ""
    snapshot = Path(
        snapshot_download(
            repo_id=settings.from_pretrained,
            allow_patterns=[f"{prefix}config.json", f"{prefix}model*.safetensors*"],
        )
    )
    return snapshot / subfolder, {
        "repo": settings.from_pretrained,
        "revision": snapshot.name,
        "subfolder": subfolder,
    }


def model_stats(module, checkpoint_files):
    return {
        "parameters": sum(p.numel() for p in module.parameters()),
        "checkpoint_bytes": sum(path.stat().st_size for path in checkpoint_files),
    }


def count_flops(separator, mix, encode_video):
    with FlopCounterMode(display=False) as encoder_counter:
        features = encode_video()

    # Expose the LSTM and attention matrix products to the counter on CPU.
    mkldnn_enabled = torch.backends.mkldnn.enabled
    mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mkldnn.enabled = False
        torch.backends.mha.set_fastpath_enabled(False)
        with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
            separator(mix, features)
    finally:
        torch.backends.mkldnn.enabled = mkldnn_enabled
        torch.backends.mha.set_fastpath_enabled(mha_fastpath)
    return {
        "separator": counter.get_total_flops(),
        "video_encoder": encoder_counter.get_total_flops(),
    }


def measure_cpu_memory(run):
    process = psutil.Process()
    baseline = peak = process.memory_info().rss
    stop = Event()

    def sample_rss():
        nonlocal peak
        while not stop.wait(0.002):
            peak = max(peak, process.memory_info().rss)

    sampler = Thread(target=sample_rss)
    sampler.start()
    try:
        output = run()
    finally:
        stop.set()
        sampler.join()
    peak = max(peak, process.memory_info().rss)
    del output
    return {
        "cpu_rss_before_step_mib": baseline / MIB,
        "cpu_peak_rss_mib": peak / MIB,
        "cpu_peak_rss_increase_mib": (peak - baseline) / MIB,
    }


def measure_cuda_memory(run, device):
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    run()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    return {
        "cuda_allocated_before_step_mib": baseline / MIB,
        "cuda_peak_allocated_mib": peak / MIB,
        "cuda_peak_allocated_increase_mib": (peak - baseline) / MIB,
        "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
    }


def benchmark_step(run, device, warmup, steps, audio_seconds):
    for _ in range(warmup):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times = []
    for _ in range(steps):
        start = perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)

    mean = statistics.mean(times)
    median = statistics.median(times)
    if device.type == "cuda":
        memory = measure_cuda_memory(run, device)
    else:
        memory = measure_cpu_memory(run)
    return {
        "mean_ms": mean,
        "median_ms": median,
        "p95_ms": float(torch.quantile(torch.tensor(times, dtype=torch.float64), 0.95)),
        "steps_per_second": 1000 / mean,
        "real_time_factor": median / (1000 * audio_seconds),
        **memory,
    }


def benchmark_device(
    separator, extractor, mix, encode_video, device, args, audio_seconds
):
    separator.to(device)
    extractor.to(device)

    def full_pipeline():
        return separator(mix.to(device), encode_video().to(device))[
            "reconstructed"
        ].cpu()

    pipeline_metrics = benchmark_step(
        full_pipeline, device, args.warmup, args.steps, audio_seconds
    )
    features = encode_video().to(device)
    mix_on_device = mix.to(device)
    if device.type == "cuda":
        # Keep only SwiftNet and its inputs on the GPU for the separator measurement.
        extractor.cpu()
        torch.cuda.empty_cache()

    def separator_step():
        return separator(mix_on_device, features)["reconstructed"]

    return {
        "full_pipeline": pipeline_metrics,
        "separator": benchmark_step(
            separator_step, device, args.warmup, args.steps, audio_seconds
        ),
    }


def cpu_name():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def format_report(report, depth=0):
    units = {
        "estimated_flops": (10**9, "GFLOPs"),
        "checkpoint_bytes": (MIB, "MiB"),
        "parameters": (10**6, "M params"),
    }
    indent = "  " * depth
    lines = []
    for field, value in report.items():
        key = field.replace("_", " ")
        if isinstance(value, dict):
            if depth == 0 and lines:
                lines.append("")
            title = {"cpu": "CPU", "cuda": "CUDA"}.get(field, key.capitalize())
            lines.append(f"{indent}{title}")
            lines.append(format_report(value, depth + 1))
        else:
            displayed = (
                ", ".join(map(str, value)) if isinstance(value, list) else str(value)
            )
            if isinstance(value, float):
                displayed = f"{value:.2f}"
            if value is None:
                displayed = "—"
            if field in units and type(value) in (int, float):
                scale, unit = units[field]
                displayed += f" ({value / scale:.2f} {unit})"
            lines.append(f"{indent}{key}: {displayed}")
    return "\n".join(lines)


def format_report_markdown(report):
    sample = report["sample"]
    lines = [
        f"### {sample['split']} / {sample['mix']}",
        f"Batch size {sample['batch_size']} · {sample['audio_seconds']:.2f} s of audio",
        "",
        "| Device | Scope | Mean (ms) | Median (ms) | p95 (ms) | Steps/s | RTF | Peak memory |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for device, scopes in report["measurements"].items():
        for scope, metrics in scopes.items():
            if device == "cpu":
                memory = f"{metrics['cpu_peak_rss_mib']:.2f} MiB RSS"
            else:
                memory = f"{metrics['cuda_peak_allocated_mib']:.2f} MiB allocated"
            lines.append(
                f"| {device.upper()} | {scope.replace('_', ' ')} | "
                f"{metrics['mean_ms']:.2f} | {metrics['median_ms']:.2f} | "
                f"{metrics['p95_ms']:.2f} | {metrics['steps_per_second']:.2f} | "
                f"{metrics['real_time_factor']:.2f} | {memory} |"
            )

    lines.extend(
        [
            "",
            "| Scope | Parameters | Weight bytes | MACs | Estimated FLOPs |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for scope, cost in report["compute_and_size"].items():
        params, size, flops = (
            cost[key] for key in ("parameters", "checkpoint_bytes", "estimated_flops")
        )
        lines.append(
            f"| {scope.replace('_', ' ')} | {params} ({params / 1e6:.2f} M) | "
            f"{size} ({size / 2**20:.2f} MiB) | {cost['macs']} | {flops} ({flops / 1e9:.2f} GFLOPs) |"
        )
    return "\n".join(lines)


@torch.inference_mode()
def run_benchmark(args):
    uses_cuda = args.device in ("cuda", "both")
    if uses_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Enable a GPU accelerator in Kaggle or use --device cpu."
        )
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    if uses_cuda:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False

    mix_name, mix, clips, sample_rate = load_sample(args.data_dir, args.split, args.mix)
    audio_seconds = mix.shape[-1] / sample_rate
    config_path = args.config.resolve()
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        settings = compose(config_name=config_path.name).inferencer
    checkpoint, checkpoint_info = find_checkpoint(settings, args.checkpoint)
    weights = sorted(checkpoint.glob("model*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No model*.safetensors in {checkpoint}.")
    separator = load_demo_model(checkpoint).float()
    video_checkpoint = ROOT_PATH / settings.video_checkpoint
    extractor = load_video_extractor(video_checkpoint, "cpu").float().eval()
    costs = {
        "separator": model_stats(separator, weights),
        "video_encoder": model_stats(extractor, [video_checkpoint]),
    }

    def encode_video():
        return torch.stack([extractor(clip) for clip in clips]).unsqueeze(0)

    devices = ("cpu", "cuda") if args.device == "both" else (args.device,)
    timings = {}
    for device_name in devices:
        device = torch.device("cuda:0" if device_name == "cuda" else "cpu")
        print(f"Benchmarking {mix_name} on {device} (batch size 1)", file=sys.stderr)
        timings[device_name] = benchmark_device(
            separator, extractor, mix, encode_video, device, args, audio_seconds
        )

    print("Counting FLOPs on CPU", file=sys.stderr)
    for name, flops in count_flops(separator.cpu(), mix, encode_video).items():
        costs[name].update(macs=flops // 2, estimated_flops=flops)
    costs["full_pipeline"] = {
        key: costs["separator"][key] + costs["video_encoder"][key]
        for key in costs["separator"]
    }

    return {
        "sample": {
            "split": args.split,
            "mix": mix_name,
            "batch_size": 1,
            "sample_rate_hz": sample_rate,
            "audio_samples": mix.shape[-1],
            "audio_seconds": audio_seconds,
            "video_shape_per_speaker": list(clips[0].shape),
        },
        "checkpoint": {**checkpoint_info, "video_file": video_checkpoint.name},
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cpu": cpu_name(),
            "cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(0) if uses_cuda else None,
            "cuda": torch.version.cuda if uses_cuda else None,
        },
        "settings": {
            "warmup_steps": args.warmup,
            "measured_steps": args.steps,
            "dtype": "float32",
        },
        "method": {
            "full_pipeline": (
                "Starts with the audio mix and mouth crops in CPU memory. Includes video "
                "encoding, audio separation, and any device transfers. Ends with the "
                "reconstructed audio in CPU memory."
            ),
            "separator": (
                "Runs SwiftNet with the audio mix and precomputed video embeddings "
                "already on the target device. The reconstructed audio stays on that device."
            ),
            "cpu_memory": (
                "Samples resident RAM during one inference step. The total includes "
                "the Python process and both loaded models."
            ),
            "cuda_memory": (
                "Peak GPU memory allocated to tensors and peak GPU memory reserved "
                "by the PyTorch allocator during one inference step."
            ),
            "macs": (
                "Estimated multiply–accumulate operations in convolutions and matrix "
                "products, including those in linear layers, LSTMs, and attention."
            ),
            "estimated_flops": (
                "PyTorch FlopCounterMode estimates two floating-point operations per MAC "
                "in a separate CPU pass. FFTs, normalization, and elementwise operations "
                "fall outside the estimate."
            ),
        },
        "compute_and_size": costs,
        "measurements": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "val", "train"), default="test")
    parser.add_argument(
        "--mix", help="WAV filename. Defaults to the first mix with matching clips."
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--cpu-threads", type=int, help="Defaults to PyTorch's runtime setting."
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional local model_weights directory."
    )
    parser.add_argument(
        "--output", type=Path, help="Write the JSON report to this path."
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print an indented report with converted units.",
    )
    args = parser.parse_args()
    if (
        args.warmup < 1
        or args.steps < 1
        or (args.cpu_threads is not None and args.cpu_threads < 1)
    ):
        parser.error("--warmup, --steps and --cpu-threads must be positive.")

    report = run_benchmark(args)
    raw_json = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(raw_json, encoding="utf-8")

    if args.pretty:
        print(format_report(report))
    elif args.output is None:
        print(raw_json, end="")
    if args.output is not None:
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
