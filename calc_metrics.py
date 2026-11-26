import argparse
from pathlib import Path

import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.utils.io_audio import load_audio


@torch.inference_mode()
def calc_metrics(data_dir, separated_dir):
    config = Path(__file__).parent / "src/configs/metrics/audio.yaml"
    metrics = {metric.name: metric for metric in instantiate(OmegaConf.load(config).inference)}
    mix_paths = sorted(
        path for path in (data_dir / "mix").iterdir()
        if path.suffix.lower() in {".wav", ".flac", ".mp3"}
    )
    if not mix_paths:
        raise ValueError(f"No mixtures found in {data_dir / 'mix'}")

    rows = []
    for path in mix_paths:
        mix, _ = load_audio(path)
        targets = [load_audio(data_dir / source / path.name)[0] for source in ("s1", "s2")]
        outputs = [load_audio(separated_dir / f"{path.stem}_source_{i}.wav")[0] for i in (1, 2)]
        if any(audio.shape != mix.shape for audio in targets + outputs):
            raise ValueError(f"Audio lengths differ for {path.name}")
        score = metrics["SI-SNR"]
        if score(outputs[::-1], targets) > score(outputs, targets):
            outputs.reverse()
        rows.append({
            name: metric(outputs, targets, inputs=[mix, mix])
            for name, metric in metrics.items()
        })

    table = pd.DataFrame(rows, index=[path.name for path in mix_paths])
    table.loc["mean"] = table.mean(skipna=False)
    table.to_csv(Path(__file__).resolve().with_name("metrics.csv"), index_label="mixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--separated_dir", type=Path, required=True)
    args = parser.parse_args()
    calc_metrics(args.data_dir, args.separated_dir)
