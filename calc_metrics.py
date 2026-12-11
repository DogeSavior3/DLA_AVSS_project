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
        references = [data_dir / source / path.name for source in ("s1", "s2")]
        if not all(reference.is_file() for reference in references):
            speakers = path.stem.split("_", 1)
            by_speaker = [
                reference.with_name(speaker + path.suffix)
                for reference, speaker in zip(references, speakers)
            ]
            if len(by_speaker) == 2 and all(reference.is_file() for reference in by_speaker):
                references = by_speaker
        for reference in references:
            if not reference.is_file():
                raise FileNotFoundError(f"Missing reference for {path.name}: {reference}")
        targets = [load_audio(reference)[0] for reference in references]
        output_paths = [
            separated_dir / source / f"{path.stem}.wav" for source in ("s1", "s2")
        ]

        outputs = [load_audio(output_path)[0] for output_path in output_paths]
        if any(audio.shape != mix.shape for audio in targets + outputs):
            raise ValueError(f"Audio lengths differ for {path.name}")

        score = metrics["SI-SNRi"]
        direct = score(outputs, targets, inputs=[mix, mix])
        swapped = score(outputs[::-1], targets, inputs=[mix, mix])
        order = (1, 0) if swapped > direct else (0, 1)

        for ref, target, idx in zip(("s1", "s2"), targets, order):
            row = {"mixture": path.name, "output": output_paths[idx].relative_to(separated_dir).as_posix(), "reference": ref}
            for name, metric in metrics.items():
                row[name] = metric([outputs[idx]], [target], inputs=[mix])
            rows.append(row)

    pd.DataFrame(rows).to_csv(Path(__file__).resolve().with_name("metrics.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--separated_dir", type=Path, required=True)
    args = parser.parse_args()
    calc_metrics(args.data_dir, args.separated_dir)
