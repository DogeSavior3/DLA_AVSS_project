from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_audio import load_audio
from src.utils.io_utils import read_json, write_json
from src.utils.io_video import load_video


class AVSSDataset(BaseDataset):

    def __init__(
        self,
        data_dir=None,
        split="train",
        index=None,
        limit=None,
        shuffle_index=False,
        instance_transforms=None,
        index_dir=None,
        validate_index=True,
        use_video_features=False,
        embeddings_dir=None,
        video_extractor_device="cpu",
        include_filename=False,
    ):
        self.data_dir = data_dir
        self.split = split
        self.include_filename = include_filename
        self.validate_index = validate_index
        if index is None:
            if index_dir is None:
                index_path = self.get_audio_dir() / "index.json"
            else:
                index_name = "index.json" if split is None else f"{split}_index.json"
                index_path = Path(index_dir) / index_name
            if index_path.exists():
                index = read_json(str(index_path))
            else:
                index = self._create_index()
                index_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(index, str(index_path))
        super().__init__(
            index=index,
            limit=limit,
            shuffle_index=shuffle_index,
            instance_transforms=instance_transforms,
        )

        self.use_video_features = use_video_features
        if self.use_video_features:
            self.embeddings_dir = (
                Path(embeddings_dir)
                if embeddings_dir is not None
                else Path(data_dir) / "embeddings"
            )
            self._prepare_embeddings(video_extractor_device)

    def get_audio_dir(self):
        audio_dir = Path(self.data_dir) / "audio"
        return audio_dir if self.split is None else audio_dir / self.split

    def _prepare_embeddings(self, device):
        missing_embeddings = {}
        missing_mouths = {}
        for record in self._index:
            speakers = None
            for source, speaker_idx in (("s1", 0), ("s2", 1)):
                mouth = record.get(f"video_{source}_path")
                if mouth is None:
                    if speakers is None:
                        speaker1, speaker2 = Path(record["mix_path"]).stem.split("_")
                        speakers = (speaker1, speaker2)
                    speaker = speakers[speaker_idx]
                    mouth = Path(self.data_dir) / "mouths" / f"{speaker}.npz"

                mouth_path = Path(mouth)
                embedding_path = self.embeddings_dir / mouth_path.name
                record[f"embedding_{source}_path"] = str(embedding_path)
                if embedding_path.is_file():
                    continue

                if not mouth_path.is_file():
                    video_path = Path(self.data_dir) / "videos" / f"{mouth_path.stem}.mp4"
                    if not video_path.is_file():
                        raise FileNotFoundError(
                            f"{record['mix_path']}: expected {mouth_path} or {video_path}"
                        )
                    missing_mouths.setdefault(mouth_path.parent, set()).add(video_path)

                missing_embeddings[embedding_path] = mouth_path

        if missing_mouths:
            from src.utils.demo_video import prepare_mouths

            for output_dir, videos in missing_mouths.items():
                prepare_mouths(sorted(videos), output_dir)

        if not missing_embeddings:
            return

        from src.video_encoder.video_encoder import VideoFeatureExtractor

        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        extractor = VideoFeatureExtractor(device=device)

        for embedding_path, mouth_path in tqdm(
            missing_embeddings.items(), desc="Extracting visual features"
        ):
            features = extractor(load_video(mouth_path))
            np.savez(
                embedding_path,
                data=features.numpy(),
            )

    def _create_index(self):
        data_dir = Path(self.data_dir)
        audio_dir = self.get_audio_dir()
        mix_dir = audio_dir / "mix"
        if not mix_dir.is_dir():
            raise ValueError("no mix dir")

        index = []
        for mix_path in tqdm(sorted(mix_dir.iterdir())):
            if not mix_path.is_file():
                continue
            record = {"mix_path": str(mix_path)}

            if self.split in ("train", "val") or self.split is None:
                for source in ("s1", "s2"):
                    reference = audio_dir / source / mix_path.name
                    if self.split is not None or reference.is_file():
                        record[f"{source}_path"] = str(reference)

            speaker1, speaker2 = mix_path.stem.split("_")
            for source, speaker in (("s1", speaker1), ("s2", speaker2)):
                video_path = data_dir / "mouths" / f"{speaker}.npz"
                if video_path.is_file():
                    record[f"video_{source}_path"] = str(video_path)

            index.append(record)

        return index

    def _assert_index_is_valid(self, index):
        if not self.validate_index:
            return

        required_keys = ["mix_path"]

        if self.split in ("train", "val"):
            required_keys += ["s1_path", "s2_path"]

        for i, record in enumerate(
            tqdm(index, desc=f"Validating AVSS {self.split} index", unit="record")
        ):
            for key in required_keys:
                assert key in record, f"{i}: missing {key}"

            for key in (
                "mix_path",
                "s1_path",
                "s2_path",
            ):
                path = record.get(key)
                assert (
                    path is None or Path(path).is_file()
                ), f"{i}: {key} not found: {path}"

    def __getitem__(self, ind):
        record = self._index[ind]

        audio, _ = load_audio(record["mix_path"])
        audio_transform = self.instance_transforms.get("audio")
        if audio_transform is not None:
            audio = audio_transform(audio)

        sample = {"mix": audio}
        if self.include_filename:
            sample["filename"] = Path(record["mix_path"]).stem

        for key in ("s1", "s2"):
            path = record.get(f"{key}_path")
            if path is not None:
                sample[key], _ = load_audio(path)

        if self.use_video_features:
            sample["video_features"] = torch.stack(
                [
                    load_video(record[f"embedding_{source}_path"])
                    for source in ("s1", "s2")
                ]
            )

        return self.preprocess_data(sample)

    def preprocess_data(self, instance_data):
        for name, transform in self.instance_transforms.items():
            if name == "audio":
                continue
            instance_data[name] = transform(instance_data[name])
        return instance_data
