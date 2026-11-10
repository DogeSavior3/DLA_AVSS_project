from pathlib import Path

from tqdm.auto import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_audio import load_audio
from src.utils.io_utils import read_json, write_json
from src.utils.io_video import load_video


class AVSSDataset(BaseDataset):

    def __init__(self, data_dir=None, split="train", index=None, limit=None, shuffle_index=False, instance_transforms=None, index_dir=None, validate_index=True):
        self.data_dir = data_dir
        self.split = split
        self.validate_index = validate_index
        if index is None:
            if index_dir is None:
                index_path = Path(data_dir) / "audio" / split / "index.json"
            else:
                index_path = Path(index_dir) / f"{split}_index.json"
            if index_path.exists():
                index = read_json(str(index_path))
            else:
                index = self._create_index()
                index_path.parent.mkdir(parents=True, exist_ok=True)
                write_json(index, str(index_path))
        super().__init__(index=index, limit=limit, shuffle_index=shuffle_index, instance_transforms=instance_transforms)

    def _create_index(self):
        data_dir = Path(self.data_dir)
        audio_dir = data_dir / "audio" / self.split
        mix_dir = audio_dir / "mix"
        assert mix_dir.is_dir(), f"no mix dir"

        index = []
        for mix_path in tqdm(sorted(mix_dir.iterdir())):
            if not mix_path.is_file():
                continue
            record = {"mix_path": str(mix_path)}

            if self.split in ("train", "val"):
                for source in ("s1", "s2"):
                    record[f"{source}_path"] = str(audio_dir / source / mix_path.name)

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

        for i, record in enumerate(tqdm(index, desc=f"Validating AVSS {self.split} index", unit="record")):
            for key in required_keys:
                assert key in record, f"{i}: missing {key}"

            for key in ("mix_path", "s1_path", "s2_path", "video_s1_path", "video_s2_path"):
                path = record.get(key)
                assert path is None or Path(path).is_file(), f"{i}: {key} not found: {path}"

    def __getitem__(self, ind):
        record = self._index[ind]

        audio, _ = load_audio(record["mix_path"])
        audio_transform = self.instance_transforms.get("audio")
        if audio_transform is not None:
            audio = audio_transform(audio)

        spectrogram = self.get_spectrogram(audio)
        sample = {"spectrogram": spectrogram}

        for key in ("s1", "s2"):
            path = record.get(f"{key}_path")
            if path is not None:
                source, _ = load_audio(path)
                sample[key] = self.get_spectrogram(source)

        for key in ("video_s1", "video_s2"):
            path = record.get(f"{key}_path")
            if path is not None:
                sample[key] = load_video(path)

        return self.preprocess_data(sample)

    def get_spectrogram(self, audio):
        return self.instance_transforms["get_spectrogram"](audio)

    def preprocess_data(self, instance_data):
        for name, transform in self.instance_transforms.items():
            if name in ("get_spectrogram", "audio"):
                continue
            instance_data[name] = transform(instance_data[name])
        return instance_data
