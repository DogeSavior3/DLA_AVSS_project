from src.datasets.avss_dataset import AVSSDataset


class CustomDirDataset(AVSSDataset):
    def __init__(self, data_dir, *, split=None, **kwargs):
        if split is not None:
            raise ValueError("CustomDirDataset expects audio/mix at the dataset root.")
        super().__init__(data_dir=data_dir, split=None, **kwargs)
