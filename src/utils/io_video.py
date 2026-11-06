import numpy as np
import torch


def load_video(path: str):
    with np.load(path) as data:
        video = data[data.files[0]].copy()

    return torch.from_numpy(video)