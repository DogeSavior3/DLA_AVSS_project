import torch


def avss_collate_fn(dataset_items: list[dict]):
    return {
        key: torch.vstack([item[key].unsqueeze(0) for item in dataset_items])
        for key in dataset_items[0]
    }
