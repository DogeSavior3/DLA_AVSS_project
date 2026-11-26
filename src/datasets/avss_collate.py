import torch


def avss_collate_fn(dataset_items: list[dict]):
    return {
        key: (
            [item[key] for item in dataset_items]
            if key == "filename"
            else torch.vstack([item[key].unsqueeze(0) for item in dataset_items])
        )
        for key in dataset_items[0]
    }
