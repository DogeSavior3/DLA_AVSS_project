import torch

from src.trainer.trainer import Trainer


class AVSSTrainer(Trainer):
    def transform_batch(self, batch):
        batch = super().transform_batch(batch)
        batch["targets"] = torch.stack([batch["s1"], batch["s2"]], dim=1)
        batch["inputs"] = batch["mix"]
        return batch

    def process_batch(self, batch):
        batch, optimizer_did_step, grad_norm = super().process_batch(batch)
        reconstructed = batch["reconstructed"]
        permutation = batch.pop("pit_permutation", None)
        if permutation is None:
            return batch, optimizer_did_step, grad_norm
        batch["reconstructed"] = reconstructed.gather(
            1, permutation.unsqueeze(-1).expand_as(reconstructed)
        )
        return batch, optimizer_did_step, grad_norm

    def _gather_batch_for_metrics(self, batch):
        gathered = super()._gather_batch_for_metrics(batch)
        for key in ("reconstructed", "targets"):
            individual_sources = []
            for sources in gathered[key]:
                for source in sources.unbind(dim=0):
                    individual_sources.append(source)
            gathered[key] = individual_sources

        individual_inputs = []
        for mixture in gathered["inputs"]:
            individual_inputs.append(mixture)
            individual_inputs.append(mixture)
        gathered["inputs"] = individual_inputs
        return gathered
