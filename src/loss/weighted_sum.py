import math

from torch import nn


class WeightedSumLoss(nn.Module):
    """Sum a primary loss and optional auxiliary losses with matching source order."""

    def __init__(self, primary, auxiliary, weights):
        super().__init__()
        names = {"primary", *auxiliary}
        if set(weights) != names or "primary" in auxiliary or "loss" in auxiliary:
            raise ValueError(
                "Provide one weight for primary and each named auxiliary loss"
            )
        self.primary = primary
        self.auxiliary = nn.ModuleDict(auxiliary)
        self.weights = dict(weights)

    def forward(self, **batch):
        result = self.primary(**batch)
        primary_loss = result["loss"]
        total = self.weights["primary"] * primary_loss if self.weights["primary"] else 0
        result["primary_loss"] = primary_loss
        permutation = result.get("pit_permutation")
        if permutation is not None and any(
            self.weights[name] for name in self.auxiliary
        ):
            reconstructed = batch["reconstructed"]
            batch["reconstructed"] = reconstructed.gather(
                1, permutation.unsqueeze(-1).expand_as(reconstructed)
            )

        for name, loss_fn in self.auxiliary.items():
            weight = self.weights[name]
            if weight:
                component = loss_fn(**batch)["loss"]
                total = total + weight * component
            else:
                component = primary_loss.new_zeros(())
            result[f"{name}_loss"] = component
        result["loss"] = total
        return result
