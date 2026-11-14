from typing import Callable

import torch


class BaseMetric:
    """
    Base class for all metrics
    """

    def __init__(
        self,
        metric: Callable[[torch.Tensor, torch.Tensor], float | torch.Tensor] | None,
        name=None,
        *args,
        **kwargs,
    ):
        """
        Args:
            name (str | None): metric name to use in logger and writer.
        """
        self.metric = metric
        self.name = name if name is not None else type(self).__name__

    def __call__(self, reconstructed, targets, **kwargs):
        """Validate paired batches before calculating the metric."""
        if len(reconstructed) != len(targets):
            raise ValueError(
                f"{self.name}: inconsistent batch size: "
                f"{len(reconstructed)=}, {len(targets)=}"
            )
        if len(reconstructed) == 0:
            raise ValueError(f"{self.name}: empty batch")
        return self._compute(reconstructed, targets, **kwargs)

    def _compute(self, reconstructed, targets, **kwargs):
        """
        Define metric calculation logic for a validated batch.
        Can use external functions (like TorchMetrics) or custom ones.
        """
        if self.metric is None:
            raise ValueError(
                "Wrong usage! You should provide callable metric, not None."
            )

        batch_size = len(reconstructed)
        metric_val = 0.0
        for reconstr, targ in zip(reconstructed, targets):
            value = self.metric(reconstr, targ)
            metric_val += value.item() if torch.is_tensor(value) else float(value)
        # averaging metric
        metric_val /= batch_size
        return metric_val
