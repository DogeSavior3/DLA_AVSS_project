from torchmetrics.audio import ScaleInvariantSignalNoiseRatio

from src.metrics.base_metric import BaseMetric


class SI_SNR(BaseMetric):
    """
    SI-SNR metric for audio reconstruction.
    """

    def __init__(self, name="SI-SNR", **metric_kwargs):
        super().__init__(
            metric=ScaleInvariantSignalNoiseRatio(**metric_kwargs),
            name=name,
        )
