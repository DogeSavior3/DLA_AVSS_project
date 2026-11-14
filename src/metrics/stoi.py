from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

from src.metrics.base_metric import BaseMetric


class STOI(BaseMetric):
    """
    STOI metric for evaluating speech signals.
    """

    def __init__(self, fs, extended=False, *, name="STOI", **metric_kwargs):
        super().__init__(
            metric=ShortTimeObjectiveIntelligibility(fs, extended, **metric_kwargs),
            name=name,
        )
