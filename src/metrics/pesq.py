from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality

from src.metrics.base_metric import BaseMetric


class PESQ(BaseMetric):
    """
    PESQ metric for audio speech quality.
    """

    def __init__(self, fs, mode, n_processes=1, *, name="PESQ", **metric_kwargs):
        super().__init__(
            metric=PerceptualEvaluationSpeechQuality(
                fs=fs,
                mode=mode,
                n_processes=n_processes,
                **metric_kwargs,
            ),
            name=name,
        )
