from torchmetrics.audio import SignalDistortionRatio

from src.metrics.base_metric import BaseMetric


class SDR(BaseMetric):
    """
    SDR metric for audio reconstruction.
    """

    def __init__(
        self,
        use_cg_iter=None,
        filter_length=512,
        zero_mean=False,
        load_diag=None,
        *,
        name="SDR",
        **metric_kwargs,
    ):
        super().__init__(
            metric=SignalDistortionRatio(
                use_cg_iter=use_cg_iter,
                filter_length=filter_length,
                zero_mean=zero_mean,
                load_diag=load_diag,
                **metric_kwargs,
            ),
            name=name,
        )
