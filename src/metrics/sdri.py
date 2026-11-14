import torch

from src.metrics.base_metric import BaseMetric
from src.metrics.sdr import SDR


class SDRi(BaseMetric):
    """
    SDRi metric for audio reconstruction.
    SDRi(s, \\hat{s}, x) = SDR(s, \\hat{s}) - SDR(s, x)
    """

    def __init__(
        self,
        use_cg_iter=None,
        filter_length=512,
        zero_mean=False,
        load_diag=None,
        *,
        name="SDRi",
        **metric_kwargs,
    ):
        super().__init__(metric=None, name=name)
        self.sdr = SDR(
            use_cg_iter=use_cg_iter,
            filter_length=filter_length,
            zero_mean=zero_mean,
            load_diag=load_diag,
            **metric_kwargs,
        )

    def _compute(
        self,
        reconstructed: list[torch.Tensor],
        targets: list[torch.Tensor],
        *,
        inputs: list[torch.Tensor],
        **kwargs,
    ):
        """
        Args:
            reconstructed (list[Tensor]): gathered model reconstructed audios.
            targets (list[Tensor]): gathered ground-truth audios.
            inputs (list[Tensor]): input audio mixtures.
        Returns:
            SDRi (float): calculated metric averaged on batch.
        """
        return self.sdr(reconstructed, targets) - self.sdr(inputs, targets)
