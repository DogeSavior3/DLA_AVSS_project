import torch

from src.metrics.base_metric import BaseMetric
from src.metrics.si_snr import SI_SNR


class SI_SNRi(BaseMetric):
    """
    SI-SNRi metric for audio reconstruction.
    SI-SNRi (s, \\hat{s}, x) = SI-SNR(s, \\hat{s}) - SI_SNR(s, x)
    """

    def __init__(self, name="SI-SNRi", **metric_kwargs):
        super().__init__(metric=None, name=name)
        self.si_snr = SI_SNR(**metric_kwargs)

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
            SI_SNRi (float): calculated metric averaged on batch.
        """
        return self.si_snr(reconstructed, targets) - self.si_snr(inputs, targets)
