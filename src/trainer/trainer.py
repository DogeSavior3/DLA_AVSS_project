import torch

from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer
from src.logger.utils import plot_logmelspec


class Trainer(BaseTrainer):
    """
    Trainer class. Defines the logic of batch logging and processing.
    """

    def process_batch(self, batch):
        """
        Run batch through the model, compute loss,
        and do training step (during training stage).

        The function expects that criterion aggregates all losses
        (if there are many) into a single one defined in the 'loss' key.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
        Returns:
            batch (dict): dict-based batch containing the data from
                the dataloader (possibly transformed via batch transform),
                model outputs, and losses.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        if self.is_train:
            with self.accelerator.accumulate(self.model):
                outputs = self.model(**batch)
                batch.update(outputs)

                all_losses = self.criterion(**batch)
                batch.update(all_losses)

                # sum of all losses is always called loss
                grad_norm = None
                self.accelerator.backward(batch["loss"])
                if self.accelerator.sync_gradients:
                    grad_norm = self._get_grad_norm()
                    self._clip_grad_norm()
                    self.optimizer.step()
                    optimizer_step_was_skipped = (
                        self.accelerator.optimizer_step_was_skipped
                    )
                    if self.lr_scheduler is not None and not optimizer_step_was_skipped:
                        self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                # control actual updates
                optimizer_did_step = self.accelerator.sync_gradients
        else:
            outputs = self.model(**batch)
            batch.update(outputs)

            all_losses = self.criterion(**batch)
            batch.update(all_losses)

            optimizer_did_step = None
            grad_norm = None

        return batch, optimizer_did_step, grad_norm

    def _log_batch(self, batch_idx, batch, mode="train"):
        """
        Log data from batch. Calls self.writer.add_* to log data
        to the experiment tracker.

        Args:
            batch_idx (int): index of the current batch.
            batch (dict): dict-based batch after going through
                the 'process_batch' function.
            mode (str): train or inference. Defines which logging
                rules to apply.
        """
        # method to log data from you batch
        # such as audio, text or images, for example

        # logging scheme might be different for different partitions
        self.log_logmelspec(
            spectrum=batch["input_spectrum"],
            artifact_name="input_audio_spectrogram",
            plot_name="Input Audio Spectrogram",
            **batch,
        )
        self.log_audio(audio=batch["input_audio"], name="input_audio", **batch)
        # two sources!!!
        # batch["reconstructed"]: (B, SOURCES, ...)
        for source in range(batch["reconstructed"].shape[1]):
            self.log_logmelspec(
                spectrum=batch["separated_spectrum"][:, source],
                artifact_name=f"separated_audio_spectrogram_{source + 1}",
                plot_name=f"Separated Audio Spectrogram {source + 1}",
            )
            self.log_audio(
                audio=batch["reconstructed"][:, source],
                name=f"reconstructed_{source + 1}",
            )

    def log_logmelspec(self, spectrum, artifact_name: str, plot_name: str, **batch):
        # TODO: add logmel params to batch dict or smth
        image = plot_logmelspec(
            spec=spectrum[0].detach().abs().cpu(), name=plot_name, **batch
        )
        self.writer.add_image(artifact_name, image)

    def log_audio(
        self, audio, audio_length=None, sample_rate=16000, name="audio", **batch
    ):
        # первый из батча обрезаем до длины
        wav = audio[0].detach().cpu()  # [1, T]
        if audio_length is not None:
            wav = wav[
                :,
                : int(
                    audio_length[0].detach()
                    if hasattr(audio_length[0], "item")
                    else audio_length[0]
                ),
            ]
        # 1 канал
        self.writer.add_audio(name, wav.squeeze(0), sample_rate=sample_rate)
