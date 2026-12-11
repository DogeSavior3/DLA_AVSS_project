import soundfile as sf
import torch
from tqdm.auto import tqdm

from src.loss import PITSI_SNRiLoss
from src.metrics.tracker import MetricTracker
from src.trainer.base_trainer import BaseTrainer


class Inferencer(BaseTrainer):
    """
    Inferencer (Like Trainer but for Inference) class

    The class is used to process data without
    the need of optimizers, writers, etc.
    Required to evaluate the model on the dataset, save predictions, etc.
    """

    def __init__(
        self,
        model,
        config,
        accelerator,
        device,
        dataloaders,
        save_path,
        metrics=None,
        batch_transforms=None,
    ):
        """
        Initialize the Inferencer.

        Args:
            model (nn.Module): PyTorch model.
            config (DictConfig): run config containing inferencer config.
            accelerator (Accelerator): accelerator for handing processes and GPUs.
            device (str | torch.device): device for tensors/model. Must be the same as
                accelerator.device.
            dataloaders (dict[DataLoader]): dataloaders for different
                sets of data. Evaluation will be done on all provided sets.
            save_path (str): path to save model predictions and other
                information.
            metrics (dict): dict with the definition of metrics for
                inference (metrics[inference]). Each metric is an instance
                of src.metrics.BaseMetric.
            batch_transforms (dict[nn.Module] | None): transforms that
                should be applied on the whole batch. Depend on the
                tensor name.
        """
        self.config = config
        self.cfg_trainer = self.config.inferencer

        self.accelerator = accelerator
        self.device = device

        self.model = model
        self.batch_transforms = batch_transforms

        # define dataloaders
        self.evaluation_dataloaders = dataloaders

        # path definition
        self.save_path = save_path

        # define metrics
        self.metrics = metrics or {"inference": None}
        self.pit = (
            PITSI_SNRiLoss().to(device)
            if self.metrics["inference"] is not None
            else None
        )
        if self.accelerator.is_main_process:
            if self.metrics["inference"] is not None:
                self.evaluation_metrics = MetricTracker(
                    *[m.name for m in self.metrics["inference"]],
                    writer=None,
                )
            else:
                self.evaluation_metrics = None
        else:
            self.evaluation_metrics = None

    def run_inference(self):
        """
        Run inference on each partition.

        Returns:
            part_logs (dict): part_logs[part_name] contains logs
                for the part_name partition.
        """
        part_logs = {}
        for part, dataloader in self.evaluation_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    def process_batch(self, batch, output_dir):
        """
        Run batch through the model and
        save predictions to disk.

        Save directory is defined by save_path in the inference
        config and dataset split.

        Args:
            batch (dict): dict-based batch containing the data from
                the dataloader.
            output_dir (Path | None): directory for output WAV files.
        Returns:
            batch (dict): waveforms and references for metrics, if enabled.
        """
        batch = self.move_batch_to_device(batch)
        batch = self.transform_batch(batch)  # transform batch on device -- faster

        mix = batch["mix"]
        waveforms = self.model(
            mix=mix, video_features=batch.get("video_features")
        )["reconstructed"]

        # Some saving logic. This is an example
        # Use if you need to save predictions on disk
        if output_dir is not None:
            for filename, sources in zip(batch["filename"], waveforms, strict=True):
                for source, waveform in enumerate(sources.float().cpu(), start=1):
                    path = output_dir / f"s{source}" / f"{filename}.wav"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    # prevent overwriting
                    try:
                        output = path.open("xb")
                    except FileExistsError:
                        continue
                    with output:
                        sf.write(
                            output, waveform.numpy(), 16000, format="WAV", subtype="FLOAT"
                        )

        if self.pit is None:
            return {}

        has_references = torch.tensor(
            int("s1" in batch and "s2" in batch), device=self.device
        )
        reference_count = self.accelerator.reduce(has_references, reduction="sum")
        if reference_count.item() != self.accelerator.num_processes:
            raise ValueError("Audio metrics require both s1 and s2 reference tracks.")

        targets = torch.stack([batch["s1"], batch["s2"]], dim=1).to(mix.device)
        permutation = self.pit(waveforms, targets, mix)["pit_permutation"]
        return {
            "inputs": mix,
            "targets": targets,
            "reconstructed": waveforms.gather(
                1, permutation.unsqueeze(-1).expand_as(waveforms)
            ),
        }

    def _inference_part(self, part, dataloader):
        """
        Run inference on a given partition and save predictions

        Args:
            part (str): name of the partition.
            dataloader (DataLoader): dataloader for the given partition.
        Returns:
            logs (dict): metrics, calculated on the partition.
        """

        self.is_train = False
        self.model.eval()

        if self.accelerator.is_main_process:
            if self.evaluation_metrics is not None:
                self.evaluation_metrics.reset()

        output_dir = self.save_path
        split = self.config.datasets[part].get("split", part)
        if output_dir is not None and split is not None:
            output_dir = output_dir / part
        if output_dir is not None and self.accelerator.is_main_process:
            output_dir.mkdir(exist_ok=True, parents=True)

        self.accelerator.wait_for_everyone()

        with torch.no_grad():
            loader_iterator = dataloader

            if self.accelerator.is_main_process:
                loader_iterator = tqdm(
                    loader_iterator, desc=part, total=len(dataloader)
                )
            for batch in loader_iterator:
                batch = self.process_batch(batch, output_dir)
                # gathering must be called on all processes to avoid deadlock
                # self.evaluation_metrics is none for other processes
                if self.metrics["inference"] is not None:
                    gathered_batch = self._gather_batch_for_metrics(batch)
                    if self.accelerator.is_main_process:
                        for key in ("reconstructed", "targets"):
                            gathered_batch[key] = [
                                source for pair in gathered_batch[key] for source in pair
                            ]
                        gathered_batch["inputs"] = [
                            mix for mix in gathered_batch["inputs"] for _ in range(2)
                        ]
                        self._update_metrics(
                            gathered_batch,
                            self.evaluation_metrics,
                            gather_loss=False,
                        )

        logs = {}
        if self.accelerator.is_main_process:
            if self.evaluation_metrics is not None:
                logs = self.evaluation_metrics.result()

        return logs
