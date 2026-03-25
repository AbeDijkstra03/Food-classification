import time
import torch
import lightning.pytorch as L
from lightning.pytorch.callbacks import Callback


class LogWeightsAndGradientsCallback(Callback):
    """
    Logs histograms of model weights, biases, and gradients as Matplotlib
    figures to MLFlow.  Only runs every `log_every_n_epochs` epochs to avoid
    slowing down training (each call generates one figure per parameter).
    """

    def __init__(self, log_every_n_epochs=5):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if (
            trainer.sanity_checking
            or trainer.current_epoch % self.log_every_n_epochs != 0
        ):
            return
        if not hasattr(trainer, "logger") or not hasattr(trainer.logger, "experiment"):
            return

        import matplotlib.pyplot as plt  # lazy-import to avoid backend init in workers

        mlflow_client = trainer.logger.experiment
        run_id = trainer.logger.run_id

        # Single GPU sync before the loop so all param data is available on CPU
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for name, param in pl_module.named_parameters():
            if not param.requires_grad:
                continue

            # -- Weight / Bias histogram --
            data = param.detach().cpu().flatten().numpy()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(data, bins=50, alpha=0.7, color="blue")
            attr_type = "Bias" if "bias" in name else "Weight"
            ax.set_title(f"{attr_type}: {name}  (epoch {trainer.current_epoch})")
            fig.tight_layout()
            mlflow_client.log_figure(
                run_id,
                fig,
                f"histograms/epoch_{trainer.current_epoch}/{name}_{attr_type.lower()}.png",
            )
            plt.close(fig)

            # -- Gradient histogram (if available) --
            if param.grad is not None:
                grad_data = param.grad.detach().cpu().flatten().numpy()
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(grad_data, bins=50, alpha=0.7, color="red")
                ax.set_title(f"Gradient: {name}  (epoch {trainer.current_epoch})")
                fig.tight_layout()
                mlflow_client.log_figure(
                    run_id,
                    fig,
                    f"histograms/epoch_{trainer.current_epoch}/{name}_gradient.png",
                )
                plt.close(fig)


class LogActivationsCallback(Callback):
    """
    Tracks dead-neuron sparsity by hooking into activation layers.
    Only records data every `log_every_n_epochs` epochs, and the hooks do
    almost nothing on off-epochs (just a boolean check).

    GPU-friendly: accumulates zero-counts and element-counts as tensors on
    device, only calling .item() at epoch end to avoid per-forward CUDA syncs.
    """

    def __init__(self, log_every_n_epochs=5):
        super().__init__()
        self.log_every_n_epochs = log_every_n_epochs
        self.hooks = []
        self._zero_counts: dict[str, torch.Tensor] = {}
        self._elem_counts: dict[str, torch.Tensor] = {}
        self.is_active = False

    def _hook_fn(self, name):
        def hook(module, input_val, output_val):
            if not self.is_active:
                return
            # Accumulate on GPU — no .item() call so no CUDA sync stall
            # Detach to ensure no graph is kept alive
            zeros = (output_val == 0.0).sum().detach()
            elems = torch.tensor(output_val.numel(), device=output_val.device).detach()
            if name in self._zero_counts:
                self._zero_counts[name] += zeros
                self._elem_counts[name] += elems
            else:
                self._zero_counts[name] = zeros.clone()
                self._elem_counts[name] = elems.clone()

        return hook

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        # Clear existing hooks to prevent accumulation during retries
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        for name, module in pl_module.named_modules():
            if (
                isinstance(module, (torch.nn.ReLU, torch.nn.GELU))
                or "act" in name.lower()
            ):
                self.hooks.append(module.register_forward_hook(self._hook_fn(name)))

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule):
        self.is_active = trainer.current_epoch % self.log_every_n_epochs == 0
        self._zero_counts.clear()
        self._elem_counts.clear()

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if (
            not self.is_active
            or not hasattr(trainer, "logger")
            or not hasattr(trainer.logger, "experiment")
        ):
            return
        mlflow_client = trainer.logger.experiment
        run_id = trainer.logger.run_id

        # Single sync point for all accumulated stats
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        for name in self._zero_counts:
            total_zeros = self._zero_counts[name].item()
            total_elems = self._elem_counts[name].item()
            sparsity = (total_zeros / total_elems * 100.0) if total_elems > 0 else 0.0
            mlflow_client.log_metric(
                run_id,
                f"activations_sparsity/{name}",
                sparsity,
                step=trainer.global_step,
            )

    def teardown(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str):
        for hook in self.hooks:
            hook.remove()


class InferenceLatencyCallback(Callback):
    """
    Measures average validation-batch inference latency (ms) per epoch.
    Uses a single synchronize at the start and end of the EPOCH (not per batch)
    to minimise GPU pipeline stalls.
    """

    def __init__(self):
        super().__init__()
        self._epoch_start = None
        self._batch_count = 0

    def on_validation_epoch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ):
        if trainer.sanity_checking:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._epoch_start = time.perf_counter()
        self._batch_count = 0

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):
        if trainer.sanity_checking:
            return
        self._batch_count += 1

    def on_validation_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule):
        if (
            trainer.sanity_checking
            or self._epoch_start is None
            or self._batch_count == 0
        ):
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - self._epoch_start) * 1000.0
        avg_ms = elapsed_ms / self._batch_count

        if hasattr(trainer.logger, "experiment") and hasattr(trainer.logger, "run_id"):
            trainer.logger.experiment.log_metric(
                trainer.logger.run_id,
                "val/inference_latency_ms_per_batch",
                avg_ms,
                step=trainer.global_step,
            )
        self._epoch_start = None
        self._batch_count = 0
