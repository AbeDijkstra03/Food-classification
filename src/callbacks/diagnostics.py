import lightning.pytorch as L
import torch
import torch.nn as nn
from typing import Dict, Any


class MLFlowDiagnosticsCallback(L.Callback):
    """
    A lightweight internal callback that automatically calculates and logs
    gradient norms, weight/bias statistics, and tracks dead neurons handling
    for exploding/vanishing gradients.
    """

    def __init__(self, log_every_n_steps: int = 50, log_histograms_epochs: int = 5):
        super().__init__()
        self.log_every_n_steps = log_every_n_steps
        self.log_histograms_epochs = log_histograms_epochs
        self._activation_stats: Dict[str, Dict[str, Any]] = {}
        self._hooks = []

    def setup(
        self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str
    ) -> None:
        if stage != "fit":
            return

        # Clean up existing hooks if setup is called multiple times (e.g. during retries)
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activation_stats.clear()

        # Register forward hooks on all activation layers to track dead neurons
        def _make_hook(name: str):
            def hook(module: nn.Module, inputs: Any, outputs: torch.Tensor):
                # Count the fraction of exactly zero activations (e.g. ReLU dead neurons)
                if isinstance(outputs, torch.Tensor) and outputs.numel() > 0:
                    # Detach to prevent memory leaks and improve torch.compile compatibility
                    self._activation_stats[name] = {
                        "dead_fraction": (outputs <= 0).float().mean().detach()
                    }

            return hook

        for name, module in pl_module.named_modules():
            # Track common activation functions
            if isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.GELU, nn.SiLU)):
                h = module.register_forward_hook(_make_hook(name))
                self._hooks.append(h)

    def teardown(
        self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str
    ) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # Avoid excessive logging: sample periodically
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        # Prevent logging when sanity checking or without MLFlow
        if trainer.sanity_checking or not getattr(trainer.logger, "experiment", None):
            return

        metrics_to_log = {}

        # 1. Log gradient norms & weight statistics
        for name, param in pl_module.named_parameters():
            # Only track the main trainable layers to avoid logging hundreds of batchnorm params
            if not param.requires_grad or "weight" not in name:
                continue

            if param.grad is not None:
                grad_norm = torch.norm(param.grad, p=2).item()
                metrics_to_log[f"gradients/{name}_norm"] = grad_norm

            weight_norm = torch.norm(param, p=2).item()
            metrics_to_log[f"weights/{name}_norm"] = weight_norm
            metrics_to_log[f"weights/{name}_mean"] = param.mean().item()

        # Flush dictionary to MLflow: log step metrics for gradients, epoch for weights
        pl_module.log_dict(metrics_to_log, on_step=True, on_epoch=False)

    def on_train_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        # Log activation stats on epoch end to reduce noise
        if self._activation_stats:
            act_metrics = {
                f"activations/{n}_dead": s["dead_fraction"].item()
                if isinstance(s["dead_fraction"], torch.Tensor)
                else s["dead_fraction"]
                for n, s in self._activation_stats.items()
            }
            pl_module.log_dict(act_metrics, on_step=False, on_epoch=True)

        # Optionally render full histograms to MLFlow artifacts periodically
        if (
            trainer.sanity_checking
            or pl_module.current_epoch % self.log_histograms_epochs != 0
            or not hasattr(trainer.logger, "run_id")
            or not trainer.logger.run_id
        ):
            return

        import matplotlib.pyplot as plt

        for name, param in pl_module.named_parameters():
            if not param.requires_grad or "weight" not in name:
                continue

            # Plot Weight Histogram
            fig, ax = plt.subplots()
            ax.hist(param.data.cpu().numpy().flatten(), bins=50, alpha=0.7)
            ax.set_title(
                f"Weight Distribution: {name} (Epoch {pl_module.current_epoch})"
            )
            trainer.logger.experiment.log_figure(
                trainer.logger.run_id,
                fig,
                f"histograms/weights/epoch_{pl_module.current_epoch}/{name}.png",
            )
            plt.close(fig)

            # Plot Gradient Histogram
            if param.grad is not None:
                fig, ax = plt.subplots()
                ax.hist(
                    param.grad.cpu().numpy().flatten(),
                    bins=50,
                    alpha=0.7,
                    color="orange",
                )
                ax.set_title(
                    f"Gradient Distribution: {name} (Epoch {pl_module.current_epoch})"
                )
                trainer.logger.experiment.log_figure(
                    trainer.logger.run_id,
                    fig,
                    f"histograms/gradients/epoch_{pl_module.current_epoch}/{name}.png",
                )
                plt.close(fig)
