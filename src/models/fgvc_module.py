import lightning.pytorch as L
import torch
import torch.nn.functional as F
import numpy as np
import os
from typing import Any, Optional
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassAccuracy


class FGVCModule(L.LightningModule):
    def __init__(
        self,
        net: Any,  # Can be Module or DictConfig/dict
        optimizer: Any,
        scheduler: Any = None,
        num_classes: int = 80,
        label_smoothing: float = 0.0,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        class_weights: Optional[torch.Tensor] = None,
        lr: Optional[float] = None,
        focal_gamma: float = 0.0,
    ):
        super().__init__()
        # This line ensures all init params are saved to the checkpoint
        self.save_hyperparameters(logger=False, ignore=["net"])

        if isinstance(net, (dict, DictConfig)):
            self.net = instantiate(net)
        else:
            self.net = net
        self.lr = lr
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

        # Training metrics
        self.train_metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(num_classes=num_classes, average="macro"),
            },
            prefix="train/",
        )

        # Validation/test metrics: including Top-5 Accuracy
        val_metrics = MetricCollection(
            {
                "acc": MulticlassAccuracy(num_classes=num_classes, average="macro"),
                "acc_top5": MulticlassAccuracy(
                    num_classes=num_classes, top_k=5, average="macro"
                ),
            }
        )
        self.val_metrics = val_metrics.clone(prefix="val/")
        self.test_metrics = val_metrics.clone(prefix="test/")

    def forward(self, x: torch.Tensor):
        return self.net(x)

    def _get_loss(
        self,
        logits: torch.Tensor,
        y: torch.Tensor,
        smoothing: float = 0.0,
        sample_weights: Optional[torch.Tensor] = None,
    ):
        focal_gamma = self.hparams.get("focal_gamma", 0.0)

        # CrossEntropy with reduction='none' so we can apply sample weights or calculate Focal Loss
        ce_loss = F.cross_entropy(
            logits,
            y,
            weight=self.class_weights,
            label_smoothing=smoothing,
            reduction="none",
        )

        if sample_weights is not None:
            # Broadcast sample weights (ensure same shape as loss)
            ce_loss = ce_loss * sample_weights.to(ce_loss.device)

        if focal_gamma > 0:
            # Focal Loss: (1-pt)^gamma * CE
            # Use raw CE (no smoothing/weights) for pt to follow standard focal loss definition
            with torch.no_grad():
                raw_ce = F.cross_entropy(logits, y, reduction="none")
                pt = torch.exp(-raw_ce)

            loss = ((1 - pt) ** focal_gamma) * ce_loss
            return loss.mean()

        return ce_loss.mean()

    def training_step(self, batch: Any, batch_idx: int):
        # Support both standard (x, y) and weighted (x, y, sw) batches
        if len(batch) == 3:
            x, y, sw = batch
        else:
            x, y = batch
            sw = None

        # Hyperparameters for Mixup and Cutmix
        mixup_alpha = self.hparams.get("mixup_alpha", 0.0)
        cutmix_alpha = self.hparams.get("cutmix_alpha", 0.0)

        # Randomly choose between Mixup, Cutmix, or none
        r = np.random.rand()
        if (
            (mixup_alpha > 0 or cutmix_alpha > 0) and self.training and r < 1.0
        ):  # User implies they want them active
            index = torch.randperm(x.size(0)).to(self.device)
            y_a, y_b = y, y[index]

            # Mix the sample weights if they exist (to match the mixed labels)
            sw_a = sw
            sw_b = sw[index] if sw is not None else None

            # Apply Mixup or Cutmix
            if r < 0.5 and mixup_alpha > 0:
                # Mixup
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                x = lam * x + (1 - lam) * x[index, :]
            elif cutmix_alpha > 0:
                # Cutmix
                lam = np.random.beta(cutmix_alpha, cutmix_alpha)
                bbx1, bby1, bbx2, bby2 = self._rand_bbox(x.size(), lam)
                x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]
                # Adjust lambda to exactly match pixel ratio
                lam = 1 - (
                    (bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2])
                )
            else:
                lam = 1.0

            logits = self(x)
            loss_a = self._get_loss(
                logits, y_a, self.hparams.label_smoothing, sample_weights=sw_a
            )
            loss_b = self._get_loss(
                logits, y_b, self.hparams.label_smoothing, sample_weights=sw_b
            )
            loss = lam * loss_a + (1 - lam) * loss_b

            self.train_metrics.update(logits, y_a)
        else:
            # Standard path: handle optional sample weights from the dataloader
            logits = self(x)
            loss = self._get_loss(
                logits, y, self.hparams.label_smoothing, sample_weights=sw
            )
            self.train_metrics.update(logits, y)

        # Log training metrics and loss
        self.log_dict(
            self.train_metrics,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            {
                "train/loss": loss.detach(),
                "train/sample_weight_mean": sw.mean().detach()
                if sw is not None
                else 1.0,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        # Log learning rate
        opt = self.optimizers()
        if hasattr(opt, "param_groups"):
            self.log(
                "lr",
                opt.param_groups[0]["lr"],
                on_step=True,
                on_epoch=False,
                prog_bar=True,
            )

        return loss

    def _rand_bbox(self, size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # uniform
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def validation_step(self, batch: Any, batch_idx: int):
        x, y = batch
        logits = self(x)
        loss = self._get_loss(logits, y, smoothing=0.0)  # No smoothing for val

        # update metrics
        self.val_metrics.update(logits, y)

        # Log validation metrics and loss
        self.log_dict(
            self.val_metrics,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log(
            "val/loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int):
        x, y = batch
        logits = self(x)
        loss = self._get_loss(logits, y, smoothing=0.0)

        output = self.test_metrics(logits, y)
        self.log_dict(output, on_step=False, on_epoch=True, prog_bar=True)
        self.log(
            "test/loss", loss.detach(), on_step=False, on_epoch=True, prog_bar=True
        )
        return loss

    def configure_optimizers(self):
        opt_cfg = self.hparams.optimizer
        if opt_cfg is None:
            opt_cfg = {}

        if isinstance(opt_cfg, (dict, DictConfig)) and (
            "_target_" in opt_cfg or "target_class" in opt_cfg
        ):
            opt_args = OmegaConf.to_container(opt_cfg, resolve=True)
            if isinstance(opt_args, dict) and "target_class" in opt_args:
                opt_args["_target_"] = opt_args.pop("target_class")
            optimizer = instantiate(opt_args, params=self.parameters())
        elif hasattr(opt_cfg, "step") and hasattr(opt_cfg, "zero_grad"):
            optimizer = opt_cfg
        else:
            optimizer = torch.optim.AdamW(self.parameters(), **(opt_cfg or {}))

        # Support for LR finder/Tuner: override optimizer's LR with self.lr if set
        if self.lr is not None:
            for param_group in optimizer.param_groups:
                param_group["lr"] = self.lr

        if self.hparams.scheduler is not None:
            scheduler_cfg = self.hparams.scheduler
            # Manual instantiation to avoid Hydra's recursive instantiation issues with optimizer
            scheduler_args = OmegaConf.to_container(scheduler_cfg, resolve=True)
            if isinstance(scheduler_args, dict) and "target_class" in scheduler_args:
                scheduler_args["_target_"] = scheduler_args.pop("target_class")

            # Special handling for OneCycleLR to automatically set total_steps
            if "OneCycleLR" in scheduler_args.get("_target_", ""):
                if scheduler_args.get("total_steps") in [None, 1000, "???"]:
                    try:
                        total_steps = self.trainer.estimated_stepping_batches
                        if total_steps > 0:
                            scheduler_args["total_steps"] = int(total_steps)
                            print(
                                f"[INFO] Automatically set OneCycleLR total_steps to {total_steps}"
                            )
                    except Exception:
                        pass

            # Special handling for CosineAnnealingLR to match max_epochs
            if "CosineAnnealingLR" in scheduler_args.get("_target_", ""):
                try:
                    max_epochs = self.trainer.max_epochs
                    warmup_epochs = 10  # User requested 10 epochs warmup
                    scheduler_args["T_max"] = max(1, max_epochs - warmup_epochs)
                    print(
                        f"[INFO] Automatically set CosineAnnealingLR T_max to {scheduler_args['T_max']}"
                    )
                except Exception:
                    pass

            # Remove Lightning-specific keys
            interval = scheduler_args.pop("interval", "epoch")
            monitor = scheduler_args.pop("monitor", "val/loss")
            frequency = scheduler_args.pop("frequency", 1)

            base_scheduler = instantiate(scheduler_args, optimizer=optimizer)

            # Reverted conditional logic: The structure (SequentialLR) MUST be identical
            # during resumption so that the scheduler state is restored correctly.
            if "CosineAnnealingLR" in scheduler_args.get("_target_", ""):
                from torch.optim.lr_scheduler import LinearLR, SequentialLR

                warmup_scheduler = LinearLR(
                    optimizer,
                    start_factor=0.01,
                    end_factor=1.0,
                    total_iters=warmup_epochs,
                )
                scheduler = SequentialLR(
                    optimizer,
                    schedulers=[warmup_scheduler, base_scheduler],
                    milestones=[warmup_epochs],
                )
                print(
                    f"[INFO] Initializing {warmup_epochs} epochs linear warmup with CosineAnnealingLR"
                )
            else:
                scheduler = base_scheduler

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": monitor,
                    "interval": interval,
                    "frequency": frequency,
                },
            }

        return {"optimizer": optimizer}

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0):
        # Support both (image, name) for test and (image, label) for val
        images, ids = batch[0], batch[1]
        logits = self(images)
        probs = torch.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs, "ids": ids}

    def on_train_epoch_end(self) -> None:
        # Periodically clear CUDA cache on Windows to prevent fragmentation-related OOMs
        if torch.cuda.is_available() and os.name == "nt":
            torch.cuda.empty_cache()

    def on_validation_epoch_end(self) -> None:
        if torch.cuda.is_available() and os.name == "nt":
            torch.cuda.empty_cache()
