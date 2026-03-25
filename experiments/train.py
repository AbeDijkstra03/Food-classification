import hydra
import torch
import os
import tempfile
from collections import OrderedDict
from omegaconf import DictConfig, ListConfig, OmegaConf

# PyTorch 2.6+ security: Allow OmegaConf objects in checkpoints
# (needed for restoration of state during tuner's scale_batch_size/tune_lr)
if hasattr(torch.serialization, "add_safe_globals"):
    # Exhaustive list of OmegaConf classes that might be serialized in checkpoints
    safe_types = [DictConfig, ListConfig]
    try:
        from omegaconf.base import ContainerMetadata, Metadata, Node
        from omegaconf.nodes import (
            AnyNode,
            BooleanNode,
            DictNode,
            EnumNode,
            FloatNode,
            IntegerNode,
            ListNode,
            StringNode,
            ValueNode,
        )

        safe_types.extend(
            [
                ContainerMetadata,
                Metadata,
                Node,
                AnyNode,
                BooleanNode,
                DictNode,
                EnumNode,
                FloatNode,
                IntegerNode,
                ListNode,
                StringNode,
                ValueNode,
            ]
        )
    except ImportError:
        pass
    torch.serialization.add_safe_globals(safe_types)

import lightning.pytorch as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    TQDMProgressBar,
)
from src.callbacks.diagnostics import MLFlowDiagnosticsCallback
from hydra.utils import instantiate
import json
import sqlite3
import shutil
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import logging
import warnings

# Suppress metrics warnings during 1-batch runs where not all classes are present
warnings.filterwarnings("ignore", message=".*No positive samples in targets.*")
warnings.filterwarnings(
    "ignore", message=".*Average precision score for one or more classes was `nan`.*"
)
# Suppress PyTorch Lightning internal deprecation warnings (must be set before lightning import)
warnings.filterwarnings("ignore", message=r".*LeafSpec.*is deprecated.*")


def _next_mlflow_run_name(experiment_name: str, tracking_uri: str) -> str:
    """Generate a predictable incremental run name.

    This ensures each run has a unique, human-readable name like "Run 1",
    "Run 2", etc.  Uses lightweight pagination to count runs instead of
    fetching all run data.
    """
    client = MlflowClient(tracking_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        exp_id = client.create_experiment(experiment_name)
    else:
        exp_id = exp.experiment_id

    # Count runs efficiently via small-page iteration instead of
    # fetching up to 50 000 full run objects.
    count = 0
    page_token = None
    while True:
        result = client.search_runs(exp_id, "", max_results=1000, page_token=page_token)
        count += len(result)
        page_token = result.token if hasattr(result, "token") else None
        if not page_token:
            break
    return f"Run {count + 1}"


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig):
    # Silence noisy lightning terminal info such as litmodels tips (which cause Unicode crashes)
    logging.getLogger("lightning.pytorch").setLevel(logging.WARNING)
    logging.getLogger("lightning.fabric").setLevel(logging.WARNING)

    # Hydra changes the working directory to outputs/<date>/<time>/.
    # All relative paths (MLflow DB, artifact store) must be resolved against
    # the *original* project root to avoid creating scattered copies.
    #
    # When this function is called directly (e.g., from unit tests) Hydra may not
    # have initialized its global config. In that case fall back to locating the
    # repo root relative to this module.
    try:
        project_root = Path(hydra.utils.get_original_cwd()).resolve()
    except ValueError:
        # fall back to repo root (parent of `experiments/`)
        project_root = Path(__file__).resolve().parents[1]

    # Build absolute MLflow paths
    tracking_uri = f"sqlite:///{(project_root / 'mlflow.db').as_posix()}"
    artifact_location = (project_root / "mlruns").as_uri()

    # Override the config values so every downstream consumer sees absolute paths
    OmegaConf.update(cfg, "logger.tracking_uri", tracking_uri, force_add=True)
    OmegaConf.update(cfg, "logger.artifact_location", artifact_location, force_add=True)

    # Set global MLFlow tracking URI so mlflow.log_figure() works everywhere
    mlflow.set_tracking_uri(tracking_uri)

    # Resolve data_dir to an absolute path (Hydra CWD affects relative paths)
    data_dir = str(project_root / cfg.datamodule.data_dir)
    OmegaConf.update(cfg, "datamodule.data_dir", data_dir, force_add=True)

    # Set seed for reproducibility
    L.seed_everything(cfg.seed, workers=True)

    # Set safe matrix multiply defaults for CUDA devices (helps avoid cublasLt unsupported heuristics)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.benchmark = False

    # 1. Instantiate the DataModule
    print("Instantiating DataModule...")
    datamodule = instantiate(cfg.datamodule)

    # Force setup so the datamodule can compute dataset statistics (num_classes, etc.)
    datamodule.setup(stage="fit")

    # Ensure the config reflects the actual DataLoader settings.
    # On Windows we may override workers / pin_memory for stability (shared memory limits).
    for key in ("num_workers", "pin_memory", "prefetch_factor"):
        if hasattr(datamodule.hparams, key):
            OmegaConf.update(
                cfg,
                f"datamodule.{key}",
                getattr(datamodule.hparams, key),
                force_add=True,
            )

    # 2. Instantiate the Model
    model_name = cfg.model.net.get("_target_", "Model").split(".")[-1]
    print(f"Instantiating Model: {model_name}...")
    # Ensure the model has the correct number of classes (prevents invalid label errors)
    num_classes = getattr(datamodule, "num_classes", None)
    if num_classes is None:
        # Fallback: try to infer from the datamodule train dataframe
        if hasattr(datamodule, "data_train") and datamodule.data_train is not None:
            num_classes = int(datamodule.data_train.df["label"].nunique())

    if num_classes is None:
        raise ValueError(
            "Could not infer num_classes from the datamodule. Please set it explicitly."
        )

    # Update config dynamically so nested modules (like `net`) also receive the correct num_classes
    OmegaConf.update(cfg, "model.num_classes", num_classes, force_add=True)
    if hasattr(cfg.model, "net"):
        OmegaConf.update(cfg, "model.net.num_classes", num_classes, force_add=True)

    # ───── Pipeline Optimizations (Notebook Features) ───────────
    # Fetch class weights for balanced loss
    class_weights = None
    if getattr(cfg, "balanced_loss", False):
        print("Calculating class weights (balanced loss)...")
        class_weights = datamodule.get_class_weights()

    # Inject smoothing and mixup from top-level config
    for key in ["label_smoothing", "mixup_alpha"]:
        if hasattr(cfg, key):
            OmegaConf.update(cfg, f"model.{key}", getattr(cfg, key), force_add=True)

    # Pass class_weights as a keyword argument to override the config value
    model = instantiate(cfg.model, class_weights=class_weights)

    # Compile the model for faster execution (PyTorch 2.x graph optimisation).
    # Only attempt compilation if Triton is available, otherwise torch.compile will fail at runtime.
    # This is common on Windows where Triton is not installed by default.
    if torch.cuda.is_available():
        if os.name == "nt":
            print(
                "Skipping torch.compile() on Windows: this feature is currently unstable and can cause memory access violations. "
                "Run on Linux to enable compilation."
            )
        else:
            try:
                # torch.utils._triton.has_triton() is the recommended check for Triton availability
                from torch.utils import _triton

                has_triton = _triton.has_triton()
            except Exception:
                has_triton = False

            if has_triton and getattr(cfg, "torch_compile", True):
                try:
                    model.net = torch.compile(model.net)
                    print("Model compiled with torch.compile()")
                except Exception as e:
                    print(f"torch.compile() not available, running eagerly. ({e})")
            else:
                print(
                    "Skipping torch.compile(): Triton is not available. "
                    "Install Triton or run without torch.compile to enable compilation."
                )

    # 3. Instantiate the Logger
    use_mlflow = (
        OmegaConf.select(cfg, "mlflow.enabled")
        if OmegaConf.select(cfg, "mlflow.enabled") is not None
        else True
    )

    if use_mlflow:
        print("Instantiating MLFlow logger...")

        # Ensure each run has a human-readable incremental name
        run_name = None
        experiment_name = (
            model.net.__class__.__name__
            if hasattr(model, "net")
            else model.__class__.__name__
        )

        # Only compute an incremental run name if we are *not* resuming a specific run_id
        if not OmegaConf.select(cfg, "logger.run_id"):
            try:
                run_name = _next_mlflow_run_name(
                    experiment_name=experiment_name,
                    tracking_uri=cfg.logger.tracking_uri,
                )
            except Exception as e:
                # Fallback if MLflow isn't available, or if we cannot connect
                print(f"Warning: could not compute run name; using default. ({e})")

        if run_name is not None:
            logger = instantiate(
                cfg.logger, experiment_name=experiment_name, run_name=run_name
            )
        else:
            # This handles both the case where run_name couldn't be computed
            # and the case where run_id is already in cfg.logger
            logger = instantiate(cfg.logger, experiment_name=experiment_name)

        # Only log hyperparams if we are not resuming a run (to avoid "Changing param values" exceptions)
        if not OmegaConf.select(cfg, "logger.run_id"):
            logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
        else:
            print(
                f"[INFO] Resuming Run ID: {cfg.logger.run_id}. Skipping explicit hyperparameter logging to avoid MLFlow conflicts."
            )
    else:
        print("MLFlow logging disabled (mlflow.enabled=false). Using no logger.")
        logger = False

    callbacks = []
    if "callbacks" in cfg and isinstance(cfg.callbacks, (dict, DictConfig)):
        for _, cb_conf in cfg.callbacks.items():
            if isinstance(cb_conf, (dict, DictConfig)) and "_target_" in cb_conf:
                callbacks.append(instantiate(cb_conf))

    # In fast_dev_run mode, we avoid writing checkpoints or stopping early to keep runs lightweight.
    fast_dev_run = cfg.trainer.get("fast_dev_run", False)

    # Add custom MLFlow & LR trackers
    if use_mlflow:
        callbacks.append(LearningRateMonitor(logging_interval="step"))
        # Only add diagnostics if we're not in a lightweight fast_dev_run
        if not fast_dev_run:
            callbacks.append(
                MLFlowDiagnosticsCallback(log_every_n_steps=50, log_histograms_epochs=5)
            )

    if not fast_dev_run:
        # Save checkpoints and tuner files to the Hydra output directory to keep repo root clean.
        # os.getcwd() inside @hydra.main points to the current run's output folder.
        run_output_dir = Path(os.getcwd()).resolve()
        ckpt_dir = str(run_output_dir / "checkpoints")
        val_split = cfg.datamodule.get("val_split", 0.2)
        if val_split > 0:
            callbacks.append(
                ModelCheckpoint(
                    dirpath=ckpt_dir,
                    filename="best-{epoch:02d}-{val_loss:.4f}",
                    monitor="val/loss",
                    mode="min",
                    save_top_k=1,
                    save_last=True,
                    verbose=True,
                )
            )
        else:
            callbacks.append(
                ModelCheckpoint(
                    dirpath=ckpt_dir,
                    filename="final-{epoch:02d}",
                    save_top_k=0,  # Don't save "best" (val/loss doesn't exist)
                    save_last=True,
                    verbose=True,
                )
            )

        # Add TQDM progress bar with high refresh rate for better responsiveness
        callbacks.append(TQDMProgressBar(refresh_rate=1))

        # Always add EarlyStopping to avoid wasting compute after convergence,
        # but only if we have a validation set to monitor.
        if val_split > 0:
            callbacks.append(
                EarlyStopping(
                    monitor="val/loss",
                    patience=20,
                    mode="min",
                    verbose=True,
                )
            )
        else:
            print("[INFO] val_split=0: Skipping EarlyStopping.")

    # 4. Instantiate the Trainer
    print("Instantiating Trainer...")

    # Intercept fast_dev_run to preserve MLFlow logging
    if cfg.trainer.get("fast_dev_run", False):
        print(
            "Intercepting fast_dev_run: converting to 1-batch regular run to keep MLFlow logger active."
        )
        OmegaConf.update(cfg, "trainer.fast_dev_run", False, force_add=True)
        OmegaConf.update(cfg, "trainer.limit_train_batches", 1, force_add=True)
        OmegaConf.update(cfg, "trainer.limit_val_batches", 1, force_add=True)
        OmegaConf.update(cfg, "trainer.limit_test_batches", 1, force_add=True)
        OmegaConf.update(cfg, "trainer.max_epochs", 1, force_add=True)
        OmegaConf.update(cfg, "trainer.log_every_n_steps", 1, force_add=True)
        # Avoid writing checkpoints during fast_dev_run
        OmegaConf.update(cfg, "trainer.enable_checkpointing", False, force_add=True)

    trainer = instantiate(
        cfg.trainer, logger=logger, callbacks=callbacks, default_root_dir=os.getcwd()
    )

    # Explicitly print hardware usage since we silenced the noisier lightning logs
    print(f"--- Training device identified: {trainer.strategy.root_device} ---")

    # 4.5. Log Dataset Metadata
    dataset_metadata = {
        "num_classes": num_classes,
        "max_label": getattr(datamodule, "max_label", None),
        "data_dir": getattr(datamodule.hparams, "data_dir", None),
        "batch_size": getattr(datamodule.hparams, "batch_size", None),
        "train_size": len(datamodule.data_train)
        if getattr(datamodule, "data_train", None)
        else 0,
        "val_size": len(datamodule.data_val)
        if getattr(datamodule, "data_val", None)
        else 0,
    }

    if getattr(datamodule, "data_train", None) and hasattr(datamodule.data_train, "df"):
        # Convert index/keys to int/str for JSON serialization
        class_dist = {
            int(k): int(v)
            for k, v in datamodule.data_train.df["label"]
            .value_counts()
            .to_dict()
            .items()
        }
        dataset_metadata["train_class_distribution"] = class_dist

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        metadata_path = f.name
        json.dump(dataset_metadata, f, indent=4)

    if hasattr(logger, "experiment") and hasattr(logger, "run_id") and logger.run_id:
        logger.experiment.log_artifact(logger.run_id, metadata_path)

    if os.path.exists(metadata_path):
        os.remove(metadata_path)

    # 5. Execute Training
    train_size = (
        len(datamodule.data_train) if getattr(datamodule, "data_train", None) else "?"
    )
    val_size = (
        len(datamodule.data_val) if getattr(datamodule, "data_val", None) else "?"
    )
    workers = getattr(datamodule.hparams, "num_workers", cfg.datamodule.num_workers)
    pin_memory = getattr(datamodule.hparams, "pin_memory", cfg.datamodule.pin_memory)

    print(f"\n{'='*60}")
    print("  Starting training!")
    print(f"  Device : {trainer.strategy.root_device}")
    print(f"  Epochs : {trainer.max_epochs}")
    print(f"  Train  : {train_size} samples  |  Val: {val_size} samples")
    print(
        f"  Batch  : {cfg.datamodule.batch_size}  |  Workers: {workers} | pin_memory: {pin_memory}"
    )
    print(f"{'='*60}\n")

    def _is_shared_memory_error(exc: Exception) -> bool:
        msg = str(exc)
        return (
            "Couldn't open shared file mapping" in msg
            or "error code: <1455>" in msg
            or "The paging file is too small" in msg
            or "nvperf_host.dll" in msg
            or ("shared file" in msg and "mapping" in msg)
        )

    def _is_cuda_unknown_error(exc: Exception) -> bool:
        return "CUDA error: unknown error" in str(exc)

    def _is_cublas_status_not_supported(exc: Exception) -> bool:
        return "CUBLAS_STATUS_NOT_SUPPORTED" in str(exc)

    def _is_windows_access_violation(exc: Exception) -> bool:
        # Check for Common Windows access violation error messages or codes
        msg = str(exc)
        return (
            "0xc0000005" in msg
            or "-1073741819" in msg
            or "The instruction at" in msg
            and "referenced memory at" in msg
        )

    def _build_datamodule() -> L.LightningDataModule:
        dm = instantiate(cfg.datamodule)
        dm.setup(stage="fit")
        return dm

    def _clean_checkpoint(ckpt_path: str) -> str:
        """Strip or add torch.compile's _orig_mod prefix to ensure compatibility with current model state."""
        # Determine if the CURRENT model expects prefixes by checking its state-dict keys
        is_compiled = any(
            k.startswith("net._orig_mod.") for k in model.state_dict().keys()
        )

        print(
            f"[INFO] Checking checkpoint compatibility (is_compiled={is_compiled}): {ckpt_path}"
        )
        try:
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if "state_dict" not in checkpoint:
                return ckpt_path

            state_dict = checkpoint["state_dict"]
            has_orig_mod = any(
                k.startswith("net._orig_mod.") for k in state_dict.keys()
            )

            # If there's a mismatch between current model and checkpoint, we adjust the checkpoint
            if is_compiled and not has_orig_mod:
                print(
                    "[INFO] Adding '_orig_mod.' prefix to checkpoint state_dict to match compiled model."
                )
                new_state_dict = OrderedDict()
                for k, v in state_dict.items():
                    new_key = (
                        k.replace("net.", "net._orig_mod.")
                        if k.startswith("net.") and "_orig_mod." not in k
                        else k
                    )
                    new_state_dict[new_key] = v
                checkpoint["state_dict"] = new_state_dict
            elif not is_compiled and has_orig_mod:
                print(
                    "[INFO] Stripping '_orig_mod.' prefix from checkpoint state_dict to match naked model."
                )
                new_state_dict = OrderedDict()
                for k, v in state_dict.items():
                    new_key = k.replace("net._orig_mod.", "net.")
                    new_state_dict[new_key] = v
                checkpoint["state_dict"] = new_state_dict
            else:
                # Keys already match expectation (both compiled or both naked)
                return ckpt_path

            # Save to a temporary file
            temp_ckpt = os.path.join(
                tempfile.gettempdir(), f"cleaned_{os.path.basename(ckpt_path)}"
            )
            torch.save(checkpoint, temp_ckpt)
            print(f"[INFO] Saved compatible checkpoint to: {temp_ckpt}")
            return temp_ckpt
        except Exception as e:
            print(
                f"[WARNING] Failed to adjust checkpoint compatibility: {e}. Proceeding with original."
            )

        return ckpt_path

    def _clean_mlflow_database(db_path: str, run_id: str, ckpt_path: str):
        """Backup and prune MLFlow records for monotonic resumption."""
        print(
            f"[INFO] Cleaning MLFlow database for monotonic resumption (Run: {run_id})"
        )
        try:
            # 1. Backup
            # Use project_root to ensure we find the db
            db_abs_path = Path(db_path)
            if not db_abs_path.is_absolute():
                db_abs_path = project_root / db_path

            if db_abs_path.exists():
                backup_path = f"{db_abs_path}.bak"
                shutil.copy2(db_abs_path, backup_path)
                print(f"[INFO] Backed up {db_abs_path} to {backup_path}")
            else:
                print(
                    f"[WARNING] MLFlow database not found at {db_abs_path}, skipping cleanup."
                )
                return

            # 2. Extract step/epoch from checkpoint
            # Use original ckpt for metadata extraction
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            resumption_step = ckpt.get("global_step", 0)
            resumption_epoch = ckpt.get("epoch", 0)

            # 3. DB Pruning
            conn = sqlite3.connect(str(db_abs_path))
            cursor = conn.cursor()
            # Normalize run_id (MLFlow sometimes strips dashes)
            clean_run_id = run_id.replace("-", "")
            cursor.execute(
                "SELECT run_uuid, experiment_id FROM runs WHERE run_uuid = ? OR run_uuid = ?",
                (run_id, clean_run_id),
            )
            row = cursor.fetchone()
            if row:
                run_uuid, exp_id = row
                # Delete metrics logged *at or after* the resumption point
                cursor.execute(
                    "DELETE FROM metrics WHERE run_uuid = ? AND step >= ?",
                    (run_uuid, resumption_step),
                )
                cursor.execute(
                    "DELETE FROM latest_metrics WHERE run_uuid = ? AND step >= ?",
                    (run_uuid, resumption_step),
                )
                conn.commit()
                print(
                    f"[SUCCESS] Pruned future metrics (step >= {resumption_step}) from database."
                )

                # 4. Artifact Pruning
                # My diagnostics callback saves to artifacts/histograms/epoch_<N>
                artifact_root = (
                    project_root / "mlruns" / str(exp_id) / run_uuid / "artifacts"
                )
                if artifact_root.exists():
                    hist_dir = artifact_root / "histograms"
                    if hist_dir.exists():
                        for epoch_dir in hist_dir.iterdir():
                            if epoch_dir.is_dir() and epoch_dir.name.startswith(
                                "epoch_"
                            ):
                                try:
                                    e_num = int(epoch_dir.name.split("_")[1])
                                    if e_num > resumption_epoch:
                                        print(
                                            f"[INFO] Removing future artifact directory: {epoch_dir.name}"
                                        )
                                        shutil.rmtree(epoch_dir)
                                except Exception:
                                    pass
            else:
                print(f"[WARNING] Run ID {run_id} not found in MLFlow records.")
            conn.close()
        except Exception as e:
            print(f"[WARNING] MLFlow cleanup failed: {e}")

    def _build_trainer() -> L.Trainer:
        return instantiate(
            cfg.trainer,
            logger=logger,
            callbacks=callbacks,
            default_root_dir=os.getcwd(),
        )

    # 4.5. Metadata and Path Resolution
    # Resolve ckpt_path to an absolute path early to avoid Hydra's chdir issues
    resumption_ckpt = cfg.get("ckpt_path")
    if resumption_ckpt:
        try:
            project_root = Path(hydra.utils.get_original_cwd()).resolve()
        except ValueError:
            project_root = Path(__file__).resolve().parents[1]

        if not Path(resumption_ckpt).is_absolute():
            resumption_ckpt = str(project_root / resumption_ckpt)
        print(f"[INFO] Resuming training from checkpoint: {resumption_ckpt}")

    attempt = 0
    max_attempts = 4  # Increased attempts to allow for multiple memory halving steps
    trainer = None
    datamodule = None

    try:
        while attempt < max_attempts:
            attempt += 1
            datamodule = _build_datamodule()
            trainer = _build_trainer()

            # Optional smart tuning (only once during first attempt)
            # Skip tuning in fast_dev_run mode to ensure sanity checks are actually fast.
            scale_bs = OmegaConf.select(cfg, "tuner.scale_batch_size")
            tune_lr = OmegaConf.select(cfg, "tuner.tune_lr")
            is_tuning = (scale_bs and scale_bs in ("power", "binsearch")) or tune_lr

            if attempt == 1 and not fast_dev_run and is_tuning:
                # Restore INFO logging temporarily so the user can see tuner progress.
                # This is critical on Windows where each trial can be slow.
                l_logger = logging.getLogger("lightning.pytorch")
                prev_level = l_logger.level
                l_logger.setLevel(logging.INFO)

                print("\n" + "-" * 40)
                print("  Tuning Phase: Optimizing batch size and learning rate...")
                print(
                    "  (Note: This may take a few minutes without a progress bar on Windows)"
                )
                print("-" * 40)

                # Evaluate which tuner API is available in this Lightning version.
                tuner = None
                if hasattr(trainer, "tuner") and trainer.tuner is not None:
                    tuner = trainer.tuner
                else:
                    try:
                        from lightning.pytorch.tuner import Tuner

                        tuner = Tuner(trainer)
                    except Exception:
                        tuner = None

                scale_bs = OmegaConf.select(cfg, "tuner.scale_batch_size")
                if scale_bs and scale_bs in ("power", "binsearch"):
                    try:
                        if hasattr(trainer, "tune"):
                            print(
                                f"[INFO] auto scaling batch size via trainer.tune(scale_batch_size='{scale_bs}')"
                            )
                            trainer.tune(model=model, datamodule=datamodule)
                        elif tuner is not None and hasattr(tuner, "scale_batch_size"):
                            print(
                                f"[INFO] auto scaling batch size via tuner.scale_batch_size(mode='{scale_bs}')"
                            )
                            tuner.scale_batch_size(
                                model=model, datamodule=datamodule, mode=scale_bs
                            )
                        else:
                            raise RuntimeError(
                                "No compatible tuner.scale_batch_size API found"
                            )

                        tuned_bs = getattr(datamodule.hparams, "batch_size", None)
                        if tuned_bs is not None:
                            OmegaConf.update(
                                cfg,
                                "datamodule.batch_size",
                                int(tuned_bs),
                                force_add=True,
                            )
                            print(f"[INFO] tuned batch size: {tuned_bs}")
                    except Exception as e:
                        print(f"[WARNING] batch size scaling failed: {e}")

                if OmegaConf.select(cfg, "tuner.tune_lr"):
                    try:
                        print("[INFO] running learning rate finder")
                        if tuner is not None and hasattr(tuner, "lr_find"):
                            lr_finder = tuner.lr_find(
                                model=model,
                                datamodule=datamodule,
                                min_lr=1e-6,
                                max_lr=1e-1,
                            )
                        elif hasattr(trainer, "tuner") and hasattr(
                            trainer.tuner, "lr_find"
                        ):
                            lr_finder = trainer.tuner.lr_find(
                                model=model,
                                datamodule=datamodule,
                                min_lr=1e-6,
                                max_lr=1e-1,
                            )
                        else:
                            raise RuntimeError("No compatible lr_find API found")

                        new_lr = lr_finder.suggestion()
                        print(f"[INFO] lr_find suggests lr={new_lr:.2e}")
                        if isinstance(model.hparams.optimizer, dict):
                            model.hparams.optimizer["lr"] = float(new_lr)
                        OmegaConf.update(
                            cfg, "model.optimizer.lr", float(new_lr), force_add=True
                        )
                    except Exception as e:
                        print(f"[WARNING] lr_find failed: {e}")

                # Restore previous logging level before main training loop
                l_logger.setLevel(prev_level)
                print("-" * 40 + "\n")

            # 5. Final Instantiation and Training
            try:
                if not fast_dev_run:
                    print("\n" + "=" * 60)
                    print(
                        "  Initializing Dataloader and starting main training loop..."
                    )
                    print(
                        "  (Note: Step 0% may stay for a moment while data loads into VRAM)"
                    )
                    print("=" * 60 + "\n")

                # Pass weights_only=False to allow loading OmegaConf objects from the checkpoint
                # (Common in PyTorch 2.6+ with Lightning/Hydra)
                try:
                    # Clean checkpoint before loading to handle torch.compile compatibility
                    fit_ckpt = (
                        _clean_checkpoint(resumption_ckpt) if resumption_ckpt else None
                    )

                    # Clean MLFlow database if we are resuming a run
                    run_id = OmegaConf.select(cfg, "logger.run_id")
                    if run_id and resumption_ckpt:
                        db_path = (
                            "mlflow.db"  # Standard relative path from project_root
                        )
                        _clean_mlflow_database(db_path, run_id, resumption_ckpt)

                    trainer.fit(
                        model=model,
                        datamodule=datamodule,
                        ckpt_path=fit_ckpt,
                        weights_only=False,
                    )
                except TypeError:
                    # If this Lightning version doesn't support weights_only in fit()
                    fit_ckpt = (
                        _clean_checkpoint(resumption_ckpt) if resumption_ckpt else None
                    )

                    # Clean MLFlow database if we are resuming a run
                    run_id = OmegaConf.select(cfg, "logger.run_id")
                    if run_id and resumption_ckpt:
                        db_path = "mlflow.db"
                        _clean_mlflow_database(db_path, run_id, resumption_ckpt)

                    trainer.fit(model=model, datamodule=datamodule, ckpt_path=fit_ckpt)
                break
            except torch.cuda.OutOfMemoryError:
                if attempt >= max_attempts:
                    print(
                        "[FATAL] OutOfMemoryError persisted after maximum retry attempts."
                    )
                    raise

                print(f"[WARNING] Caught CUDA OutOfMemoryError (Attempt {attempt}).")
                print(
                    "Initiating automatic fallback: Halving batch size and doubling gradient accumulation."
                )

                # Free VRAM explicitly
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Calculate new parameters
                current_batch_size = OmegaConf.select(
                    cfg, "datamodule.batch_size"
                ) or getattr(datamodule.hparams, "batch_size", 32)
                current_accumulate = (
                    OmegaConf.select(cfg, "trainer.accumulate_grad_batches") or 1
                )

                new_batch_size = max(1, current_batch_size // 2)
                new_accumulate = current_accumulate * 2

                print(
                    f"  --> Changing batch_size from {current_batch_size} to {new_batch_size}"
                )
                print(
                    f"  --> Changing accumulate_grad_batches from {current_accumulate} to {new_accumulate}"
                )

                # Apply fallbacks for the next attempt
                OmegaConf.update(
                    cfg, "datamodule.batch_size", new_batch_size, force_add=True
                )
                OmegaConf.update(
                    cfg,
                    "trainer.accumulate_grad_batches",
                    new_accumulate,
                    force_add=True,
                )
                continue

            except MemoryError:
                # Catch system RAM OOM
                if attempt >= max_attempts:
                    raise

                print(
                    f"[WARNING] System MemoryError caught (Attempt {attempt}). Reducing workers to 0 and prefetch to 2."
                )
                OmegaConf.update(cfg, "datamodule.num_workers", 0, force_add=True)
                OmegaConf.update(cfg, "datamodule.pin_memory", False, force_add=True)
                OmegaConf.update(cfg, "datamodule.prefetch_factor", 2, force_add=True)
                continue

            except Exception as e:
                if attempt >= max_attempts:
                    raise

                if (
                    _is_shared_memory_error(e)
                    or _is_cuda_unknown_error(e)
                    or _is_windows_access_violation(e)
                ):
                    print(
                        f"[WARNING] Encountered a platform stability issue ({e}). "
                        "Retrying with safer DataLoader settings (num_workers=0)."
                    )
                    # Safer settings (Windows/Windows-like shared-memory or access issues)
                    OmegaConf.update(cfg, "datamodule.num_workers", 0, force_add=True)
                    OmegaConf.update(
                        cfg, "datamodule.pin_memory", False, force_add=True
                    )
                    OmegaConf.update(
                        cfg, "datamodule.prefetch_factor", 2, force_add=True
                    )
                    continue

                if _is_cublas_status_not_supported(e):
                    print(
                        "[WARNING] CUBLAS_STATUS_NOT_SUPPORTED detected. "
                        "Disabling aggressive CUDA optimizations and moving to float32 training."
                    )
                    if torch.cuda.is_available():
                        torch.backends.cuda.matmul.allow_tf32 = False
                        torch.set_float32_matmul_precision("high")
                        torch.backends.cudnn.benchmark = False

                    OmegaConf.update(
                        cfg, "trainer.precision", "32-true", force_add=True
                    )
                    OmegaConf.update(cfg, "trainer.accelerator", "auto", force_add=True)
                    OmegaConf.update(cfg, "trainer.devices", 1, force_add=True)
                    OmegaConf.update(
                        cfg,
                        "datamodule.batch_size",
                        max(1, int(cfg.datamodule.batch_size) // 2),
                        force_add=True,
                    )
                    OmegaConf.update(
                        cfg,
                        "trainer.accumulate_grad_batches",
                        (cfg.trainer.get("accumulate_grad_batches", 1) * 2),
                        force_add=True,
                    )
                    continue

                raise
    finally:
        if use_mlflow and trainer is not None:
            # Explicitly end the MLflow run via the logger instance to ensure PyTorch Lightning's tracked run terminates
            if (
                hasattr(trainer, "logger")
                and hasattr(trainer.logger, "run_id")
                and trainer.logger.run_id
            ):  # Removed explicit set_terminated(..., status="FINISHED") to allow continuous logging across attempts
                pass
            mlflow.end_run()


if __name__ == "__main__":
    # Ensure tensor cores are utilized efficiently
    torch.set_float32_matmul_precision("medium")

    # Increase recompile limit for torch.compile to handle models with many unique
    # stochastic depth rates (like ConvNeXt or Vision Transformers).
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = 64
    elif hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    # Work around a Python 3.14 argparse change that breaks Hydra's shell
    # completion argument help formatting (LazyCompletionHelp isn't iterable).
    try:
        import argparse

        from hydra._internal.utils import LazyCompletionHelp

        _orig_expand_help = argparse.HelpFormatter._expand_help

        def _patched_expand_help(self, action):
            try:
                return _orig_expand_help(self, action)
            except TypeError:
                if isinstance(getattr(action, "help", None), LazyCompletionHelp):
                    return str(action.help)
                raise

        argparse.HelpFormatter._expand_help = _patched_expand_help
    except Exception:
        pass

    main()
