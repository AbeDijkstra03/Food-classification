import hydra
from omegaconf import DictConfig, OmegaConf
from hydra.utils import instantiate
import pandas as pd
from pathlib import Path
import torch
import numpy as np
from collections import OrderedDict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train")
def main(cfg: DictConfig):
    # Hydra changes the working directory to outputs/<date>/<time>/.
    # All relative paths must be resolved against the *original* project root.
    try:
        project_root = Path(hydra.utils.get_original_cwd()).resolve()
    except ValueError:
        # fall back to repo root (parent of `experiments/`)
        project_root = Path(__file__).resolve().parents[1]

    # Resolve data_dir to an absolute path
    data_dir = str(project_root / cfg.datamodule.data_dir)
    OmegaConf.update(cfg, "datamodule.data_dir", data_dir, force_add=True)

    datamodule = instantiate(cfg.datamodule)
    datamodule.setup()  # Ensure datasets are initialized
    model = instantiate(cfg.model)

    checkpoint_path = cfg.get("ckpt_path")
    if not checkpoint_path:
        raise ValueError(
            "Please provide `ckpt_path` (e.g., python experiments/predict.py ckpt_path=...)"
        )

    if not Path(checkpoint_path).is_absolute():
        checkpoint_path = str(project_root / checkpoint_path)

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"]

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("_orig_mod.", "") if "_orig_mod." in k else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=False)

    # GPU and Compile
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if cfg.get("use_compile"):
        print("Compiling model for faster inference...")
        model = torch.compile(model)

    trainer = instantiate(cfg.trainer, logger=False)

    stage = cfg.get("stage", "predict")
    print(f"Running predictions on {stage} set...")

    if stage == "val":
        dataloader = datamodule.val_dataloader()
    elif stage == "test":
        dataloader = datamodule.test_dataloader()
    else:
        dataloader = datamodule.predict_dataloader()

    predictions = trainer.predict(model=model, dataloaders=dataloader)

    # Process results
    all_ids = []
    all_probs = []
    all_preds = []

    for batch in predictions:
        # labels/names are in 'ids'
        ids = batch["ids"]
        probs = batch["probs"]

        if isinstance(ids, torch.Tensor):
            all_ids.extend(ids.cpu().numpy())
        else:
            all_ids.extend(ids)

        all_probs.append(probs.cpu().numpy())
        all_preds.extend((torch.argmax(probs, dim=1) + 1).cpu().numpy())

    all_probs = np.concatenate(all_probs)

    # Save results
    output_name = cfg.get("output_name", "predictions")

    # Save probabilities
    np.save(f"{output_name}_probs.npy", all_probs)

    # Save CSV
    if stage == "predict" or stage == "test":
        df = pd.DataFrame({"img_name": all_ids, "label": all_preds})
    else:
        # Validation: ids are labels
        df = pd.DataFrame({"true_label": all_ids, "pred_label": all_preds})

    df.to_csv(f"{output_name}.csv", index=False)
    print(f"Saved {output_name}.csv and {output_name}_probs.npy!")


if __name__ == "__main__":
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
