"""Обучение 3D U-Net для сегментации опухолей мозга (режимы sanity и train)."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss

from src.dataset import create_dataloaders, discover_patients, split_dataset
from src.model import build_unet
from src.postprocess import compute_dice


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение 3D U-Net (PyTorch + MONAI) на FLAIR .nrrd")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Путь к config.yaml")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["sanity", "train"],
        default="train",
        help="sanity — overfit check на 1 пациенте; train — обучение со сплитом 80/20",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Переопределить папку датасета")
    parser.add_argument("--epochs", type=int, default=None, help="Переопределить число эпох")
    parser.add_argument("--lr", type=float, default=None, help="Переопределить learning rate")
    parser.add_argument("--output-dir", type=str, default=None, help="Папка для сохранения весов")
    return parser.parse_args()


@torch.no_grad()
def evaluate_full_volumes(
    model: torch.nn.Module,
    val_loader: Any,
    device: torch.device,
    roi_size: Sequence[int],
    sw_batch_size: int = 4,
    overlap: float = 0.5,
    threshold: float = 0.5,
) -> float:
    """Валидация на полных 3D-объёмах через sliding_window_inference."""
    model.eval()
    dice_scores = []

    for batch in val_loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        logits = sliding_window_inference(
            inputs=images,
            roi_size=tuple(int(x) for x in roi_size),
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
        )
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).cpu().numpy()
        gts = (labels >= 0.5).cpu().numpy()

        for b in range(preds.shape[0]):
            dice_scores.append(compute_dice(preds[b, 0], gts[b, 0]))

    return float(np.mean(dice_scores)) if dice_scores else 0.0


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    infer_cfg = cfg.get("inference", {})

    seed = int(data_cfg.get("seed", 42))
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device} | Режим: {args.mode}")

    data_dir = Path(args.data_dir) if args.data_dir else (base_dir / data_cfg.get("data_dir", "data"))
    patients = discover_patients(
        data_dir,
        image_pattern=data_cfg.get("image_pattern", "*FLAIR*.nrrd"),
        mask_pattern=data_cfg.get("mask_pattern", "*seg*.nrrd"),
        require_mask=True,
    )
    if not patients:
        raise FileNotFoundError(f"В папке '{data_dir}' не найдены пары FLAIR + маска (.nrrd).")

    patch_size: Tuple[int, int, int] = tuple(int(x) for x in train_cfg.get("patch_size", [96, 96, 32]))
    roi_size: Tuple[int, int, int] = tuple(int(x) for x in infer_cfg.get("roi_size", patch_size))
    sw_batch_size = int(infer_cfg.get("sw_batch_size", 4))
    overlap = float(infer_cfg.get("overlap", 0.5))
    threshold = float(infer_cfg.get("threshold", 0.5))

    if args.mode == "sanity":
        # Overfit check на 1 пациенте: сбалансированные positive + hard-negative патчи
        train_files = [patients[0]] * 6
        val_files = [patients[0]]
        epochs = int(args.epochs or train_cfg.get("sanity_epochs", 30))
        val_interval = max(1, epochs // 3)
        augment = False
        pos_samples = 2
        neg_samples = 2
        samples_per_volume = 4
        batch_size = 1
        lr = float(args.lr or 5e-3)
        print(f"Sanity-check пациент: {patients[0]['patient_id']} ({epochs} эпох, {len(train_files)} шагов/эпоху)")
    else:
        val_split = float(data_cfg.get("val_split", 0.2))
        train_files, val_files = split_dataset(patients, val_split=val_split, seed=seed)
        epochs = int(args.epochs or train_cfg.get("epochs", 100))
        val_interval = int(train_cfg.get("val_interval", 5))
        augment = True
        pos_samples = int(train_cfg.get("pos_samples", 2))
        neg_samples = int(train_cfg.get("neg_samples", 1))
        samples_per_volume = int(train_cfg.get("samples_per_volume", 4))
        batch_size = int(train_cfg.get("batch_size", 2))
        lr = float(args.lr or train_cfg.get("lr", 1e-3))
        print(f"Найдено пациентов: {len(patients)} (train={len(train_files)}, val={len(val_files)})")

    train_loader, val_loader = create_dataloaders(
        train_files=train_files,
        val_files=val_files,
        patch_size=patch_size,
        samples_per_volume=samples_per_volume,
        pos_samples=pos_samples,
        neg_samples=neg_samples,
        batch_size=batch_size,
        num_workers=int(train_cfg.get("num_workers", 0)),
        augment=augment,
    )

    model = build_unet(model_cfg).to(device)
    loss_fn = DiceCELoss(sigmoid=True, batch=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = Path(args.output_dir) if args.output_dir else (base_dir / train_cfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = ckpt_dir / train_cfg.get("best_model_name", "best_model.pth")

    best_val_dice = -1.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        steps = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = epoch_loss / max(1, steps)
        cur_lr = scheduler.get_last_lr()[0]

        should_validate = (epoch % val_interval == 0) or (epoch == epochs)
        if should_validate:
            val_dice = evaluate_full_volumes(
                model=model,
                val_loader=val_loader,
                device=device,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                overlap=overlap,
                threshold=threshold,
            )
            saved_flag = ""
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_dice": best_val_dice,
                        "model_cfg": model_cfg,
                        "patch_size": list(patch_size),
                    },
                    best_model_path,
                )
                saved_flag = " [BEST SAVED]"
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | loss={avg_loss:.4f} | "
                f"val_dice={val_dice:.4f} | lr={cur_lr:.2e}{saved_flag}",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | loss={avg_loss:.4f} | lr={cur_lr:.2e}",
                flush=True,
            )

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"Обучение завершено за {elapsed:.1f} с | Лучший val_dice: {best_val_dice:.4f}")
    print(f"Лучшие веса сохранены в: {best_model_path}")


if __name__ == "__main__":
    main()
