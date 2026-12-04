"""Инференс 3D U-Net на новом пациенте через sliding_window_inference + постобработка и визуализация."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import yaml
from monai.inferers import sliding_window_inference

from src.dataset import align_mask_to_reference, discover_patients, load_nrrd, zscore_normalize_nonzero
from src.model import build_unet
from src.postprocess import (
    compute_dice,
    compute_volume_cm3,
    postprocess_prediction,
    save_mask_nrrd,
)
from src.visualize import save_2d_montage, save_3d_html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3D-инференс опухоли мозга на FLAIR .nrrd")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Путь к config.yaml")
    parser.add_argument("--image", type=str, default=None, help="Путь к FLAIR .nrrd пациента")
    parser.add_argument("--mask", type=str, default=None, help="Опциональный путь к Ground Truth .nrrd")
    parser.add_argument("--patient-dir", type=str, default=None, help="Папка пациента с .nrrd файлами")
    parser.add_argument("--weights", type=str, default=None, help="Путь к весам best_model.pth")
    parser.add_argument("--output-dir", type=str, default=None, help="Папка для сохранения результатов")
    parser.add_argument("--threshold", type=float, default=None, help="Порог бинаризации (по умолч. 0.5)")
    parser.add_argument("--min-voxels", type=int, default=None, help="Мин. размер кластера в вокселях (по умолч. 150)")
    parser.add_argument("--no-nrrd", action="store_true", help="Не сохранять предсказанную маску в .nrrd")
    return parser.parse_args()


def pad_to_min_size(
    volume: np.ndarray,
    min_size: Tuple[int, int, int],
) -> Tuple[np.ndarray, Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]]:
    """Дополняет 3D-массив нулями, если какая-либо ось меньше roi_size."""
    pads = []
    for dim_size, target in zip(volume.shape, min_size):
        diff = max(0, target - dim_size)
        pad_before = diff // 2
        pad_after = diff - pad_before
        pads.append((pad_before, pad_after))
    pad_tuple = (pads[0], pads[1], pads[2])
    if any(a > 0 or b > 0 for a, b in pad_tuple):
        padded = np.pad(volume, pad_width=pad_tuple, mode="constant", constant_values=0.0)
        return padded, pad_tuple
    return volume, pad_tuple


def unpad_volume(
    volume: np.ndarray,
    pad_tuple: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
) -> np.ndarray:
    """Возвращает 3D-массив к исходному размеру после паддинга."""
    slices = []
    for dim_size, (before, after) in zip(volume.shape, pad_tuple):
        end = dim_size - after if after > 0 else dim_size
        slices.append(slice(before, end))
    return volume[slices[0], slices[1], slices[2]]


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
    vis_cfg = cfg.get("visualization", {})

    # Определяем входные файлы пациента
    image_path: Path
    mask_path: Path | None = Path(args.mask) if args.mask else None

    if args.image:
        image_path = Path(args.image)
        patient_id = image_path.parent.name
    else:
        search_dir = Path(args.patient_dir) if args.patient_dir else (base_dir / data_cfg.get("data_dir", "data"))
        patients = discover_patients(
            search_dir,
            image_pattern=data_cfg.get("image_pattern", "*FLAIR*.nrrd"),
            mask_pattern=data_cfg.get("mask_pattern", "*seg*.nrrd"),
            require_mask=False,
        )
        if not patients:
            raise FileNotFoundError(f"Не найден FLAIR .nrrd в '{search_dir}'.")
        patient = patients[0]
        patient_id = patient["patient_id"]
        image_path = Path(patient["image"])
        if mask_path is None and "label" in patient:
            mask_path = Path(patient["label"])

    weights_path = (
        Path(args.weights)
        if args.weights
        else (base_dir / train_cfg.get("checkpoint_dir", "checkpoints") / train_cfg.get("best_model_name", "best_model.pth"))
    )
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Файл весов не найден: {weights_path}. Сначала запустите train.py."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    ckpt_model_cfg = ckpt.get("model_cfg", model_cfg) if isinstance(ckpt, dict) else model_cfg

    model = build_unet(ckpt_model_cfg).to(device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    # Чтение и нормализация FLAIR
    raw_vol, img_hdr, spacing = load_nrrd(image_path)
    norm_vol = zscore_normalize_nonzero(raw_vol)

    roi_size: Tuple[int, int, int] = tuple(int(x) for x in infer_cfg.get("roi_size", [96, 96, 32]))
    sw_batch_size = int(infer_cfg.get("sw_batch_size", 4))
    overlap = float(infer_cfg.get("overlap", 0.5))
    threshold = float(args.threshold if args.threshold is not None else infer_cfg.get("threshold", 0.5))
    min_voxels = int(args.min_voxels if args.min_voxels is not None else infer_cfg.get("min_voxels", 150))

    padded_vol, pad_tuple = pad_to_min_size(norm_vol, roi_size)
    input_tensor = torch.from_numpy(padded_vol[None, None, ...]).float().to(device)

    with torch.no_grad():
        logits_padded = sliding_window_inference(
            inputs=input_tensor,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            predictor=model,
            overlap=overlap,
        )
    logits = unpad_volume(logits_padded[0, 0].cpu().numpy(), pad_tuple)

    # Постобработка: sigmoid -> порог -> удаление мелких кластеров (< 150 вокселей)
    pred_mask, _, cluster_stats = postprocess_prediction(
        logits,
        threshold=threshold,
        min_voxels=min_voxels,
        apply_sigmoid=True,
    )
    pred_vol_cm3 = compute_volume_cm3(pred_mask, spacing)

    gt_mask = None
    dice_score = None
    gt_vol_cm3 = None
    if mask_path is not None and mask_path.exists():
        gt_raw, gt_hdr, _ = load_nrrd(mask_path)
        gt_mask = align_mask_to_reference(gt_raw, gt_hdr, raw_vol.shape, img_hdr)
        dice_score = compute_dice(pred_mask, gt_mask)
        gt_vol_cm3 = compute_volume_cm3(gt_mask, spacing)

    print("=" * 60)
    print(f"Пациент:                 {patient_id}")
    print(f"Входной FLAIR:           {image_path}")
    print(f"Веса модели:             {weights_path}")
    print(f"Порог / min_voxels:      {threshold} / {min_voxels}")
    print(
        f"Кластеры (до -> после):  {cluster_stats['clusters_before']} -> {cluster_stats['clusters_after']} "
        f"(воксели: {cluster_stats['voxels_before']} -> {cluster_stats['voxels_after']})"
    )
    print(f"Объём (предсказание):    {pred_vol_cm3:.3f} см³")
    if dice_score is not None and gt_vol_cm3 is not None:
        print(f"Объём (разметка врача):  {gt_vol_cm3:.3f} см³")
        print(f"Dice Score:              {dice_score:.4f}")
    print("=" * 60)

    out_dir = Path(args.output_dir) if args.output_dir else (base_dir / "outputs" / patient_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Экспорт предсказанной маски в .nrrd для 3D Slicer
    if not args.no_nrrd:
        nrrd_out = save_mask_nrrd(pred_mask, out_dir / "prediction_seg.nrrd", reference_header=img_hdr)
        print(f"Маска .nrrd сохранена:   {nrrd_out}")

    # 2. Интерактивная 3D HTML-сцена
    title_3d = f"3D-сегментация ({patient_id}) | Pred: {pred_vol_cm3:.2f} см³"
    if dice_score is not None:
        title_3d += f" | Dice: {dice_score:.3f}"
    html_out = save_3d_html(
        volume=raw_vol,
        spacing=spacing,
        output_path=out_dir / "model_3d.html",
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        title=title_3d,
        head_color=vis_cfg.get("head_color", "#8a95a5"),
        head_opacity=float(vis_cfg.get("head_opacity", 0.2)),
        pred_color=vis_cfg.get("pred_color", "#e74c3c"),
        pred_opacity=float(vis_cfg.get("pred_opacity", 0.9)),
        gt_color=vis_cfg.get("gt_color", "#2ecc71"),
        gt_opacity=float(vis_cfg.get("gt_opacity", 0.7)),
    )
    print(f"3D HTML сохранён:        {html_out}")

    # 3. 2D-монтаж срезов
    montage_title = f"Сравнение срезов ({patient_id}) | GT (зелёный) vs Pred (красный)"
    if dice_score is not None:
        montage_title += f" | Global Dice: {dice_score:.3f}"
    png_out = save_2d_montage(
        volume=raw_vol,
        spacing=spacing,
        output_path=out_dir / "slices_comparison.png",
        pred_mask=pred_mask,
        gt_mask=gt_mask,
        max_slices=int(vis_cfg.get("max_montage_slices", 16)),
        title=montage_title,
    )
    print(f"2D-монтаж сохранён:      {png_out}")


if __name__ == "__main__":
    main()
