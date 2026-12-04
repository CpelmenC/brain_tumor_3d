"""Скрипт быстрой проверки .nrrd данных и 3D-визуализации эталонной разметки."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from src.dataset import align_mask_to_reference, discover_patients, load_nrrd
from src.postprocess import compute_volume_cm3
from src.visualize import save_2d_montage, save_3d_html


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Проверка FLAIR .nrrd и эталонной маски разметки (.nrrd) + 3D HTML-рендер."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Путь к config.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Папка датасета или пациента")
    parser.add_argument("--image", type=str, default=None, help="Путь к FLAIR .nrrd")
    parser.add_argument("--mask", type=str, default=None, help="Путь к маске разметки .nrrd")
    parser.add_argument("--output-html", type=str, default="gt_3d.html", help="Путь для сохранения 3D HTML")
    parser.add_argument(
        "--output-montage",
        type=str,
        default=None,
        help="Опциональный путь для сохранения 2D-монтажа срезов эталонной маски (PNG)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    cfg = {}
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    data_cfg = cfg.get("data", {})
    vis_cfg = cfg.get("visualization", {})

    if args.image and args.mask:
        image_path = Path(args.image)
        mask_path = Path(args.mask)
        patient_id = image_path.parent.name
    else:
        data_dir = Path(args.data_dir) if args.data_dir else (base_dir / data_cfg.get("data_dir", "data"))
        patients = discover_patients(
            data_dir,
            image_pattern=data_cfg.get("image_pattern", "*FLAIR*.nrrd"),
            mask_pattern=data_cfg.get("mask_pattern", "*seg*.nrrd"),
            require_mask=True,
        )
        if not patients:
            raise FileNotFoundError(
                f"Не найдены пары FLAIR + маска в '{data_dir}'. "
                "Передайте --image и --mask явно или поместите файлы в папку data/<patient_id>/."
            )
        patient = patients[0]
        patient_id = patient["patient_id"]
        image_path = Path(patient["image"])
        mask_path = Path(patient["label"])

    img, img_hdr, img_spacing = load_nrrd(image_path)
    seg, seg_hdr, seg_spacing = load_nrrd(mask_path)

    orig_seg_shape = seg.shape
    binary_seg = align_mask_to_reference(seg, seg_hdr, img.shape, img_hdr)
    if orig_seg_shape != img.shape:
        print(f"[INFO] Маска {orig_seg_shape} выровнена на сетку FLAIR {img.shape} по заголовку 3D Slicer.")
    n_tumor_voxels = int(np.count_nonzero(binary_seg))
    volume_cm3 = compute_volume_cm3(binary_seg, img_spacing)

    nonzero = img[img > 0].astype(np.float32)
    z_slices_with_tumor = [z for z in range(binary_seg.shape[2]) if np.any(binary_seg[:, :, z])]
    z_range_str = (
        f"{min(z_slices_with_tumor)}..{max(z_slices_with_tumor)} (всего {len(z_slices_with_tumor)} срезов)"
        if z_slices_with_tumor
        else "опухоль не найдена"
    )

    print("=" * 60)
    print(f"Пациент:              {patient_id}")
    print(f"FLAIR файл:           {image_path}")
    print(f"Маска файл:           {mask_path}")
    print(f"Форма объёма (H,W,D): {img.shape} (dtype={img.dtype})")
    print(f"Ориентация (space):   {img_hdr.get('space', 'unknown')}")
    print(f"Spacing (мм):         ({img_spacing[0]:.4f}, {img_spacing[1]:.4f}, {img_spacing[2]:.4f})")
    print(f"Spacing маски (мм):   ({seg_spacing[0]:.4f}, {seg_spacing[1]:.4f}, {seg_spacing[2]:.4f})")
    print(
        f"Интенсивность FLAIR:  min={img.min()}, max={img.max()}, "
        f"nonzero mean={nonzero.mean():.2f}, std={nonzero.std():.2f}"
    )
    print(f"Уникальные метки:     {np.unique(seg).tolist()}")
    print(f"Вокселей опухоли:     {n_tumor_voxels}")
    print(f"Срезы с опухолью (Z): {z_range_str}")
    print(f"Объём опухоли:        {volume_cm3:.3f} см³")
    print("=" * 60)

    out_html = Path(args.output_html)
    if not out_html.is_absolute():
        out_html = base_dir / out_html

    saved_html = save_3d_html(
        volume=img,
        spacing=img_spacing,
        output_path=out_html,
        pred_mask=None,
        gt_mask=binary_seg,
        title=f"Эталонная разметка ({patient_id}) | Объём: {volume_cm3:.2f} см³",
        head_color=vis_cfg.get("head_color", "#8a95a5"),
        head_opacity=float(vis_cfg.get("head_opacity", 0.2)),
        gt_color=vis_cfg.get("gt_color", "#2ecc71"),
        gt_opacity=0.9,
    )
    print(f"3D-визуализация сохранена: {saved_html}")

    if args.output_montage:
        out_png = Path(args.output_montage)
        if not out_png.is_absolute():
            out_png = base_dir / out_png
        saved_png = save_2d_montage(
            volume=img,
            spacing=img_spacing,
            output_path=out_png,
            pred_mask=None,
            gt_mask=binary_seg,
            max_slices=int(vis_cfg.get("max_montage_slices", 16)),
            title=f"Эталонная разметка ({patient_id}) | Объём: {volume_cm3:.2f} см³",
        )
        print(f"2D-монтаж сохранён:        {saved_png}")


if __name__ == "__main__":
    main()
