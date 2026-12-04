"""Загрузка медицинских 3D-данных (.nrrd), Z-score нормализация, кропы и аугментации."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import nrrd
import numpy as np
from monai.data import CacheDataset, DataLoader, Dataset
from monai.transforms import (
    Compose,
    EnsureTyped,
    MapTransform,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotated,
    SpatialPadd,
)


def extract_spacing(header: Mapping[str, Any]) -> Tuple[float, float, float]:
    """Извлекает физический шаг вокселя (dx, dy, dz) в мм из заголовка NRRD."""
    space_dirs = header.get("space directions")
    if space_dirs is not None:
        arr = np.asarray(space_dirs, dtype=np.float64)
        spacings: List[float] = []
        for row in arr:
            if np.all(np.isfinite(row)):
                spacings.append(float(np.linalg.norm(row)))
        if len(spacings) >= 3:
            return (spacings[0], spacings[1], spacings[2])

    raw_spacings = header.get("spacings")
    if raw_spacings is not None:
        valid = [float(s) for s in raw_spacings if np.isfinite(s)]
        if len(valid) >= 3:
            return (valid[0], valid[1], valid[2])

    return (1.0, 1.0, 1.0)


def load_nrrd(path: str | Path) -> Tuple[np.ndarray, Dict[str, Any], Tuple[float, float, float]]:
    """Читает .nrrd файл и возвращает (3D-массив, заголовок, spacing)."""
    data, header = nrrd.read(str(path))
    header_dict = dict(header)
    spacing = extract_spacing(header_dict)

    # Если из 3D Slicer экспортирован 4D labelmap (C, H, W, D) — сводим в 3D
    if data.ndim == 4:
        data = np.any(data > 0, axis=0).astype(np.uint8)

    return data, header_dict, spacing


def align_mask_to_reference(
    mask: np.ndarray,
    mask_header: Mapping[str, Any],
    ref_shape: Sequence[int],
    ref_header: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Выравнивает обрезанную маску из 3D Slicer (по offset/origin) на сетку эталонного объёма."""
    target_shape = tuple(int(x) for x in ref_shape)
    if mask.shape == target_shape:
        return (mask > 0).astype(np.uint8)

    offset = None
    raw_offset = mask_header.get("Segmentation_ReferenceImageExtentOffset")
    if raw_offset is not None:
        parts = [int(float(v)) for v in str(raw_offset).split()]
        if len(parts) == 3:
            offset = tuple(parts)

    if offset is None and ref_header is not None:
        ref_origin = ref_header.get("space origin")
        mask_origin = mask_header.get("space origin")
        ref_dirs = ref_header.get("space directions")
        if ref_origin is not None and mask_origin is not None and ref_dirs is not None:
            dirs = np.asarray(ref_dirs, dtype=np.float64)
            if dirs.shape == (3, 3):
                delta = np.asarray(mask_origin, dtype=np.float64) - np.asarray(ref_origin, dtype=np.float64)
                ijk = np.rint(np.linalg.solve(dirs.T, delta)).astype(int)
                offset = (int(ijk[0]), int(ijk[1]), int(ijk[2]))

    if offset is None:
        raise ValueError(
            f"Форма маски {mask.shape} не совпадает с объёмом {target_shape}, "
            "а смещение (ReferenceImageExtentOffset / space origin) не найдено."
        )

    aligned = np.zeros(target_shape, dtype=np.uint8)
    ox, oy, oz = offset
    sx, sy, sz = mask.shape

    src_x0, dst_x0 = max(0, -ox), max(0, ox)
    src_y0, dst_y0 = max(0, -oy), max(0, oy)
    src_z0, dst_z0 = max(0, -oz), max(0, oz)

    nx = min(sx - src_x0, target_shape[0] - dst_x0)
    ny = min(sy - src_y0, target_shape[1] - dst_y0)
    nz = min(sz - src_z0, target_shape[2] - dst_z0)

    if nx > 0 and ny > 0 and nz > 0:
        aligned[dst_x0:dst_x0 + nx, dst_y0:dst_y0 + ny, dst_z0:dst_z0 + nz] = (
            mask[src_x0:src_x0 + nx, src_y0:src_y0 + ny, src_z0:src_z0 + nz] > 0
        ).astype(np.uint8)
    return aligned


def zscore_normalize_nonzero(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score нормализация интенсивности строго по ненулевым вокселям."""
    vol = volume.astype(np.float32, copy=True)
    nonzero_mask = vol > 0
    if not np.any(nonzero_mask):
        return vol
    vals = vol[nonzero_mask]
    mean = float(vals.mean())
    std = float(vals.std())
    vol[nonzero_mask] = (vals - mean) / (std + eps)
    vol[~nonzero_mask] = 0.0
    return vol


def _find_matching_file(folder: Path, pattern: str, exclude_substr: str = "preview") -> Optional[Path]:
    """Ищет подходящий .nrrd файл в папке пациента, избегая preview-масок."""
    candidates = sorted(folder.glob(pattern))
    if not candidates:
        return None
    filtered = [p for p in candidates if exclude_substr.lower() not in p.name.lower()]
    return filtered[0] if filtered else candidates[0]


def discover_patients(
    data_dir: str | Path,
    image_pattern: str = "*FLAIR*.nrrd",
    mask_pattern: str = "*seg*.nrrd",
    require_mask: bool = True,
) -> List[Dict[str, Any]]:
    """Находит пары (FLAIR, маска) в корневой папке датасета или в папке одного пациента."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Папка с данными не найдена: {root}")

    records: List[Dict[str, Any]] = []

    def _try_collect(folder: Path) -> Optional[Dict[str, Any]]:
        img_path = _find_matching_file(folder, image_pattern)
        mask_path = _find_matching_file(folder, mask_pattern)
        if img_path is None:
            return None
        if require_mask and mask_path is None:
            return None
        item: Dict[str, Any] = {
            "patient_id": folder.name,
            "image": str(img_path),
        }
        if mask_path is not None:
            item["label"] = str(mask_path)
        return item

    # Случай 1: передана напрямую папка одного пациента
    direct = _try_collect(root)
    if direct is not None:
        records.append(direct)
        return records

    # Случай 2: корневая папка с подпапками пациентов
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            rec = _try_collect(sub)
            if rec is not None:
                records.append(rec)

    return records


def split_dataset(
    patients: Sequence[Dict[str, Any]],
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Делит список пациентов на train/val (по умолчанию 80/20)."""
    items = list(patients)
    if len(items) == 0:
        raise ValueError("Список пациентов пуст.")
    if len(items) == 1:
        return items, items

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(items))
    n_val = max(1, int(round(len(items) * val_split)))
    if n_val >= len(items):
        n_val = 1

    val_idx = set(indices[:n_val].tolist())
    train_items = [items[i] for i in range(len(items)) if i not in val_idx]
    val_items = [items[i] for i in range(len(items)) if i in val_idx]
    return train_items, val_items


class LoadNrrdd(MapTransform):
    """MONAI MapTransform для чтения 3D .nrrd и приведения к формату (C, H, W, D)."""

    def __init__(self, keys: Sequence[str], allow_missing_keys: bool = False) -> None:
        super().__init__(keys, allow_missing_keys=allow_missing_keys)

    def __call__(self, data: Mapping[str, Any]) -> Dict[str, Any]:
        d = dict(data)
        for key in self.key_iterator(d):
            vol, header, spacing = load_nrrd(d[key])
            if key == "label":
                arr = (vol > 0).astype(np.float32)[None, ...]
            else:
                arr = vol.astype(np.float32)[None, ...]
                d["spacing"] = np.asarray(spacing, dtype=np.float32)
                d["orig_shape"] = np.asarray(vol.shape, dtype=np.int64)
            d[key] = arr
        return d


def get_train_transforms(
    patch_size: Sequence[int] = (96, 96, 32),
    samples_per_volume: int = 4,
    pos_samples: int = 2,
    neg_samples: int = 1,
    augment: bool = True,
) -> Compose:
    """Трансформации для обучения: чтение NRRD, Z-score по ненулевым, паддинг, кропы и 3D-аугментации."""
    roi = tuple(int(x) for x in patch_size)
    ops: List[Any] = [
        LoadNrrdd(keys=["image", "label"]),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        SpatialPadd(keys=["image", "label"], spatial_size=roi, mode="constant"),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=roi,
            pos=pos_samples,
            neg=neg_samples,
            num_samples=samples_per_volume,
            image_key="image",
            image_threshold=0.2,
        ),
    ]
    if augment:
        ops.extend(
            [
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                RandRotated(
                    keys=["image", "label"],
                    range_x=0.15,
                    range_y=0.15,
                    range_z=0.15,
                    prob=0.3,
                    mode=("bilinear", "nearest"),
                    padding_mode="zeros",
                ),
            ]
        )
    ops.append(EnsureTyped(keys=["image", "label"]))
    return Compose(ops)


def get_val_transforms(patch_size: Sequence[int] = (96, 96, 32)) -> Compose:
    """Трансформации для валидации на полном 3D-объёме."""
    roi = tuple(int(x) for x in patch_size)
    return Compose(
        [
            LoadNrrdd(keys=["image", "label"]),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            SpatialPadd(keys=["image", "label"], spatial_size=roi, mode="constant"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )


def get_infer_transforms(patch_size: Sequence[int] = (96, 96, 32)) -> Compose:
    """Трансформации для инференса на новом пациенте (без обязательной маски)."""
    roi = tuple(int(x) for x in patch_size)
    return Compose(
        [
            LoadNrrdd(keys=["image"]),
            NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
            SpatialPadd(keys=["image"], spatial_size=roi, mode="constant"),
            EnsureTyped(keys=["image"]),
        ]
    )


def create_dataloaders(
    train_files: Sequence[Dict[str, Any]],
    val_files: Sequence[Dict[str, Any]],
    patch_size: Sequence[int] = (96, 96, 32),
    samples_per_volume: int = 4,
    pos_samples: int = 2,
    neg_samples: int = 1,
    batch_size: int = 2,
    num_workers: int = 0,
    augment: bool = True,
    use_cache: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Создаёт train и val DataLoader'ы MONAI (с кешированием детерминированных шагов в RAM)."""
    train_tf = get_train_transforms(
        patch_size=patch_size,
        samples_per_volume=samples_per_volume,
        pos_samples=pos_samples,
        neg_samples=neg_samples,
        augment=augment,
    )
    val_tf = get_val_transforms(patch_size=patch_size)

    if use_cache:
        train_ds = CacheDataset(data=list(train_files), transform=train_tf, cache_rate=1.0, progress=False)
        val_ds = CacheDataset(data=list(val_files), transform=val_tf, cache_rate=1.0, progress=False)
    else:
        train_ds = Dataset(data=list(train_files), transform=train_tf)
        val_ds = Dataset(data=list(val_files), transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(1, len(train_files))),
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader
