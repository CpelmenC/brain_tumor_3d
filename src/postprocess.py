"""Постобработка 3D-предсказаний, метрики и экспорт масок в .nrrd."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import nrrd
import numpy as np
from scipy import ndimage

UNET_THRESH: float = 0.5
MIN_VOXELS: int = 150


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Численно устойчивая сигмоида для numpy-массива."""
    x_clipped = np.clip(x.astype(np.float32), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


def remove_small_clusters(
    mask: np.ndarray,
    min_voxels: int = MIN_VOXELS,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Удаляет 3D-связные кластеры объёмом строго меньше min_voxels."""
    binary = (mask > 0).astype(np.uint8)
    labeled, num_features = ndimage.label(binary)
    if num_features == 0:
        return binary, {
            "clusters_before": 0,
            "clusters_after": 0,
            "voxels_before": 0,
            "voxels_after": 0,
        }

    sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
    keep_labels = [idx + 1 for idx, size in enumerate(sizes) if size >= min_voxels]

    cleaned = np.isin(labeled, keep_labels).astype(np.uint8)
    stats = {
        "clusters_before": int(num_features),
        "clusters_after": int(len(keep_labels)),
        "voxels_before": int(binary.sum()),
        "voxels_after": int(cleaned.sum()),
    }
    return cleaned, stats


def postprocess_prediction(
    raw_output: np.ndarray,
    threshold: float = UNET_THRESH,
    min_voxels: int = MIN_VOXELS,
    apply_sigmoid: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Применяет sigmoid (опционально), бинаризацию и 3D-очистку мелких кластеров.

    Returns:
        cleaned_mask: очищенная бинарная маска (uint8, значения 0/1)
        prob_map: карта вероятностей (float32, диапазон [0, 1])
        stats: словарь со статистикой кластеров
    """
    prob_map = sigmoid(raw_output) if apply_sigmoid else raw_output.astype(np.float32)
    binary_mask = (prob_map >= threshold).astype(np.uint8)
    cleaned_mask, stats = remove_small_clusters(binary_mask, min_voxels=min_voxels)
    return cleaned_mask, prob_map, stats


def compute_volume_cm3(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Вычисляет физический объём опухоли в см³: (N * dx * dy * dz) / 1000."""
    dx, dy, dz = float(spacing[0]), float(spacing[1]), float(spacing[2])
    n_voxels = int(np.count_nonzero(mask > 0))
    return (n_voxels * dx * dy * dz) / 1000.0


def compute_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """Вычисляет бинарный коэффициент Dice между предсказанием и эталоном."""
    pred = (pred_mask > 0).astype(np.float32)
    gt = (gt_mask > 0).astype(np.float32)
    intersection = float(np.sum(pred * gt))
    denom = float(np.sum(pred) + np.sum(gt))
    if denom == 0.0:
        return 1.0
    return float((2.0 * intersection + eps) / (denom + eps))


def save_mask_nrrd(
    mask: np.ndarray,
    output_path: str | Path,
    reference_header: Mapping[str, Any] | None = None,
) -> Path:
    """Сохраняет бинарную 3D-маску в .nrrd с сохранением геометрии исходного заголовка."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, Any] = {}
    if reference_header is not None:
        for key in ("space", "space directions", "space origin", "kinds", "measurement frame"):
            if key in reference_header:
                header[key] = reference_header[key]
    header["encoding"] = "gzip"

    nrrd.write(str(out_path), (mask > 0).astype(np.uint8), header=header)
    return out_path
