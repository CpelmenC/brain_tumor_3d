"""3D HTML-визуализация (Plotly) и 2D-монтаж срезов (Matplotlib) для опухолей мозга."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from scipy import ndimage

from src.postprocess import compute_dice


def build_head_mask(volume: np.ndarray) -> np.ndarray:
    """Строит 3D-маску головы/мозга с единым порогом и морфологическим сглаживанием."""
    vol = volume.astype(np.float32)
    nonzero = vol[vol > 0]
    if nonzero.size == 0:
        return np.zeros_like(vol, dtype=np.float32)

    # Единый порог по всему объёму для отсечения фонового шума воздуха
    thresh = max(float(np.percentile(nonzero, 10)), float(vol.max()) * 0.05)
    mask = vol > thresh

    # Морфологическая очистка + заполнение внутренних полостей
    mask = ndimage.binary_opening(mask, iterations=1)
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)

    # Оставляем крупнейшую связную компоненту (голову)
    labeled, num_features = ndimage.label(mask)
    if num_features > 0:
        sizes = ndimage.sum(mask, labeled, range(1, num_features + 1))
        mask = labeled == (int(np.argmax(sizes)) + 1)

    # Лёгкое 3D-сглаживание для аккуратной изоповерхности
    smooth = ndimage.gaussian_filter(mask.astype(np.float32), sigma=(1.2, 1.2, 0.8))
    return smooth


def _make_isosurface_trace(
    field: np.ndarray,
    spacing: Sequence[float],
    name: str,
    color: str,
    opacity: float,
    isomin: float = 0.5,
    isomax: float = 1.0,
    stride: Tuple[int, int, int] = (1, 1, 1),
    origin_idx: Tuple[int, int, int] = (0, 0, 0),
    visible: bool = True,
) -> go.Isosurface:
    """Создаёт слой go.Isosurface в реальных миллиметровых координатах."""
    sx, sy, sz = stride
    ox, oy, oz = origin_idx
    dx, dy, dz = float(spacing[0]), float(spacing[1]), float(spacing[2])

    sub = field[::sx, ::sy, ::sz]
    nx, ny, nz = sub.shape
    xs = (ox + np.arange(nx) * sx) * dx
    ys = (oy + np.arange(ny) * sy) * dy
    zs = (oz + np.arange(nz) * sz) * dz

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    return go.Isosurface(
        x=gx.ravel(),
        y=gy.ravel(),
        z=gz.ravel(),
        value=sub.ravel(),
        isomin=isomin,
        isomax=isomax,
        surface_count=1,
        opacity=opacity,
        colorscale=[[0.0, color], [1.0, color]],
        showscale=False,
        caps=dict(x_show=False, y_show=False, z_show=False),
        name=name,
        showlegend=True,
        visible=visible,
    )


def _crop_mask_for_isosurface(
    mask: np.ndarray,
    margin: int = 3,
    smooth_sigma: Tuple[float, float, float] = (0.6, 0.6, 0.4),
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Вырезает ограничивающий параллелепипед вокруг маски с отступом для быстрого 3D-рендера."""
    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return np.zeros((1, 1, 1), dtype=np.float32), (0, 0, 0)

    mins = np.maximum(coords.min(axis=0) - margin, 0)
    maxs = np.minimum(coords.max(axis=0) + margin + 1, np.array(mask.shape))
    crop = mask[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]].astype(np.float32)

    # Обнуляем границу, чтобы изоповерхность была замкнутой
    padded = np.pad(crop, pad_width=1, mode="constant", constant_values=0.0)
    smooth = ndimage.gaussian_filter(padded, sigma=smooth_sigma)
    origin = (int(mins[0]) - 1, int(mins[1]) - 1, int(mins[2]) - 1)
    return smooth, origin


def save_3d_html(
    volume: np.ndarray,
    spacing: Sequence[float],
    output_path: str | Path,
    pred_mask: Optional[np.ndarray] = None,
    gt_mask: Optional[np.ndarray] = None,
    title: str = "3D-визуализация опухоли мозга (FLAIR)",
    head_color: str = "#8a95a5",
    head_opacity: float = 0.2,
    pred_color: str = "#e74c3c",
    pred_opacity: float = 0.9,
    gt_color: str = "#2ecc71",
    gt_opacity: float = 0.7,
) -> Path:
    """Сохраняет интерактивную 3D-сцену Plotly в HTML в реальных миллиметрах."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    traces = []
    trace_roles = []

    # 1. Полупрозрачный контур головы/мозга (с прореживанием для лёгкого HTML)
    head_field = build_head_mask(volume)
    h, w, d = head_field.shape
    stride_xy = max(1, int(round(max(h, w) / 64)))
    stride_z = max(1, int(round(d / 32)))
    if np.any(head_field >= 0.5):
        traces.append(
            _make_isosurface_trace(
                field=head_field,
                spacing=spacing,
                name="Голова / мозг",
                color=head_color,
                opacity=head_opacity,
                isomin=0.5,
                isomax=1.0,
                stride=(stride_xy, stride_xy, stride_z),
            )
        )
        trace_roles.append("head")

    # 2. Предсказание модели (красный)
    has_pred = pred_mask is not None and np.any(pred_mask > 0)
    if has_pred:
        pred_crop, pred_origin = _crop_mask_for_isosurface(pred_mask)
        pred_stride_xy = max(1, int(np.ceil(max(pred_crop.shape[0], pred_crop.shape[1]) / 80)))
        traces.append(
            _make_isosurface_trace(
                field=pred_crop,
                spacing=spacing,
                name="Предсказание (красный)",
                color=pred_color,
                opacity=pred_opacity,
                isomin=0.45,
                isomax=1.0,
                stride=(pred_stride_xy, pred_stride_xy, 1),
                origin_idx=pred_origin,
            )
        )
        trace_roles.append("pred")

    # 3. Разметка врача (зелёный)
    has_gt = gt_mask is not None and np.any(gt_mask > 0)
    if has_gt:
        gt_crop, gt_origin = _crop_mask_for_isosurface(gt_mask)
        gt_stride_xy = max(1, int(np.ceil(max(gt_crop.shape[0], gt_crop.shape[1]) / 80)))
        traces.append(
            _make_isosurface_trace(
                field=gt_crop,
                spacing=spacing,
                name="Разметка врача (зелёный)",
                color=gt_color,
                opacity=gt_opacity,
                isomin=0.45,
                isomax=1.0,
                stride=(gt_stride_xy, gt_stride_xy, 1),
                origin_idx=gt_origin,
            )
        )
        trace_roles.append("gt")

    fig = go.Figure(data=traces)

    # Кнопки переключения слоёв, если присутствуют и предсказание, и эталон
    updatemenus = []
    if has_pred and has_gt:
        buttons = [
            dict(
                label="Оба слоя (Pred + GT)",
                method="update",
                args=[{"visible": [True for _ in trace_roles]}],
            ),
            dict(
                label="Предсказание (красный)",
                method="update",
                args=[{"visible": [r in ("head", "pred") for r in trace_roles]}],
            ),
            dict(
                label="Разметка врача (зелёный)",
                method="update",
                args=[{"visible": [r in ("head", "gt") for r in trace_roles]}],
            ),
            dict(
                label="Только голова",
                method="update",
                args=[{"visible": [r == "head" for r in trace_roles]}],
            ),
        ]
        updatemenus = [
            dict(
                type="buttons",
                direction="right",
                x=0.5,
                xanchor="center",
                y=1.08,
                yanchor="top",
                buttons=buttons,
            )
        ]

    fig.update_layout(
        title=dict(text=title, x=0.5),
        scene=dict(
            aspectmode="data",
            xaxis_title="X (мм)",
            yaxis_title="Y (мм)",
            zaxis_title="Z (мм)",
            bgcolor="#0f1419",
        ),
        paper_bgcolor="#0f1419",
        font=dict(color="#ecf0f1"),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(15,20,25,0.7)"),
        updatemenus=updatemenus,
        margin=dict(l=0, r=0, t=70, b=0),
    )

    fig.write_html(str(out_path), include_plotlyjs="cdn")
    return out_path


def save_2d_montage(
    volume: np.ndarray,
    spacing: Sequence[float],
    output_path: str | Path,
    pred_mask: Optional[np.ndarray] = None,
    gt_mask: Optional[np.ndarray] = None,
    max_slices: int = 16,
    title: str = "2D-монтаж срезов: Ground Truth (зелёный) vs Prediction (красный)",
) -> Path:
    """Сохраняет 2D-монтаж срезов с опухолью, контурами GT/Pred, Z-координатой и локальным Dice."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dz = float(spacing[2])
    num_slices = volume.shape[2]

    union_mask = np.zeros_like(volume, dtype=bool)
    if gt_mask is not None:
        union_mask |= gt_mask > 0
    if pred_mask is not None:
        union_mask |= pred_mask > 0

    tumor_z = [z for z in range(num_slices) if np.any(union_mask[:, :, z])]
    if not tumor_z:
        # Если масок нет или опухоль не найдена — берём центральные срезы
        tumor_z = np.linspace(0, num_slices - 1, min(max_slices, num_slices), dtype=int).tolist()
    elif len(tumor_z) > max_slices:
        idx = np.linspace(0, len(tumor_z) - 1, max_slices, dtype=int)
        tumor_z = [tumor_z[i] for i in idx]

    n = len(tumor_z)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))

    # Нормализация интенсивности для контрастного отображения FLAIR
    vol = volume.astype(np.float32)
    nonzero = vol[vol > 0]
    if nonzero.size > 0:
        vmin = float(np.percentile(nonzero, 1))
        vmax = float(np.percentile(nonzero, 99.5))
    else:
        vmin, vmax = float(vol.min()), float(vol.max()) + 1e-6

    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.0 * rows), facecolor="#111111")
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_idx, z in enumerate(tumor_z):
        ax = axes_arr[ax_idx]
        slc = np.rot90(vol[:, :, z])
        ax.imshow(slc, cmap="gray", vmin=vmin, vmax=vmax)

        gt_slc = np.rot90((gt_mask[:, :, z] > 0).astype(np.uint8)) if gt_mask is not None else None
        pred_slc = np.rot90((pred_mask[:, :, z] > 0).astype(np.uint8)) if pred_mask is not None else None

        if gt_slc is not None and np.any(gt_slc):
            ax.contour(gt_slc, levels=[0.5], colors=["#2ecc71"], linewidths=1.6)
        if pred_slc is not None and np.any(pred_slc):
            ax.contour(pred_slc, levels=[0.5], colors=["#e74c3c"], linewidths=1.4, linestyles="--")

        z_mm = z * dz
        if gt_slc is not None and pred_slc is not None:
            local_dice = compute_dice(pred_slc, gt_slc)
            subtitle = f"Z={z_mm:.1f} мм (срез {z}) | Dice={local_dice:.3f}"
        else:
            subtitle = f"Z={z_mm:.1f} мм (срез {z})"

        ax.set_title(subtitle, color="white", fontsize=9, pad=4)
        ax.axis("off")

    for ax_idx in range(n, len(axes_arr)):
        axes_arr[ax_idx].axis("off")

    fig.suptitle(title, color="white", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(str(out_path), dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
