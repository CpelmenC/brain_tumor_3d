"""3D U-Net модель на базе MONAI для бинарной сегментации опухолей мозга."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from monai.networks.nets import UNet


def build_unet(model_cfg: Mapping[str, Any] | None = None) -> UNet:
    """Создаёт 3D U-Net с параметрами по умолчанию или из config.yaml."""
    cfg = model_cfg or {}
    spatial_dims: int = int(cfg.get("spatial_dims", 3))
    in_channels: int = int(cfg.get("in_channels", 1))
    out_channels: int = int(cfg.get("out_channels", 1))
    channels: Sequence[int] = tuple(int(c) for c in cfg.get("channels", (16, 32, 64, 128, 256)))
    strides: Sequence[int] = tuple(int(s) for s in cfg.get("strides", (2, 2, 2, 2)))
    num_res_units: int = int(cfg.get("num_res_units", 2))
    norm: str = str(cfg.get("norm", "BATCH"))

    return UNet(
        spatial_dims=spatial_dims,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=channels,
        strides=strides,
        num_res_units=num_res_units,
        norm=norm,
    )
