# 3D Brain Tumor Segmentation (FLAIR NRRD + 3D U-Net)

Модульный Python-пайплайн на базе **PyTorch + MONAI** для повоксельной 3D-сегментации опухолей головного мозга по МРТ-объёмам модальности FLAIR в формате `.nrrd` (с поддержкой разметки из **3D Slicer**).

## Возможности
- Чтение 3D `.nrrd` (`pynrrd`) с автоматическим извлечением физического `spacing` (мм) и выравниванием обрезанных масок 3D Slicer (`Segmentation_ReferenceImageExtentOffset` / `space origin`).
- Z-score нормализация интенсивности строго по ненулевым вокселям, автопаддинг под размер патча `96 × 96 × 32`, сбалансированные 3D-кропы (`RandCropByPosNegLabeld`) и 3D-аугментации.
- Архитектура **3D U-Net** (`monai.networks.nets.UNet`, `channels=(16, 32, 64, 128, 256)`, `strides=(2, 2, 2, 2)`, `BatchNorm3d`), функция потерь `DiceCELoss(sigmoid=True, batch=True)`, оптимизатор `AdamW` + `CosineAnnealingLR`.
- Инференс на полных 3D-объёмах через `sliding_window_inference` (`roi_size=(96, 96, 32)`, `overlap=0.5`).
- 3D-постобработка (`UNET_THRESH=0.5`, удаление шумовых кластеров `< 150` вокселей), расчёт Dice и физического объёма опухоли в $\text{см}^3$, экспорт маски обратно в `.nrrd` для 3D Slicer.
- Интерактивная 3D-визуализация в HTML (Plotly `go.Isosurface` в миллиметрах с переключением слоёв Pred / GT) и 2D-монтаж срезов (Matplotlib).

## Структура проекта
```text
brain_3d_seg/
├── configs/
│   └── config.yaml          # гиперпараметры обучения, инференса и визуализации
├── src/
│   ├── dataset.py           # чтение .nrrd, выравнивание масок, Z-score, кропы и аугментации
│   ├── model.py             # 3D U-Net (MONAI)
│   ├── postprocess.py       # бинаризация, 3D-очистка кластеров, объём (см³), экспорт .nrrd
│   └── visualize.py         # 3D HTML (Plotly) и 2D-монтаж срезов (Matplotlib)
├── inspect_data.py          # проверка данных и 3D-рендер эталонной разметки
├── train.py                 # обучение (--mode sanity и --mode train 80/20)
├── infer.py                 # инференс на новом пациенте + постобработка и визуализация
└── requirements.txt
```

## Установка
```bash
pip install -r requirements.txt
```

## Подготовка данных
Поместите папки пациентов в `data/`:
```text
data/
├── patient_001/
│   ├── 3_AXIAL_FLAIR.nrrd
│   └── Segmentation_seg.nrrd
├── patient_002/
│   └── ...
```

## Запуск
1. **Проверка данных и 3D-визуализация эталонной маски:**
   ```bash
   python inspect_data.py
   ```
2. **Sanity-проверка на 1 пациенте (overfit check):**
   ```bash
   python train.py --mode sanity
   ```
3. **Полноценное обучение (сплит 80/20, сохранение лучших весов по `val_dice`):**
   ```bash
   python train.py --mode train --data-dir data
   ```
4. **Инференс на пациенте:**
   ```bash
   python infer.py --image path/to/FLAIR.nrrd --mask path/to/Segmentation_seg.nrrd
   ```
   Результаты сохраняются в `outputs/<patient_id>/`: `prediction_seg.nrrd`, `model_3d.html`, `slices_comparison.png`.
