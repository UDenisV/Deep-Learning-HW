# Методы глубокого обучения

Четыре лабораторные работы по глубокому обучению.

| № | Работа | Реализация |
| --- | --- | --- |
| 1 | [YOLO для изображений и видео](lab01_yolo/lab01_yolo.ipynb) | PyTorch, Ultralytics, ONNX Runtime, уменьшение кадра внутри модели и INT8 |
| 2 | [Кросс-валидация на Wine Quality](lab02_wine/lab02_wine.ipynb) | PyTorch, регрессионный MLP, Adam и SAM с вложенной групповой кросс-валидацией |
| 3 | [NoisyNet на CIFAR-10-C](lab03_noisynet/lab03_noisynet.ipynb) | TensorFlow, NoisyDense, обрезание глобальной нормы и AdamClip |
| 4 | [VAE для сжатия CelebA](lab04_vae/lab04_vae.ipynb) | PyTorch, свёрточный VAE, сравнение с JPEG и WebP |

## Материалы для проверки

В ноутбуках сохранены выводы ячеек. Для просмотра таблиц, изображений и видео достаточно файлов репозитория.

- **ЛР №1.** Детекция на фото и на 120 кадрах одного десятисекундного ролика. Отчёты `*.mp4.json` лежат рядом с видео. [Фото с детекциями](lab01_yolo/results/bus_and_pedestrians/bus.jpg), [входное видео](lab01_yolo/results/parking_lot/original/traffic.mp4), [FP32 640×640](lab01_yolo/results/parking_lot/fp32_640/yolo640.mp4), [FP32 320×320](lab01_yolo/results/parking_lot/fp32_320/yolo320.mp4), [INT8 320×320](lab01_yolo/results/parking_lot/int8_320/yolo320_int8.mp4).
- **ЛР №2.** [Метрики и подбор радиуса SAM по фолдам](lab02_wine/results/metrics/results.json), [внешние прогнозы](lab02_wine/results/predictions/predictions.csv).
- **ЛР №3.** [Сравнение четырёх режимов](lab03_noisynet/results/metrics/results.json), [метрики по типам и уровням искажений](lab03_noisynet/results/metrics/validation.csv).
- **ЛР №4.** [Графики качества от BPP](lab04_vae/results/plots/rate_distortion.png), [таблица метрик](lab04_vae/results/metrics/rate_distortion.csv), [пример реконструкции CelebA](lab04_vae/results/celeba_reconstructions/reconstructions.png).

## Повторный запуск

Для повторного запуска понадобится Python 3.12. Откройте PowerShell в корне проекта, создайте окружение и установите зависимости.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

1. Откройте ноутбук с ядром из `.venv`. Ячейки импортов и настроек находятся в начале каждого ноутбука.
2. Для просмотра сохранённых результатов выполните ячейки с флагами по умолчанию. Таблицы, изображения и отчёты загружаются из `results/`.
3. Для нового эксперимента подготовьте данные по таблице ниже, установите `RUN_AGAIN = True` в ЛР №1 или `RETRAIN = True` в ЛР №2–4 и выполните все ячейки по порядку. Файлы нового прогона появятся в `outputs/` соответствующей работы.

| ЛР | Папки в `outputs/` |
| --- | --- |
| 1 | `bus_and_pedestrians/` для фото автобуса и пешеходов, `models/` для ONNX, `parking_lot/fp32_640/`, `parking_lot/fp32_320/`, `parking_lot/int8_320/` для отдельных роликов и их отчётов |
| 2 | `metrics/` для кросс-валидации, `predictions/` для прогнозов |
| 3 | `models/` для моделей Keras, `metrics/` для сводных и подробных результатов |
| 4 | `compression_by_lambda/lambda_*/` для весов и примеров сжатия при каждом λ, `metrics/` для таблиц, `plots/` для графиков |

В локальном `outputs/` могут также лежать файлы ранних прогонов. `short_traffic_demo/` содержит результаты YOLO на коротком ролике, `cifar10c_initial_training/` — модели первого прогона NoisyNet, `celeba_pilot/` — пробный прогон VAE.

Для запуска ЛР №1 на NVIDIA GPU используйте PyTorch с CUDA и сборку `onnxruntime-gpu`. В ноутбуке выберите `PROVIDER = "CUDAExecutionProvider"` для видео. Проверка экспортированного FP32-графа автоматически использует CUDA-провайдер, если он доступен. [Документация CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Данные для повторного запуска

| ЛР | Локальные файлы | Источник |
| --- | --- | --- |
| 1 | `data/yolo/yolo11n.pt`, `bus.jpg`, изображения в `calibration/coco8/images/train/` | [Веса YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt), [фото](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg), [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) |
| 2 | `data/wine+quality.zip` | [Wine Quality](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) |
| 3 | `data/CIFAR-10-C/` с файлами `labels.npy`, `gaussian_noise.npy`, `shot_noise.npy`, `impulse_noise.npy` | [CIFAR-10-C](https://zenodo.org/records/2535967), [зеркало отдельных файлов](https://huggingface.co/datasets/YashP54/cifar10-c) |
| 4 | `data/celeba/img_align_celeba.zip` и `list_eval_partition.txt` | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), [зеркало FU Berlin](https://ftp.mi.fu-berlin.de/pub/cmb-data/celeba/) |

В ЛР №1 архив COCO8 распаковывается в `data/yolo/calibration/`. Видео уже находится в `lab01_yolo/results/parking_lot/original/traffic.mp4`. Это фрагмент ролика Intel IoT DevKit с 41-й по 51-ю секунду без звука. Три версии с детекциями получены из этого фрагмента. [Оригинал](https://github.com/intel-iot-devkit/sample-videos/blob/master/person-bicycle-car-detection.mp4), [лицензия CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE).

ЛР №4 использует сохранённый список подвыборки из `results/dataset/celeba_subset.txt`. При первом пересчёте LPIPS загружает веса AlexNet в `data/torch-cache/`.
