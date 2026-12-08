# Методы глубокого обучения

Четыре лабораторные работы по лекции С. А. Кудрявцева «Методы глубокого обучения» от 26 ноября 2026 г. Задания приведены на страницах 4–7.

| № | Работа | Реализация |
| --- | --- | --- |
| 1 | [YOLO для изображений и видео](lab01_yolo/lab01_yolo.ipynb) | PyTorch, Ultralytics, ONNX Runtime, уменьшение кадра внутри модели и INT8 |
| 2 | [Кросс-валидация на Wine Quality](lab02_wine/lab02_wine.ipynb) | PyTorch, регрессионный MLP, Adam и SAM с вложенной групповой кросс-валидацией |
| 3 | [NoisyNet на CIFAR-10-C](lab03_noisynet/lab03_noisynet.ipynb) | TensorFlow, NoisyDense, обрезание глобальной нормы и AdamClip |
| 4 | [VAE для сжатия CelebA](lab04_vae/lab04_vae.ipynb) | PyTorch, свёрточный VAE, сравнение с JPEG и WebP |

## Материалы для проверки

В ноутбуках сохранены выводы ячеек. Для просмотра таблиц, изображений и видео достаточно файлов репозитория.

- **ЛР №1.** [Детекция на фото](lab01_yolo/results/bus.jpg) и ролики с разметкой на всех 62 кадрах. [FP32 640×640](lab01_yolo/results/yolo640.mp4), [FP32 320×320](lab01_yolo/results/yolo320.mp4), [INT8 320×320](lab01_yolo/results/yolo320_int8.mp4). Отчёты `*.mp4.json` лежат рядом с видео. [Исходный ролик Ultralytics](https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4)
- **ЛР №2.** [Метрики и подбор радиуса SAM по фолдам](lab02_wine/results/results.json), [внешние прогнозы](lab02_wine/results/predictions.csv).
- **ЛР №3.** [Сравнение четырёх режимов](lab03_noisynet/results/results.json), [метрики по типам и уровням искажений](lab03_noisynet/results/validation.csv).
- **ЛР №4.** [Графики качества от BPP](lab04_vae/results/rate_distortion.png), [таблица метрик](lab04_vae/results/rate_distortion.csv), [пример реконструкции CelebA](lab04_vae/results/reconstructions.png).

## Окружение

Команды ниже предназначены для PowerShell и запускаются из корня репозитория. Для CPU подходит Python 3.12. Лабораторная №4 также поддерживает CUDA через сборку PyTorch для нужной версии CUDA.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Откройте ноутбук с ядром Python из `.venv`. По умолчанию ячейки показывают результаты из `results/`. Для повторного запуска включите `RUN_AGAIN` в ЛР №1 или `RETRAIN` в ЛР №2–4. Новые результаты сохраняются в `outputs/notebook/` соответствующей работы.

Для запуска ЛР №1 на NVIDIA GPU используйте PyTorch с CUDA и сборку `onnxruntime-gpu`. В ноутбуке выберите `PROVIDER = "CUDAExecutionProvider"` для видео. Проверка экспортированного FP32-графа автоматически использует CUDA-провайдер, если он доступен. [Документация CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

## Данные для повторного запуска

| ЛР | Локальные файлы | Источник |
| --- | --- | --- |
| 1 | `data/yolo/yolo11n.pt`, `bus.jpg`, `traffic.mp4`, изображения в `calibration/coco8/images/train/` | [Веса YOLO11n](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt), [фото](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg), [видео](https://github.com/ultralytics/assets/releases/download/v0.0.0/solutions_ci_demo.mp4), [COCO8](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip) |
| 2 | `data/wine+quality.zip` | [Wine Quality](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) |
| 3 | `data/CIFAR-10-C/` с файлами `labels.npy`, `gaussian_noise.npy`, `shot_noise.npy`, `impulse_noise.npy` | [CIFAR-10-C](https://zenodo.org/records/2535967), [зеркало отдельных файлов](https://huggingface.co/datasets/YashP54/cifar10-c) |
| 4 | `data/celeba/img_align_celeba.zip` и `list_eval_partition.txt` | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), [зеркало FU Berlin](https://ftp.mi.fu-berlin.de/pub/cmb-data/celeba/) |

В ЛР №1 архив COCO8 распаковывается в `data/yolo/calibration/`. Демонстрационное видео сохраняется как `traffic.mp4`. ЛР №4 использует сохранённый список подвыборки из `results/celeba_subset.txt`. При первом пересчёте LPIPS загружает веса AlexNet в `data/torch-cache/`.
