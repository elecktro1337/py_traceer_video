# py_traceer_video

Пакетная видеообработка на Python. Скрипт находит объекты с помощью YOLOv9c, оценивает движение внутри рамок по оптическому потоку Фарнебэка и рисует белые рамки и линии от нижней границы кадра к центрам движущихся объектов.

## Запуск

Пример для PowerShell с Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force source
```

1. Сохраните [веса YOLOv9c из релиза Ultralytics](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov9c.pt) рядом с `tracers_boxes.py` под именем `yolov9c.pt`.
2. Положите исходные `.mp4` в `source/`.
3. Скрипт использует CUDA по умолчанию. Если CUDA недоступна, выставьте `USE_CUDA = False` в начале `tracers_boxes.py`. Для GPU используйте сборку PyTorch с CUDA и при необходимости укажите `CUDA_DEVICE_INDEX`.
4. Запустите скрипт из корня репозитория.

```powershell
.\.venv\Scripts\python.exe tracers_boxes.py
```

Готовый ролик появится в `result/` с суффиксом `_tracers.mp4`. Скрипт сохраняет только видеоряд. Порог детекции, порог движения, минимальная площадь рамки и частота запуска YOLO настраиваются константами в начале файла. Исходные и обработанные ролики, веса модели и виртуальное окружение игнорируются Git.
