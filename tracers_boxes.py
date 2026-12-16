import os
import glob
import time
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime


# ================= НАСТРАИВАЕМЫЕ ПАРАМЕТРЫ =================

# Папки
SOURCE_DIR = "source"
RESULT_DIR = "result"

# Модель YOLO
MODEL_PATH = "yolov9c.pt"
USE_CUDA = True              # включить использование GPU
CUDA_DEVICE_INDEX = 0        # обычно 0, если одна видеокарта

# Детекция
CONF_THRESHOLD = 0.2         # порог уверенности YOLO
YOLO_EVERY_N_FRAMES = 2      # запускать YOLO каждые N кадров

# Объекты / движение
MIN_BOX_AREA = 40 * 40       # минимальная площадь бокса (фильтр по размеру)
MAX_BOX_AREA_RATIO = 1.0 / 3.0  # не учитывать объекты больше этой доли кадра по площади
MOTION_THRESHOLD = 0.03       # порог "скорости" для учета движения

# Оптический поток
FLOW_SCALE = 0.5             # масштаб для расчёта optical flow (0.5 = в 2 раза меньше по ширине/высоте)

# Визуализация
SHOW_WINDOW = False          # показывать ли окно с видео во время обработки
PROGRESS_EVERY_N_FRAMES = 30 # как часто писать прогресс в консоль (в кадрах)

# Толщина и цвет линий/боксов
LINE_THICKNESS = 2           # фиксированная линия
BASE_COLOR = (255, 255, 255) # белый

# ===========================================================


def process_video(model, input_path: str, output_path: str):
    print(f"\n=== Старт обработки файла: {input_path} ===")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ОШИБКА] Не удалось открыть видео: {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # максимальная допустимая площадь бокса
    max_box_area = width * height * MAX_BOX_AREA_RATIO

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    origin = (width // 2, height - 1)

    prev_gray_small = None
    frame_idx = 0
    last_results = None

    print(f"Видео: {input_path}")
    print(f"Размер: {width}x{height}, FPS: {fps:.2f}, кадров: {total_frames if total_frames > 0 else 'неизвестно'}")
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(
            gray_full, None, fx=FLOW_SCALE, fy=FLOW_SCALE, interpolation=cv2.INTER_AREA
        )

        flow = None
        if prev_gray_small is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray_small, gray_small, None,
                0.5, 3, 15, 3, 5, 1.2, 0
            )

        run_yolo = (frame_idx % YOLO_EVERY_N_FRAMES == 1) or (last_results is None)

        if run_yolo:
            if USE_CUDA:
                results = model(
                    frame,
                    verbose=False,
                    conf=CONF_THRESHOLD,
                    device=CUDA_DEVICE_INDEX
                )[0]
            else:
                results = model(
                    frame,
                    verbose=False,
                    conf=CONF_THRESHOLD
                )[0]
            last_results = results
        else:
            results = last_results

        total_dets = 0
        traced_dets = 0

        if results is not None and results.boxes is not None:
            for box in results.boxes:
                total_dets += 1

                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                box_w = x2 - x1
                box_h = y2 - y1
                area = box_w * box_h

                # фильтр по минимальному и максимальному размеру
                if area < MIN_BOX_AREA or area > max_box_area:
                    continue

                if flow is None:
                    continue

                x1_cl = max(0, x1)
                y1_cl = max(0, y1)
                x2_cl = min(width, x2)
                y2_cl = min(height, y2)
                if x2_cl <= x1_cl or y2_cl <= y1_cl:
                    continue

                sx1 = int(x1_cl * FLOW_SCALE)
                sy1 = int(y1_cl * FLOW_SCALE)
                sx2 = int(x2_cl * FLOW_SCALE)
                sy2 = int(y2_cl * FLOW_SCALE)

                flow_roi = flow[sy1:sy2, sx1:sx2]
                if flow_roi.size == 0:
                    continue

                mean_dx = float(np.mean(flow_roi[..., 0]))
                mean_dy = float(np.mean(flow_roi[..., 1]))
                speed = float(np.sqrt(mean_dx * mean_dx + mean_dy * mean_dy))

                if speed < MOTION_THRESHOLD:
                    continue

                traced_dets += 1

                obj_cx = (x1 + x2) // 2
                obj_cy = (y1 + y2) // 2

                color = BASE_COLOR

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, LINE_THICKNESS)
                cv2.line(frame, origin, (obj_cx, obj_cy), color, LINE_THICKNESS)

        prev_gray_small = gray_small.copy()
        out.write(frame)

        if frame_idx % PROGRESS_EVERY_N_FRAMES == 0:
            now_str = datetime.now().strftime("%H:%M:%S")
            if total_frames > 0:
                percent = frame_idx / total_frames * 100
                print(
                    f"[{now_str}] Кадр {frame_idx}/{total_frames} ({percent:.1f}%) | "
                    f"детектов: {total_dets}, с трассерами: {traced_dets}"
                )
            else:
                print(
                    f"[{now_str}] Кадр {frame_idx} | "
                    f"детектов: {total_dets}, с трассерами: {traced_dets}"
                )

        if SHOW_WINDOW:
            cv2.imshow(os.path.basename(input_path), frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    out.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"Готово: {output_path} | Время обработки: {elapsed:.1f} сек")


def main():
    os.makedirs(SOURCE_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    print(f"Папка исходников: {os.path.abspath(SOURCE_DIR)}")
    print(f"Папка результатов: {os.path.abspath(RESULT_DIR)}")

    pattern = os.path.join(SOURCE_DIR, "*.mp4")
    input_files = sorted(glob.glob(pattern))

    if not input_files:
        print("В папке source нет файлов .mp4. Кинь туда видео и запусти скрипт снова.")
        return

    print(f"Найдено файлов для обработки: {len(input_files)}")
    for idx, in_path in enumerate(input_files, start=1):
        base = os.path.basename(in_path)
        name, ext = os.path.splitext(base)
        out_name = f"{name}_tracers{ext}"
        out_path = os.path.join(RESULT_DIR, out_name)

        print(f"\n[{idx}/{len(input_files)}] Файл: {base}")
        process_video(model, in_path, out_path)


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    if USE_CUDA:
        model.to("cuda")
        print("Модель загружена на GPU")
    else:
        print("Модель работает на CPU")

    main()
