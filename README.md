# py_traceer_video

A Python script for batch video processing. It detects objects with YOLOv9c, estimates motion within each bounding box using Farnebäck optical flow, and draws white boxes and lines from the bottom of the frame to the centers of moving objects.

## Usage

The example below uses PowerShell and Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force source
```

1. Save the [YOLOv9c weights from the Ultralytics release](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov9c.pt) as `yolov9c.pt` next to `tracers_boxes.py`.
2. Put the input `.mp4` files in `source/`.
3. The script uses CUDA by default. If CUDA is unavailable, set `USE_CUDA = False` near the top of `tracers_boxes.py`. For GPU processing, use a CUDA-enabled PyTorch build and set `CUDA_DEVICE_INDEX` if needed.
4. Run the script from the repository root.

```powershell
.\.venv\Scripts\python.exe tracers_boxes.py
```

The script writes video-only files with the `_tracers.mp4` suffix to `result/`. The constants at the top of the script control the detection threshold, motion threshold, minimum box area, and how often YOLO runs. Git ignores input and output videos, model weights, and the virtual environment.
