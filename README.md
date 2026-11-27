# Autonomous Multi-Class Surveillance

Python Streamlit application for multi-class YOLO detection (80 COCO classes), ByteTrack multi-object tracking, and potential unattended-object monitoring for backpacks, handbags, and suitcases.

## Input modes

- Image upload
- Video upload
- Live webcam

Remote / IP CCTV is out of scope.

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate

pip install -r requirements.txt
# Optional CUDA: install a matching PyTorch build from https://pytorch.org

streamlit run autonomous_surveillance/app.py
```

CLI batch examples:

```bash
python -m autonomous_surveillance.main --mode image --source path\to\image.jpg
python -m autonomous_surveillance.main --mode video --source path\to\video.mp4
python -m autonomous_surveillance.main --mode webcam --max-frames 100
```

## Pipeline

1. Acquire frames (image / video / webcam)
2. Optional CLAHE / gamma enhancement
3. YOLO multi-class detection (all 80 COCO categories)
4. ByteTrack persistent IDs (video & webcam)
5. Unattended logic: stationary bag + no nearby person + duration threshold → **potential** alert
6. Export annotated video, alerts, metrics, and charts under `results/`

## Default experimental parameters

| Parameter | Default |
|-----------|---------|
| Confidence | 0.40 |
| Model | `yolov8n.pt` (also `s` / `m`) |
| Tracker | ByteTrack |
| Stationary duration | 30 s |
| Person proximity | 150 px (approximation) |
| Bag classes | backpack, handbag, suitcase |

## Project layout

See `autonomous_surveillance/` for detection, tracking, unattended analysis, evaluation, and Streamlit UI modules. Place media under `dataset/` as needed.

## Optional: train your own model

Pretrained COCO weights are enough to run the system. Fine-tuning is an **additional** module for your own scenes/classes.

1. Put YOLO-format images/labels in `dataset/custom_detection/`
2. Train from Streamlit (**Workspace → Train model**) or CLI:

```bash
python -m autonomous_surveillance.train_cli --init-dataset
python -m autonomous_surveillance.train_cli --epochs 50 --model yolov8n.pt --name custom_surveillance
```

3. Select the exported weights (`models/custom/...`) in the Analyze sidebar.

Default starter classes: `person`, `backpack`, `handbag`, `suitcase`.

## Limitations

- Not all 80 classes will appear (or perform equally) in surveillance footage.
- Pixel proximity ≠ physical metres without camera calibration.
- The system cannot determine ownership or intent — only potential unattended-object events.
- Custom training improves detection; unattended alerts still need tracking + temporal logic.
