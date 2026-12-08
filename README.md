# Real-Time Object Detection with YOLO

**Detects the 80 COCO object classes live from a webcam or video file, using a pretrained YOLOv3-tiny network through OpenCV's DNN module.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLOv3--tiny-pretrained%20COCO-00FFFF)

## Overview

This is a compact, dependency-light detection pipeline. It needs only OpenCV and NumPy, with no PyTorch or GPU. It shows the full YOLO inference path:

1. **Preprocess.** Each frame becomes a 416×416 blob, scaled to 0–1 and converted from BGR to RGB.
2. **Inference.** A forward pass through YOLOv3-tiny's two output layers.
3. **Decode.** Normalised centre-format boxes become pixel corner boxes, keeping the best class score per detection.
4. **Filter.** A confidence threshold, then **non-maximum suppression** to remove duplicate boxes.
5. **Render.** Labelled boxes plus an overall "Object Detected" status.

The model is the **pretrained Darknet YOLOv3-tiny (COCO)**. No custom training is included in this repository.

```mermaid
flowchart LR
    A[Webcam / video] --> B[blobFromImage<br/>416×416, /255, RGB]
    B --> C[YOLOv3-tiny<br/>OpenCV DNN]
    C --> D[Decode boxes<br/>argmax class score]
    D --> E[Confidence filter]
    E --> F[NMS]
    F --> G[Draw labels]
```

## Getting started

```bash
git clone https://github.com/Sharmila2112/Object-detection-using-yolo.git
cd Object-detection-using-yolo
pip install -r requirements.txt
```

Download the pretrained weights (about 34 MB) into this folder:

```bash
curl -L -o yolov3-tiny.weights https://pjreddie.com/media/files/yolov3-tiny.weights
```

`yolov3-tiny.cfg` and `coco.names` are already included.

Run:

```bash
python main.py                        # webcam 0
python main.py --source traffic.mp4   # video file
python main.py --conf 0.4 --nms 0.3   # tune thresholds
```

Press `q` to quit.

| Option | Default | Meaning |
|---|---|---|
| `--source` | `0` | Webcam index or video path |
| `--conf` | `0.5` | Minimum class confidence |
| `--nms` | `0.4` | NMS IoU threshold |
| `--weights` / `--cfg` / `--names` | files in this folder | Model files |

## Tests

```bash
pip install pytest
pytest -q
```

The tests check the box decoding, confidence filtering and NMS logic on synthetic detections. No weights or camera are needed.

## Limitations and next steps

- YOLOv3-tiny trades accuracy for speed. Small and overlapping objects are often missed.
- CPU inference only, as configured.
- Next: move to Ultralytics YOLOv8/YOLO11, fine-tune on a custom dataset with a documented train/val split and mAP, and export to ONNX for edge devices.

## Author

**Sharmila Abdulrazak**, AI/ML Engineer
[Portfolio](https://portfolio-blush-one-fekkbazkqg.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/sharmila-a-abdul-razak) · [GitHub](https://github.com/Sharmila2112)
