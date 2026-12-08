"""Real-time object detection with a pretrained YOLOv3-tiny model (OpenCV DNN).

Usage:
    python main.py                       # default webcam
    python main.py --source video.mp4    # video file
    python main.py --conf 0.4 --nms 0.3  # tune thresholds

Press 'q' to quit.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
INPUT_SIZE = (416, 416)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Real-time YOLOv3-tiny object detection")
    p.add_argument("--weights", default=str(HERE / "yolov3-tiny.weights"), help="Darknet .weights file")
    p.add_argument("--cfg", default=str(HERE / "yolov3-tiny.cfg"), help="Darknet .cfg file")
    p.add_argument("--names", default=str(HERE / "coco.names"), help="Class names, one per line")
    p.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to a video file")
    p.add_argument("--conf", type=float, default=0.5, help="Minimum confidence to keep a detection")
    p.add_argument("--nms", type=float, default=0.4, help="Non-max suppression IoU threshold")
    return p.parse_args(argv)


def load_model(weights, cfg):
    for path in (weights, cfg):
        if not Path(path).is_file():
            raise SystemExit(
                f"Model file not found: {path}\n"
                "Download yolov3-tiny.weights into this folder (see README)."
            )
    net = cv2.dnn.readNet(weights, cfg)
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in np.array(net.getUnconnectedOutLayers()).flatten()]
    return net, output_layers


def postprocess(outputs, width, height, conf_threshold=0.5, nms_threshold=0.4):
    """Turn raw YOLO outputs into (box, confidence, class_id) after NMS.

    Each detection row is [cx, cy, w, h, objectness, class scores...] with
    coordinates normalised to 0..1. Boxes are returned as [x, y, w, h] pixels.
    """
    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = int(np.argmax(scores))
            confidence = float(scores[class_id])
            if confidence < conf_threshold:
                continue
            cx, cy = detection[0] * width, detection[1] * height
            w, h = detection[2] * width, detection[3] * height
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
            confidences.append(confidence)
            class_ids.append(class_id)

    if not boxes:
        return []
    keep = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    return [(boxes[i], confidences[i], class_ids[i]) for i in np.array(keep).flatten()]


def draw(frame, detections, classes):
    for (x, y, w, h), confidence, class_id in detections:
        color = (0, 255, 0)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{classes[class_id]} ({confidence:.2f})"
        cv2.putText(frame, label, (x, max(y - 10, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    status, color = ("Object Detected", (0, 255, 0)) if detections else ("No Object Detected", (0, 0, 255))
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return frame


def main(argv=None):
    args = parse_args(argv)
    net, output_layers = load_model(args.weights, args.cfg)
    classes = Path(args.names).read_text().strip().splitlines()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    print("YOLO detection started. Press 'q' to exit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, INPUT_SIZE, swapRB=True, crop=False)
            net.setInput(blob)
            outputs = net.forward(output_layers)

            detections = postprocess(outputs, width, height, args.conf, args.nms)
            cv2.imshow("YOLO Object Detection", draw(frame, detections, classes))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
