import os
import sys
import cv2
import numpy as np
import urllib.request

# -----------------------------
# Model directory setup
# -----------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# File paths
CFG = os.path.join(MODEL_DIR, "yolov3-tiny.cfg")
WEIGHTS = os.path.join(MODEL_DIR, "yolov3-tiny.weights")
NAMES = os.path.join(MODEL_DIR, "coco.names")

# URLs for automatic download
URLS = {
    CFG: "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg",
    WEIGHTS: "https://pjreddie.com/media/files/yolov3-tiny.weights",
    NAMES: "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
}

# -----------------------------
# Download YOLO files if missing
# -----------------------------
def download_if_missing():
    for path, url in URLS.items():
        if not os.path.exists(path):
            print(f"[Downloading] {os.path.basename(path)} ...")
            try:
                urllib.request.urlretrieve(url, path)
                print(f"[Done] Saved: {path}")
            except Exception as e:
                print(f"[Error] Could not download {url}\n{e}")
                sys.exit(1)

# -----------------------------
# Load YOLO model
# -----------------------------
def load_model():
    download_if_missing()

    net = cv2.dnn.readNetFromDarknet(CFG, WEIGHTS)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    with open(NAMES, "r") as f:
        classes = [line.strip() for line in f.readlines()]

    # Fix for OpenCV versions (getUnconnectedOutLayers sometimes returns nested array)
    ln = [net.getLayerNames()[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, classes, ln

# -----------------------------
# Object Detection
# -----------------------------
def detect_objects(frame, net, ln, conf_thresh=0.5, nms_thresh=0.3):
    (H, W) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    layer_outputs = net.forward(ln)

    boxes, confidences, class_ids = [], [], []

    for output in layer_outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > conf_thresh:
                box = detection[0:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")

                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))

                boxes.append([x, y, int(width), int(height)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)
    return boxes, confidences, class_ids, idxs

# -----------------------------
# Draw Detection Results
# -----------------------------
def draw_labels(frame, boxes, confidences, class_ids, idxs, classes):
    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y, w, h) = boxes[i]
            label = f"{classes[class_ids[i]]}: {confidences[i]:.2f}"
            color = (0, 255, 0)  # Green box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

# -----------------------------
# Main Loop
# -----------------------------
def main():
    net, classes, ln = load_model()

    cap = cv2.VideoCapture(0)  # Webcam (change to video file if needed)

    if not cap.isOpened():
        print("[Error] Cannot open video source")
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, confidences, class_ids, idxs = detect_objects(frame, net, ln)
        frame = draw_labels(frame, boxes, confidences, class_ids, idxs, classes)

        cv2.imshow("YOLOv3-tiny Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

    cap.release()
    cv2.destroyAllWindows()

# -----------------------------
if __name__ == "__main__":
    main()
