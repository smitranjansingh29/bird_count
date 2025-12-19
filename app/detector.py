from ultralytics import YOLO
import numpy as np

class BirdDetector:
    def __init__(self, model_path, conf_thresh):
        self.model = YOLO(model_path)
        self.conf_thresh = conf_thresh

    def detect(self, frame):
        results = self.model(frame, conf=self.conf_thresh, verbose=False)[0]
        detections = []
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf >= self.conf_thresh:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                detections.append([x1,y1,x2,y2,conf])
        return np.array(detections)
