
from ultralytics import YOLO
import supervision as sv


class ObjectDetector:

    def __init__(self):
        self.model = YOLO("yolov8n.pt")

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]

        detections = sv.Detections.from_ultralytics(results)

        return detections
