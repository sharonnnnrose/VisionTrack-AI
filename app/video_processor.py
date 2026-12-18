
import cv2
import supervision as sv

from models.detector import ObjectDetector
from models.tracker import ObjectTracker

from analytics.counter import ObjectCounter
from analytics.zone import ZoneAnalytics
from analytics.line_crossing import LineCrossingAnalytics
from analytics.heatmap import HeatmapAnalytics


class VideoProcessor:

    def __init__(self):
        self.detector = ObjectDetector()
        self.tracker = ObjectTracker()
        self.counter = ObjectCounter()

        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

        self.zone = None
        self.zone_counts = 0
        self.line_crossing = None
        self.heatmap = None
        self.final_heatmap = None

    def process_video(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            cap.release()
            raise ValueError("Unable to open video.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Invalid video dimensions.")

        polygon = [
            [int(width * 0.25), int(height * 0.25)],
            [int(width * 0.75), int(height * 0.25)],
            [int(width * 0.75), int(height * 0.75)],
            [int(width * 0.25), int(height * 0.75)]
        ]

        self.zone = ZoneAnalytics(polygon)
        self.line_crossing = LineCrossingAnalytics(width, height)
        self.heatmap = HeatmapAnalytics(width, height)

        self.zone_counts = 0
        self.final_heatmap = None

        last_frame = None

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                last_frame = frame.copy()

                detections = self.detector.detect(frame)
                detections = self.tracker.track(detections)

                self.counter.update(detections)
                self.heatmap.update(detections)

                annotated_frame, zone_status = self.zone.analyze(
                    frame,
                    detections
                )

                self.zone_counts += int(zone_status.sum())

                annotated_frame = self.line_crossing.analyze(
                    annotated_frame,
                    detections
                )

                labels = []

                if (
                    detections.class_id is not None
                    and detections.confidence is not None
                    and detections.tracker_id is not None
                ):
                    labels = [
                        f"ID {tracker_id} | "
                        f"{self.detector.model.names[class_id]} "
                        f"{confidence:.2f}"
                        for class_id, confidence, tracker_id
                        in zip(
                            detections.class_id,
                            detections.confidence,
                            detections.tracker_id
                        )
                    ]

                annotated_frame = self.box_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections
                )

                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame,
                    detections=detections,
                    labels=labels
                )

                yield annotated_frame

            if last_frame is not None and self.heatmap is not None:
                self.final_heatmap = self.heatmap.generate(last_frame)

        finally:
            cap.release()
