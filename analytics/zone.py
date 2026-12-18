
import supervision as sv


class ZoneAnalytics:

    def __init__(self, polygon):
        self.zone = sv.PolygonZone(
            polygon=polygon
        )

        self.zone_annotator = sv.PolygonZoneAnnotator(
            zone=self.zone
        )

    def analyze(self, frame, detections):

        zone_status = self.zone.trigger(detections)

        annotated_frame = self.zone_annotator.annotate(
            scene=frame.copy()
        )

        return annotated_frame, zone_status
