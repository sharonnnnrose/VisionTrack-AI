
import supervision as sv


class LineCrossingAnalytics:

    def __init__(self, width, height):

        start = sv.Point(
            int(width * 0.1),
            int(height * 0.5)
        )

        end = sv.Point(
            int(width * 0.9),
            int(height * 0.5)
        )

        self.line_zone = sv.LineZone(
            start=start,
            end=end
        )

        self.line_annotator = sv.LineZoneAnnotator()

    def analyze(self, frame, detections):

        self.line_zone.trigger(detections)

        annotated_frame = self.line_annotator.annotate(
            frame=frame.copy(),
            line_counter=self.line_zone
        )

        return annotated_frame

    def get_counts(self):

        return {
            "in": self.line_zone.in_count,
            "out": self.line_zone.out_count
        }
