
from trackers import ByteTrackTracker


class ObjectTracker:

    def __init__(self):
        self.tracker = ByteTrackTracker(
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1
        )

    def track(self, detections):
        tracked_detections = self.tracker.update(detections)

        return tracked_detections
