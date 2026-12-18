
from collections import defaultdict


class ObjectCounter:

    def __init__(self):
        self.object_counts = defaultdict(set)

    def update(self, detections):

        if detections.class_id is None:
            return

        if detections.tracker_id is None:
            return

        for class_id, tracker_id in zip(
            detections.class_id,
            detections.tracker_id
        ):
            self.object_counts[int(class_id)].add(
                int(tracker_id)
            )

    def get_counts(self, class_names):

        counts = {}

        for class_id, tracker_ids in self.object_counts.items():
            class_name = class_names[class_id]
            counts[class_name] = len(tracker_ids)

        return counts
