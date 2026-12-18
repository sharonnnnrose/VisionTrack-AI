
import numpy as np
import cv2


class HeatmapAnalytics:

    def __init__(self, width, height):

        self.heatmap = np.zeros(
            (height, width),
            dtype=np.float32
        )

    def update(self, detections):

        if detections.xyxy is None:
            return

        height, width = self.heatmap.shape

        for box in detections.xyxy:

            x1, y1, x2, y2 = map(int, box)

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            if 0 <= center_x < width and 0 <= center_y < height:

                cv2.circle(
                    self.heatmap,
                    (center_x, center_y),
                    20,
                    1.0,
                    -1
                )

    def generate(self, frame):

        if frame is None or frame.size == 0:
            return None

        height, width = frame.shape[:2]

        if self.heatmap.shape != (height, width):

            self.heatmap = cv2.resize(
                self.heatmap,
                (width, height)
            )

        # Smooth the accumulated heatmap
        blurred = cv2.GaussianBlur(
            self.heatmap,
            (51, 51),
            0
        )

        # Normalize intensity
        normalized = cv2.normalize(
            blurred,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # Apply heatmap colours
        colored_heatmap = cv2.applyColorMap(
            normalized,
            cv2.COLORMAP_JET
        )

        # Blend with original video frame
        result = cv2.addWeighted(
            frame,
            0.6,
            colored_heatmap,
            0.4,
            0
        )

        return result
