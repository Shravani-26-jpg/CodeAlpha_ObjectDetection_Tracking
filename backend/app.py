import cv2
from ultralytics import YOLO
import numpy as np
from filterpy.kalman import KalmanFilter

# ---------------- SORT TRACKER ----------------
class SortTracker:
    def __init__(self):
        self.trackers = {}
        self.next_id = 0

    def update(self, detections):
        updated_tracks = []

        for det in detections:
            x1, y1, x2, y2 = det

            kf = KalmanFilter(dim_x=4, dim_z=4)
            kf.x = np.array([x1, y1, x2, y2], dtype=float)
            kf.F = np.eye(4)
            kf.H = np.eye(4)
            kf.P *= 5
            kf.R *= 1

            self.trackers[self.next_id] = kf
            updated_tracks.append((self.next_id, det))
            self.next_id += 1

        return updated_tracks

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")  # small model

tracker = SortTracker()

print("🎥 Starting webcam...")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)[0]

    detections = []
    for obj in results.boxes:
        x1, y1, x2, y2 = obj.xyxy[0].tolist()
        detections.append([x1, y1, x2, y2])

    # SORT tracking
    tracked = tracker.update(detections)

    # Draw bounding boxes
    for obj_id, (x1, y1, x2, y2) in tracked:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {obj_id}", (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Object Detection & Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
