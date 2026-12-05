
import cv2
from ultralytics import YOLO
from pathlib import Path

# Project folder
ROOT = Path(__file__).resolve().parent.parent

# Load both models
pretrained_model = YOLO(ROOT / "yolo11n.pt")
custom_model = YOLO(ROOT / "trained_models" / "best.pt")

print("Both models loaded successfully!")


cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam not accessible!")
    exit()

print("Webcam started! Press Q to stop.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame not received!")
        break

    
    pretrained_results = pretrained_model.predict(
        source=frame,
        conf=0.50,
        verbose=False
    )

    
    custom_results = custom_model.predict(
        source=frame,
        conf=0.50,
        verbose=False
    )

    
    for result in pretrained_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            label = f"{pretrained_model.names[class_id]} {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, max(y1-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    
    for result in custom_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            label = f"{custom_model.names[class_id]} {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(y1-10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Dual YOLO Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Webcam detection stopped!")

