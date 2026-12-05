import json
from detection_output import get_detections

import csv
import cv2
from pathlib import Path
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent


pretrained_model = YOLO(ROOT / "yolo11n.pt")
custom_model = YOLO(ROOT / "trained_models" / "best.pt")


video_path = ROOT / "road.mp4"


cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    print("Error: Video could not be opened!")
    exit()


csv_path = ROOT / "combined_video_detections.csv"


fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

output_path = ROOT / "combined_video_output.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    str(output_path), fourcc, fps, (width, height)
)

frame_number = 0
json_data = []

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Frame",
        "Model",
        "Object",
        "Confidence",
        "X1", "Y1", "X2", "Y2"
    ])

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        
        
        
        frame_output = get_detections(
            frame,
            frame_number,
            pretrained_model,
            custom_model
        )

        
        json_data.append(frame_output)

        
        for detection in frame_output["detections"]:

            object_name = detection["class"]
            confidence = detection["confidence"]
            model_name = detection["model"]

            x1, y1, x2, y2 = map(int, detection["bbox"])

            color = (255, 0, 0) if model_name == "pretrained" else (0, 255, 0)

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            cv2.putText(
                frame,
                f"{object_name} {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

            writer.writerow([
                frame_number,
                model_name,
                object_name,
                confidence,
                x1, y1, x2, y2
            ])


        
        out.write(frame)

        
        cv2.imshow("Dual Model Video Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Video processing stopped by user.")
            break



json_path = ROOT / "combined_detections.json"

with open(json_path, "w", encoding="utf-8") as json_file:
    json.dump(json_data, json_file, indent=4)

print("JSON saved:", json_path)


cap.release()
out.release()
cv2.destroyAllWindows()

print("Video detection completed!")
print("CSV saved:", csv_path)
print("Output video saved:", output_path)


